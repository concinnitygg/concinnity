//! Finding an agent program, whether it is signed in and what it says of
//! itself. The user installs and signs in to it themselves; the server only
//! runs it and never handles its credentials. What differs per program is its
//! provider's.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{RecvTimeoutError, sync_channel};
use std::time::{Duration, Instant};

use serde::Serialize;

use super::provider::Provider;
use crate::api::host::group::{end_group, start_group};
use crate::release_files::program_file;

// How long the program has to say its version or its sign-in, since the page
// waits on it.
const ANSWER: Duration = Duration::from_secs(10);

// How often a wait for its answer looks again.
const POLL: Duration = Duration::from_millis(20);

// The most a program may write in one line, or in a whole answer. What they
// list of themselves is some tens of kilobytes.
const LONGEST: u64 = 4 << 20;

// How many lines may wait to be read before the program is held up.
const WAITING: usize = 16;

/// Where the agent program is, and which version.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(super) struct Found {
    pub(super) path: PathBuf,
    pub(super) version: String,
}

/// Whether the agent is signed in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub(super) enum Login {
    /// Signed in, with a subscription or an API key as `method` names.
    In {
        method: String,
    },
    Out,
    /// Its answer could not be read.
    Unknown {
        why: String,
    },
}

/// The places `provider`'s program is looked for, in order: the configured
/// one alone when there is one, else `PATH` and then where its installers put
/// it in `home`.
pub(super) fn candidates(
    provider: &Provider,
    configured: Option<&Path>,
    home: Option<&Path>,
) -> Vec<PathBuf> {
    if let Some(path) = configured {
        return vec![path.to_path_buf()];
    }
    let program = program_file(provider.program);
    let mut places = vec![PathBuf::from(&program)];
    if let Some(home) = home {
        places.extend((provider.installed)(home, &program));
    }
    places
}

/// The first of `places` whose version `probe` reads.
pub(super) fn first(
    places: Vec<PathBuf>,
    probe: impl Fn(&Path) -> Option<String>,
) -> Option<Found> {
    places.into_iter().find_map(|path| {
        let version = probe(&path)?;
        Some(Found { path, version })
    })
}

/// The version the program at `path` reports, `None` when it does not run.
pub(super) fn version(path: &Path) -> Option<String> {
    let answer = ask(path, &["--version"]).ok()?;
    answer.ok.then_some(())?;
    parse_version(&answer.out)
}

/// What a program answered: whether it succeeded, and what it wrote to its
/// output and to its errors.
pub(super) struct Answer {
    pub(super) ok: bool,
    pub(super) out: String,
    pub(super) err: String,
}

/// Run the program at `path` with `args`, with no input, and read its answer,
/// ending it when it has not answered in time.
///
/// # Errors
///
/// When it does not start, or does not answer in time.
pub(super) fn ask(path: &Path, args: &[&str]) -> io::Result<Answer> {
    answer(quiet(path).args(args), ANSWER)
}

/// Start the program at `path` with `args`, write it `lines`, and give `read`
/// each line it writes back until that makes something of one. Its input stays
/// open until then, since a program may end without answering once it closes.
///
/// # Errors
///
/// When it does not start, ends without the answer, or does not give it in time.
pub(super) fn converse<T>(
    path: &Path,
    args: &[&str],
    lines: &[String],
    read: impl FnMut(&str) -> Option<T>,
) -> io::Result<T> {
    let mut command = Command::new(path);
    command.args(args);
    heard(command, lines, read, ANSWER)
}

// The first thing `read` makes of what `command` writes within `limit`, once
// told `lines`. It is ended either way.
fn heard<T>(
    command: Command,
    lines: &[String],
    mut read: impl FnMut(&str) -> Option<T>,
    limit: Duration,
) -> io::Result<T> {
    let deadline = Instant::now() + limit;
    let spawned = start_group(command, |input| {
        for line in lines {
            writeln!(input, "{line}")?;
        }
        input.flush()
    })?;
    let (output, mut errors) = (spawned.output, spawned.errors);
    let (sender, written) = sync_channel(WAITING);
    // Each ends once the program does, or once nothing listens.
    let threads = [
        std::thread::Builder::new()
            .name("agent-answer".to_string())
            .spawn(move || {
                let mut output = BufReader::new(output);
                while let Some(line) = next_line(&mut output).transpose() {
                    let failed = line.is_err();
                    if sender.send(line).is_err() || failed {
                        break;
                    }
                }
            }),
        std::thread::Builder::new()
            .name("agent-errors".to_string())
            .spawn(move || drop(io::copy(&mut errors, &mut io::sink()))),
    ];
    let listen = || {
        for thread in threads {
            thread?;
        }
        loop {
            // Checked each time, as a line that waits is given even when no
            // time is left.
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(late(limit));
            }
            match written.recv_timeout(left) {
                Ok(line) => {
                    if let Some(answer) = read(&line?) {
                        return Ok(answer);
                    }
                }
                Err(RecvTimeoutError::Timeout) => return Err(late(limit)),
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(io::Error::other("it ended without an answer"));
                }
            }
        }
    };
    let answer = listen();
    // With what it started, which a wrapper leaves running otherwise.
    end_group(spawned.pid);
    spawned.process.kill();
    spawned.process.wait();
    answer
}

// The next line of `output`, or none at its end.
fn next_line(output: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut line = Vec::new();
    if output.take(LONGEST).read_until(b'\n', &mut line)? == 0 {
        return Ok(None);
    }
    if line.len() as u64 == LONGEST && line.last() != Some(&b'\n') {
        return Err(io::Error::other("it wrote a line too long to read"));
    }
    Ok(Some(String::from_utf8_lossy(&line).trim_end().to_string()))
}

fn late(limit: Duration) -> io::Error {
    io::Error::new(
        io::ErrorKind::TimedOut,
        format!("it did not answer within {} s", limit.as_secs()),
    )
}

// Run `command` and read what it writes, ending it when it has not ended
// within `limit`.
fn answer(command: &mut Command, limit: Duration) -> io::Result<Answer> {
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let read = |pipe: Option<Box<dyn Read + Send>>| {
        std::thread::Builder::new()
            .name("agent-answer".to_string())
            .spawn(move || {
                let mut bytes = Vec::new();
                if let Some(pipe) = pipe {
                    drop(pipe.take(LONGEST).read_to_end(&mut bytes));
                }
                String::from_utf8_lossy(&bytes).into_owned()
            })
    };
    let out = read(
        child
            .stdout
            .take()
            .map(|p| Box::new(p) as Box<dyn Read + Send>),
    )?;
    let err = read(
        child
            .stderr
            .take()
            .map(|p| Box::new(p) as Box<dyn Read + Send>),
    )?;
    let deadline = Instant::now() + limit;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if Instant::now() >= deadline {
            drop(child.kill());
            drop(child.wait());
            return Err(late(limit));
        }
        std::thread::sleep(POLL);
    };
    let joined = |reader: std::thread::JoinHandle<String>| {
        reader
            .join()
            .map_err(|_| io::Error::other("its output could not be read"))
    };
    Ok(Answer {
        ok: status.success(),
        out: joined(out)?,
        err: joined(err)?,
    })
}

// A command for `path` with no input.
fn quiet(path: &Path) -> Command {
    let mut command = Command::new(path);
    command.stdin(Stdio::null());
    command
}

// The first word that starts with a digit: `2.1.347 (Claude Code)` is
// version 2.1.347, as `codex-cli 0.179.0` is 0.179.0.
fn parse_version(text: &str) -> Option<String> {
    text.split_whitespace()
        .find(|word| word.starts_with(|c: char| c.is_ascii_digit()))
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::agent::provider::provider;

    #[cfg(unix)]
    #[test]
    fn a_program_that_answers_is_read_and_one_that_hangs_is_ended() {
        let echoed = ask(Path::new("echo"), &["2.1.0"]).unwrap();
        assert!(echoed.ok);
        assert_eq!(parse_version(&echoed.out).as_deref(), Some("2.1.0"));
        let said = answer_of("echo oops >&2; exit 1");
        assert!(!said.ok);
        assert_eq!(said.err.trim(), "oops");
        let started = Instant::now();
        let hung = answer(
            quiet(Path::new("sleep")).arg("30"),
            Duration::from_millis(100),
        );
        assert_eq!(hung.err().unwrap().kind(), io::ErrorKind::TimedOut);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[cfg(unix)]
    fn answer_of(script: &str) -> Answer {
        answer(quiet(Path::new("sh")).args(["-c", script]), ANSWER).unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn a_program_is_listened_to_until_it_answers() {
        let talk = |script: &str, limit: Duration| {
            let mut command = Command::new("sh");
            command.args(["-c", script]);
            heard(
                command,
                &["one".to_string(), "two".to_string()],
                |line| line.strip_prefix("got ").map(str::to_string),
                limit,
            )
        };
        // It is still heard while it waits for more input.
        let echo = "read a; read b; echo hello; echo got $a $b; read c";
        assert_eq!(talk(echo, ANSWER).unwrap(), "one two");
        let ended = talk("read a; read b; echo hello", ANSWER).unwrap_err();
        assert_eq!(ended.to_string(), "it ended without an answer");
        let hung = talk("read a; read b; read c", Duration::from_millis(100));
        assert_eq!(hung.unwrap_err().kind(), io::ErrorKind::TimedOut);
        // What it started ends with it.
        let child = talk("sleep 30 & echo got $!; wait", ANSWER).unwrap();
        let alive = || {
            let mut look = Command::new("kill");
            look.args(["-0", &child]).stderr(Stdio::null());
            look.status().unwrap().success()
        };
        let started = Instant::now();
        while alive() {
            assert!(started.elapsed() < Duration::from_secs(5));
            std::thread::sleep(POLL);
        }
        // One that never stops writing lines is ended on time all the same.
        let started = Instant::now();
        let endless = talk("exec yes", Duration::from_millis(300));
        assert_eq!(endless.unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert!(started.elapsed() < Duration::from_secs(5));
        // One that fills its errors is still heard, and one endless line is not
        // waited out.
        let noisy = talk("head -c 1000000 /dev/zero >&2; echo got it", ANSWER);
        assert_eq!(noisy.unwrap(), "it");
        let unbroken = talk("exec cat /dev/zero", ANSWER).unwrap_err();
        assert_eq!(unbroken.to_string(), "it wrote a line too long to read");
    }

    #[test]
    fn a_configured_program_is_the_only_one_looked_for() {
        let claude = provider("claude").unwrap();
        let configured = Path::new("/opt/claude");
        assert_eq!(
            candidates(claude, Some(configured), Some(Path::new("/home/ada"))),
            [PathBuf::from("/opt/claude")]
        );
    }

    #[test]
    fn path_comes_before_the_installers_places() {
        let claude = provider("claude").unwrap();
        let program = program_file("claude");
        let home = Path::new("/home/ada");
        assert_eq!(
            candidates(claude, None, Some(home)),
            [
                PathBuf::from(&program),
                home.join(".local/bin").join(&program),
                home.join(".claude/local").join(&program),
            ]
        );
        assert_eq!(candidates(claude, None, None), [PathBuf::from(&program)]);
    }

    #[test]
    fn the_first_place_that_runs_is_found() {
        let places = vec![PathBuf::from("a"), PathBuf::from("b"), PathBuf::from("c")];
        let found = first(places.clone(), |path| {
            (path != Path::new("a")).then(|| format!("1.0 at {}", path.display()))
        });
        assert_eq!(
            found,
            Some(Found {
                path: "b".into(),
                version: "1.0 at b".into()
            })
        );
        assert_eq!(first(places, |_| None), None);
    }

    #[test]
    fn the_version_is_its_first_number() {
        assert_eq!(
            parse_version("2.1.347 (Claude Code)\n").as_deref(),
            Some("2.1.347")
        );
        assert_eq!(
            parse_version("codex-cli 0.179.0\n").as_deref(),
            Some("0.179.0")
        );
        assert_eq!(parse_version(""), None);
    }
}
