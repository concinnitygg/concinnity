//! Finding an agent program and whether it is signed in. The user installs
//! and signs in to it themselves; the server only runs it and never handles
//! its credentials. What differs per program is its provider's.

use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::Serialize;

use super::provider::Provider;

// How long the program has to say its version or its sign-in, since the page
// waits on it.
const ANSWER: Duration = Duration::from_secs(10);

// How often a wait for its answer looks again.
const POLL: Duration = Duration::from_millis(20);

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

/// A program's file name on this system: `name`, with `.exe` on Windows.
pub(super) fn executable(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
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
    let mut places = vec![PathBuf::from(executable(provider.program))];
    if let Some(home) = home {
        places.extend((provider.installed)(home));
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
                if let Some(mut pipe) = pipe {
                    drop(pipe.read_to_end(&mut bytes));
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
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("it did not answer within {} s", limit.as_secs()),
            ));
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
        let program = executable("claude");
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
