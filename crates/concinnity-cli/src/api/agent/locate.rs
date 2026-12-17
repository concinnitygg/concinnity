//! Finding the agent program and whether it is signed in. The user installs and
//! signs in to it themselves; the server only runs it and never handles its
//! credentials.

use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::Value;

// The program's name, which the OS looks for on `PATH`.
const PROGRAM: &str = if cfg!(windows) {
    "claude.exe"
} else {
    "claude"
};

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

/// The places the program is looked for, in order: the configured one alone
/// when there is one, else `PATH` and then where its installers put it in
/// `home`.
pub(super) fn candidates(configured: Option<&Path>, home: Option<&Path>) -> Vec<PathBuf> {
    if let Some(path) = configured {
        return vec![path.to_path_buf()];
    }
    let mut places = vec![PathBuf::from(PROGRAM)];
    if let Some(home) = home {
        places.push(home.join(".local").join("bin").join(PROGRAM));
        places.push(home.join(".claude").join("local").join(PROGRAM));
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
    let (ok, out) = answer(quiet(path).arg("--version"), ANSWER).ok()?;
    ok.then_some(())?;
    parse_version(&out)
}

/// Whether the program at `path` is signed in.
pub(super) fn login(path: &Path) -> Login {
    match answer(quiet(path).args(["auth", "status", "--json"]), ANSWER) {
        Ok((_, out)) => parse_login(&out),
        Err(e) => Login::Unknown { why: e.to_string() },
    }
}

// Run `command` and read what it writes, ending it when it has not ended
// within `limit`. Returns whether it succeeded, and its output.
fn answer(command: &mut Command, limit: Duration) -> io::Result<(bool, String)> {
    let mut child = command.stdout(Stdio::piped()).spawn()?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("its output was not opened"))?;
    let reader = std::thread::Builder::new()
        .name("agent-answer".to_string())
        .spawn(move || {
            let mut bytes = Vec::new();
            drop(stdout.read_to_end(&mut bytes));
            bytes
        })?;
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
    let bytes = reader
        .join()
        .map_err(|_| io::Error::other("its output could not be read"))?;
    Ok((
        status.success(),
        String::from_utf8_lossy(&bytes).into_owned(),
    ))
}

// A command for `path` with no input and nothing on the server's terminal.
fn quiet(path: &Path) -> Command {
    let mut command = Command::new(path);
    command.stdin(Stdio::null()).stderr(Stdio::null());
    command
}

// `2.1.347 (Claude Code)` is version 2.1.347.
fn parse_version(text: &str) -> Option<String> {
    text.split_whitespace().next().map(str::to_string)
}

fn parse_login(text: &str) -> Login {
    let Ok(status) = serde_json::from_str::<Value>(text) else {
        return Login::Unknown {
            why: "its sign-in status could not be read".to_string(),
        };
    };
    if status["loggedIn"] != true {
        return Login::Out;
    }
    let method = match status["authMethod"].as_str() {
        Some("claude.ai") => "subscription".to_string(),
        Some(other) => other.to_string(),
        None => "unknown".to_string(),
    };
    Login::In { method }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn a_program_that_answers_is_read_and_one_that_hangs_is_ended() {
        let (ok, out) = answer(quiet(Path::new("echo")).arg("2.1.0"), ANSWER).unwrap();
        assert!(ok);
        assert_eq!(parse_version(&out).as_deref(), Some("2.1.0"));
        let started = Instant::now();
        let hung = answer(
            quiet(Path::new("sleep")).arg("30"),
            Duration::from_millis(100),
        );
        assert_eq!(hung.unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn a_configured_program_is_the_only_one_looked_for() {
        let configured = Path::new("/opt/claude");
        assert_eq!(
            candidates(Some(configured), Some(Path::new("/home/ada"))),
            [PathBuf::from("/opt/claude")]
        );
    }

    #[test]
    fn path_comes_before_the_installers_places() {
        let home = Path::new("/home/ada");
        assert_eq!(
            candidates(None, Some(home)),
            [
                PathBuf::from(PROGRAM),
                home.join(".local/bin").join(PROGRAM),
                home.join(".claude/local").join(PROGRAM),
            ]
        );
        assert_eq!(candidates(None, None), [PathBuf::from(PROGRAM)]);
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
    fn the_version_is_its_first_word() {
        assert_eq!(
            parse_version("2.1.347 (Claude Code)\n").as_deref(),
            Some("2.1.347")
        );
        assert_eq!(parse_version(""), None);
    }

    #[test]
    fn a_sign_in_names_its_method() {
        let subscription = r#"{"loggedIn":true,"authMethod":"claude.ai","subscriptionType":"max"}"#;
        assert_eq!(
            parse_login(subscription),
            Login::In {
                method: "subscription".into()
            }
        );
        let key = r#"{"loggedIn":true,"authMethod":"api_key"}"#;
        assert_eq!(
            parse_login(key),
            Login::In {
                method: "api_key".into()
            }
        );
        assert_eq!(parse_login(r#"{"loggedIn":false}"#), Login::Out);
        assert!(matches!(
            parse_login("Not logged in"),
            Login::Unknown { .. }
        ));
    }
}
