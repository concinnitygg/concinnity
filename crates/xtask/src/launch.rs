// Running an app under `cn bench`, for a frame it saves or the times it
// reports, and for what it logged.

use std::fs::{self, File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use crate::app::App;
use crate::log::Findings;

const FRAME: &str = "frame.png";
const REPORT: &str = "report.json";
const LOG: &str = "run.log";

// The most problems a failed run's error lists, and the most lines of its log.
const LISTED: usize = 20;

// The steps the clock takes in a run that saves a frame. Measured steps would
// draw a frame of every run at another moment, and no two alike.
const FIXED_RATE: f32 = 60.0;

// The most frames in a row a run saves.
pub(crate) const MOST_FRAMES: u16 = 240;

// Seconds such a run goes on past the frame, for the frame to be written.
const MARGIN: f32 = 0.5;

/// What a run is for.
#[derive(Clone, Copy)]
pub(crate) enum Purpose {
    /// The frame it draws this many seconds in. Its clock takes fixed steps,
    /// so its frame times mean nothing.
    Frame(f32),
    /// This many frames in a row, the first this many seconds in, on the same
    /// clock.
    Frames(f32, u16),
    /// What its frames cost up to this many seconds in.
    Times(f32),
}

impl Purpose {
    // The files the run leaves.
    fn files(self) -> Vec<String> {
        match self {
            Self::Frame(_) => vec![FRAME.to_string()],
            Self::Frames(_, count) => (0..count).map(|i| format!("frame-{i:03}.png")).collect(),
            Self::Times(_) => vec![REPORT.to_string()],
        }
    }

    // The files a run like it may have left: a longer row of frames leaves more.
    fn earlier(self) -> Vec<String> {
        match self {
            Self::Frames(at, _) => Self::Frames(at, MOST_FRAMES).files(),
            other => other.files(),
        }
    }
}

/// One run to make.
pub(crate) struct Launch<'a> {
    pub(crate) cn: &'a Path,
    pub(crate) app: &'a App,
    /// The folder the frame or the report goes in, and the log, in place of an
    /// earlier run's.
    pub(crate) out: &'a Path,
    /// The folder the run keeps its settings, saves and caches in, apart from
    /// the person's. Each run starts with no settings or saves there; the
    /// caches stay, so shaders compile once.
    pub(crate) state: &'a Path,
    pub(crate) purpose: Purpose,
    /// Whether the graphics API's validation layer checks the run, unless
    /// `flags` say.
    pub(crate) validate: bool,
    pub(crate) flags: &'a [String],
    pub(crate) timeout: Duration,
}

/// A run that ended well.
pub(crate) struct Ran {
    /// The frames or the report it was for.
    pub(crate) files: Vec<PathBuf>,
    pub(crate) log: PathBuf,
    pub(crate) validated: bool,
}

impl Ran {
    /// The first of its files, for a run that is for one.
    pub(crate) fn file(&self) -> &Path {
        &self.files[0]
    }
}

impl Launch<'_> {
    /// Run the app and wait for it to end.
    ///
    /// Fails when it exits with an error or does not end in time, when its log
    /// shows a problem, and when it does not leave the file it is for.
    pub(crate) fn run(&self) -> io::Result<Ran> {
        let made: Vec<PathBuf> = self
            .purpose
            .files()
            .iter()
            .map(|file| self.out.join(file))
            .collect();
        let log = self.out.join(LOG);
        fs::create_dir_all(self.out)?;
        for earlier in self.purpose.earlier() {
            removed(fs::remove_file(self.out.join(earlier)))?;
        }
        removed(fs::remove_file(&log))?;
        removed(fs::remove_file(self.state.join("settings")))?;
        removed(fs::remove_dir_all(self.state.join("saves")))?;

        let file = File::create(&log)?;
        let child = Command::new(self.cn)
            .args(["bench", "-f"])
            .arg(&self.app.file)
            .arg("--state-dir")
            .arg(self.state)
            .arg("--screenshots-dir")
            .arg(self.out)
            .args(self.flags())
            .current_dir(&self.app.project)
            // Plain text, for the log to be read.
            .env("NO_COLOR", "1")
            .stdin(Stdio::null())
            .stdout(file.try_clone()?)
            .stderr(file)
            .spawn()
            .map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!("could not run {}: {e}", self.cn.display()),
                )
            })?;
        let status = Running(child).wait(self.timeout)?;

        let text = String::from_utf8_lossy(&fs::read(&log)?).into_owned();
        let found = Findings::of(&text);
        let why = match status {
            None => format!("did not end within {} s", self.timeout.as_secs()),
            Some(status) if !status.success() => format!("failed ({status})"),
            Some(_) if !found.problems.is_empty() => "logged problems".to_string(),
            Some(_) => match made.iter().find(|file| !file.is_file()) {
                Some(missing) => format!("left no {}", missing.display()),
                None => {
                    return Ok(Ran {
                        files: made,
                        log,
                        validated: found.validated,
                    });
                }
            },
        };
        Err(io::Error::other(format!(
            "the run {why}:\n{}\nits log is {}",
            shown(&found, &text),
            log.display()
        )))
    }

    // The person's flags and what the run is for, with the HUD off and the
    // validation this run wants unless they say otherwise.
    fn flags(&self) -> Vec<String> {
        let validation = if self.validate {
            "--graphics-validation"
        } else {
            "--no-graphics-validation"
        };
        let mut flags = self.flags.to_vec();
        for default in ["--no-hud", validation] {
            let name = default.trim_start_matches("--").trim_start_matches("no-");
            let given =
                |flag: &String| *flag == format!("--{name}") || *flag == format!("--no-{name}");
            if !self.flags.iter().any(given) {
                flags.push(default.to_string());
            }
        }
        let stop_at = match self.purpose {
            Purpose::Frame(at) | Purpose::Frames(at, _) => {
                let rate = given_rate(self.flags).unwrap_or_else(|| {
                    flags.extend(["--fixed-frame-rate".to_string(), FIXED_RATE.to_string()]);
                    FIXED_RATE
                });
                // Frames due at one moment are saved from that frame on, one each.
                let files = self.purpose.files();
                let last = (files.len() - 1) as f32 / rate;
                for file in files {
                    flags.extend(["--screenshot-at".to_string(), format!("{at}:{file}")]);
                }
                at + last + MARGIN
            }
            Purpose::Times(until) => {
                let report = self.out.join(REPORT);
                flags.extend(["--report".to_string(), report.display().to_string()]);
                until
            }
        };
        flags.extend(["--stop-at".to_string(), stop_at.to_string()]);
        flags
    }
}

// The steps a second the person's flags set the clock to, when they do. One
// that does not read as a rate counts as the default; `cn bench` refuses it.
fn given_rate(flags: &[String]) -> Option<f32> {
    const FLAG: &str = "--fixed-frame-rate";
    let at = flags.iter().position(|flag| flag.starts_with(FLAG))?;
    let value = match flags[at].strip_prefix(FLAG)?.strip_prefix('=') {
        Some(value) => Some(value),
        None => flags.get(at + 1).map(String::as_str),
    };
    let rate = value.and_then(|v| v.parse().ok()).filter(|r| *r > 0.0);
    Some(rate.unwrap_or(FIXED_RATE))
}

/// The checkout's folder for what these commands write, held while this lives:
/// two of them at once would write over each other's runs.
#[must_use = "the folder is held only while this lives"]
pub(crate) struct Held(#[expect(dead_code, reason = "open for the lock it carries")] File);

/// Hold the checkout's folder for what these commands write, made when it is
/// not there, and return where it is.
pub(crate) fn hold(root: &Path) -> io::Result<(Held, PathBuf)> {
    let folder = root.join("target").join("xtask");
    fs::create_dir_all(&folder)?;
    let file = File::create(folder.join("lock"))?;
    match file.try_lock() {
        Ok(()) => Ok((Held(file), folder)),
        Err(TryLockError::WouldBlock) => Err(io::Error::new(
            io::ErrorKind::ResourceBusy,
            "another `cargo xtask capture`, `noise` or `ab` is running in this checkout",
        )),
        Err(TryLockError::Error(e)) => Err(e),
    }
}

/// What removing something that may not be there came to.
pub(crate) fn removed(outcome: io::Result<()>) -> io::Result<()> {
    match outcome {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        outcome => outcome,
    }
}

// What went wrong as the log has it: the problems found, else its last lines.
fn shown(found: &Findings, log: &str) -> String {
    if found.problems.is_empty() {
        let lines: Vec<&str> = log.lines().collect();
        return lines[lines.len().saturating_sub(LISTED)..].join("\n");
    }
    let mut shown: Vec<String> = found
        .problems
        .iter()
        .take(LISTED)
        .map(|(problem, count)| match count {
            1 => format!("  {problem}"),
            _ => format!("  {problem} ({count} times)"),
        })
        .collect();
    let more = found.problems.len().saturating_sub(LISTED);
    if more > 0 {
        shown.push(format!("  and {more} more"));
    }
    shown.join("\n")
}

// A child process that does not outlive this.
struct Running(Child);

impl Running {
    // Wait for it to end, `None` when it has not after `limit`.
    fn wait(mut self, limit: Duration) -> io::Result<Option<ExitStatus>> {
        let started = Instant::now();
        loop {
            if let Some(status) = self.0.try_wait()? {
                return Ok(Some(status));
            }
            if started.elapsed() >= limit {
                return Ok(None);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        // Both do nothing to a process that has ended.
        let _ended = self.0.kill();
        let _reaped = self.0.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_testing::TempTree;

    #[test]
    fn a_flag_given_wins_over_its_default() {
        let app = App {
            file: PathBuf::new(),
            project: PathBuf::new(),
        };
        let flags = |given: &[&str], purpose, validate| {
            let given: Vec<String> = given.iter().map(ToString::to_string).collect();
            Launch {
                cn: Path::new(""),
                app: &app,
                out: Path::new(""),
                state: Path::new(""),
                purpose,
                validate,
                flags: &given,
                timeout: Duration::ZERO,
            }
            .flags()
            .join(" ")
        };
        assert_eq!(
            flags(&["--hud", "--vsync"], Purpose::Times(9.0), false),
            "--hud --vsync --no-graphics-validation --report report.json --stop-at 9"
        );
        assert_eq!(
            flags(&["--no-graphics-validation"], Purpose::Frame(2.0), true),
            "--no-graphics-validation --no-hud --fixed-frame-rate 60 \
             --screenshot-at 2:frame.png --stop-at 2.5"
        );
        assert_eq!(
            flags(&["--fixed-frame-rate=30"], Purpose::Frame(2.0), true),
            "--fixed-frame-rate=30 --no-hud --graphics-validation \
             --screenshot-at 2:frame.png --stop-at 2.5"
        );
        assert_eq!(
            flags(&[], Purpose::Frames(1.0, 4), false),
            "--no-hud --no-graphics-validation --fixed-frame-rate 60 \
             --screenshot-at 1:frame-000.png --screenshot-at 1:frame-001.png \
             --screenshot-at 1:frame-002.png --screenshot-at 1:frame-003.png --stop-at 1.55"
        );
        // A slower clock takes longer to reach the last frame.
        assert_eq!(
            flags(
                &["--fixed-frame-rate", "30"],
                Purpose::Frames(1.0, 4),
                false
            ),
            "--fixed-frame-rate 30 --no-hud --no-graphics-validation \
             --screenshot-at 1:frame-000.png --screenshot-at 1:frame-001.png \
             --screenshot-at 1:frame-002.png --screenshot-at 1:frame-003.png --stop-at 1.6"
        );
    }

    #[test]
    fn one_command_holds_the_folder_at_a_time() {
        let dir = TempTree::new();
        let (held, folder) = hold(dir.path()).unwrap();
        assert_eq!(folder, dir.join("target/xtask"));
        let busy = hold(dir.path()).err().unwrap();
        assert_eq!(busy.kind(), io::ErrorKind::ResourceBusy);
        drop(held);
        assert!(hold(dir.path()).is_ok());
    }
}
