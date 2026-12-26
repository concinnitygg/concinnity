//! What a session opens, and how one ends.

use std::path::PathBuf;

use concinnity_engine::launch::{LaunchArgs, Preferences};
use concinnity_runtime::runloop::{RunEnd, StopCause};

/// What a session runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    /// A .jsonl file, compiled in memory and reloaded as its files change. A
    /// relative path is the project's.
    File(PathBuf),
    /// The project's application, by its `AppConfig` name when there are
    /// several, cooked and played from its blobs.
    App(Option<String>),
}

/// A session to open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSpec {
    /// The project's folder: its assets folder holds what it reads, and what
    /// it writes is kept for it outside the project.
    pub project: PathBuf,
    /// What it runs.
    pub source: Source,
    /// The window's width and height when it opens, over the world's own.
    pub window_size: Option<[u32; 2]>,
    /// What its launch asks of the run.
    pub launch: LaunchArgs,
    /// What the person running it prefers, under its launch and the app.
    pub preferences: Preferences,
    /// Whether frames draw freely, as a run's do, rather than only when the
    /// driver asks for them.
    pub play: bool,
    /// Whether a window shows an application's cook as it runs, and the world
    /// then opens in it.
    pub loading: bool,
    /// Whether the world starts without the player's saves and settings, and
    /// stores neither.
    pub fresh: bool,
}

impl SessionSpec {
    /// `source` in the project at `project`, with default launch settings.
    pub fn new(project: impl Into<PathBuf>, source: Source) -> Self {
        Self {
            project: project.into(),
            source,
            window_size: None,
            launch: LaunchArgs::NONE,
            preferences: Preferences::default(),
            play: false,
            loading: false,
            fresh: false,
        }
    }
}

/// How a session ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionEnd {
    /// Its driver was done with it.
    Closed,
    /// The app shut down: the `shutdown` verb, Ctrl+C, or a stop of its own.
    Shutdown,
    /// Its benchmark ran to the end.
    BenchmarkFinished,
    /// The player closed the window.
    WindowClosed,
    /// Too many frames in a row failed to draw.
    FramesFailed,
    /// The graphics device was lost, with its detail.
    DeviceLost(String),
}

impl SessionEnd {
    // How a run that ended as `end` ended the session, `closed` when the driver
    // had already returned.
    pub(super) fn of(end: RunEnd, closed: bool) -> Self {
        match end {
            RunEnd::Stopped(Some(StopCause::BenchmarkFinished)) => Self::BenchmarkFinished,
            RunEnd::Stopped(Some(StopCause::DeviceLost(detail))) => Self::DeviceLost(detail),
            RunEnd::Stopped(Some(StopCause::WindowClosed)) => Self::WindowClosed,
            RunEnd::Stopped(Some(StopCause::FramesFailed)) => Self::FramesFailed,
            RunEnd::Canceled if closed => Self::Closed,
            RunEnd::Canceled | RunEnd::Stopped(None) => Self::Shutdown,
        }
    }
}

impl std::fmt::Display for SessionEnd {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Closed => f.write_str("closed"),
            Self::Shutdown => f.write_str("the app shut down"),
            Self::BenchmarkFinished => f.write_str("the benchmark finished"),
            Self::WindowClosed => f.write_str("the window was closed"),
            Self::FramesFailed => f.write_str("rendering failed too many frames in a row"),
            Self::DeviceLost(detail) => write!(f, "device lost ({detail})"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_ends_the_session_by_its_cause() {
        let lost = StopCause::DeviceLost("removed".to_string());
        for (end, closed, expected) in [
            (RunEnd::Canceled, true, SessionEnd::Closed),
            (RunEnd::Canceled, false, SessionEnd::Shutdown),
            (RunEnd::Stopped(None), false, SessionEnd::Shutdown),
            (
                RunEnd::Stopped(Some(StopCause::WindowClosed)),
                false,
                SessionEnd::WindowClosed,
            ),
            (
                RunEnd::Stopped(Some(StopCause::FramesFailed)),
                false,
                SessionEnd::FramesFailed,
            ),
            (
                RunEnd::Stopped(Some(lost)),
                true,
                SessionEnd::DeviceLost("removed".to_string()),
            ),
        ] {
            assert_eq!(SessionEnd::of(end, closed), expected);
        }
    }

    // Only the benchmark's own stop says so: a stop with no cause, as a quit
    // from a menu is, shut the app down whatever it was running.
    #[test]
    fn only_a_benchmarks_own_stop_finished_it() {
        let finished = RunEnd::Stopped(Some(StopCause::BenchmarkFinished));
        assert_eq!(
            SessionEnd::of(finished, false),
            SessionEnd::BenchmarkFinished
        );
        assert_eq!(
            SessionEnd::BenchmarkFinished.to_string(),
            "the benchmark finished"
        );
        assert_eq!(
            SessionEnd::of(RunEnd::Stopped(None), false),
            SessionEnd::Shutdown
        );
    }
}
