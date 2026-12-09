//! What a session opens, and how one ends.

use std::path::PathBuf;

use concinnity_engine::launch::LaunchArgs;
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

/// What a session shows over its world.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Ui {
    /// The world alone, as `concinnity run` shows it.
    #[default]
    Bare,
    /// The editor, opened on the source's .jsonl file.
    Editor,
}

/// A session to open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSpec {
    /// The project's root, which is where it reads its assets and writes its
    /// state.
    pub project: PathBuf,
    /// What it runs.
    pub source: Source,
    /// What it shows over its world.
    pub ui: Ui,
    /// The window's width and height when it opens, over the world's own.
    pub window_size: Option<[u32; 2]>,
    /// What its launch asks of the run.
    pub launch: LaunchArgs,
}

impl SessionSpec {
    /// `source` in the project at `project`, with no editor and default launch
    /// settings.
    pub fn new(project: impl Into<PathBuf>, source: Source) -> Self {
        Self {
            project: project.into(),
            source,
            ui: Ui::Bare,
            window_size: None,
            launch: LaunchArgs::NONE,
        }
    }

    /// This session under `ui`.
    #[must_use]
    pub fn with_ui(mut self, ui: Ui) -> Self {
        self.ui = ui;
        self
    }
}

/// How a session ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionEnd {
    /// Its driver was done with it.
    Closed,
    /// The app shut down: the `shutdown` verb, Ctrl+C, or a stop of its own.
    Shutdown,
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
}
