//! Status lines for people: one short line on what a long task is doing, with
//! how far along it is. A task reports through a [`Reporter`], which knows
//! nothing of where the lines go; the server hands its page each one.
//!
//!   cook      lines for a cook's stages
//!   download  lines for a download's progress
//!   pace      how often a busy task reports

mod cook;
mod download;
mod pace;

use std::fmt;
use std::sync::Arc;

pub(crate) use cook::CookLines;
pub(crate) use download::DownloadLines;
pub(crate) use pace::Pace;

/// Where a status line's task stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    /// Still going.
    Running,
    /// Over, and it went well.
    Done,
    /// Over, and it did not.
    Failed,
}

/// One status line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Status<'a> {
    pub(crate) line: &'a str,
    /// How much of the task is done, from 0 to 1, when it can say.
    pub(crate) progress: Option<f32>,
    pub(crate) state: State,
}

type Sink = dyn Fn(&Status<'_>) + Send + Sync;

/// Where a task reports its status. Copies report to the same place.
#[derive(Clone, Default)]
pub struct Reporter(Option<Arc<Sink>>);

impl Reporter {
    /// Hand each status line to `sink`.
    pub(crate) fn new(sink: impl Fn(&Status<'_>) + Send + Sync + 'static) -> Self {
        Self(Some(Arc::new(sink)))
    }

    /// Report nowhere.
    pub fn none() -> Self {
        Self(None)
    }

    /// Report here and to `sink` too.
    pub(crate) fn also(&self, sink: impl Fn(&Status<'_>) + Send + Sync + 'static) -> Self {
        let here = self.clone();
        Self::new(move |status| {
            if let Some(first) = &here.0 {
                first(status);
            }
            sink(status);
        })
    }

    pub(crate) fn running(&self, line: &str, progress: Option<f32>) {
        self.report(line, progress, State::Running);
    }

    pub(crate) fn done(&self, line: &str) {
        self.report(line, Some(1.0), State::Done);
    }

    pub(crate) fn failed(&self, line: &str) {
        self.report(line, None, State::Failed);
    }

    fn report(&self, line: &str, progress: Option<f32>, state: State) {
        if let Some(sink) = &self.0 {
            sink(&Status {
                line,
                progress: progress.map(|p| p.clamp(0.0, 1.0)),
                state,
            });
        }
    }
}

impl fmt::Debug for Reporter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.0.is_some() {
            "Reporter"
        } else {
            "Reporter(none)"
        })
    }
}

/// `done` of `total` as a fraction, `None` when there is no total.
pub(crate) fn fraction(done: u64, total: u64) -> Option<f32> {
    #[expect(clippy::cast_precision_loss, reason = "a fraction for a progress bar")]
    (total > 0).then(|| done.min(total) as f32 / total as f32)
}

/// A byte count to one decimal place in megabytes.
pub(crate) fn megabytes(bytes: u64) -> String {
    #[expect(clippy::cast_precision_loss, reason = "a size to one decimal")]
    let megabytes = bytes as f64 / 1e6;
    format!("{megabytes:.1} MB")
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Mutex;

    use super::*;

    /// Every line a reporter was handed.
    pub(crate) type Kept = Arc<Mutex<Vec<(String, Option<f32>, State)>>>;

    /// A reporter that keeps every line, and what it kept.
    pub(crate) fn kept() -> (Reporter, Kept) {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&lines);
        let reporter = Reporter::new(move |status| {
            sink.lock()
                .unwrap()
                .push((status.line.to_string(), status.progress, status.state));
        });
        (reporter, lines)
    }

    #[test]
    fn each_line_says_where_its_task_stands() {
        let (reporter, lines) = kept();
        reporter.running("Downloading", Some(1.5));
        reporter.done("Installed");
        reporter.failed("Offline");
        Reporter::none().done("unseen");
        assert_eq!(
            *lines.lock().unwrap(),
            [
                ("Downloading".to_string(), Some(1.0), State::Running),
                ("Installed".to_string(), Some(1.0), State::Done),
                ("Offline".to_string(), None, State::Failed),
            ]
        );
    }

    #[test]
    fn a_reporter_can_report_to_a_second_place() {
        let (reporter, first) = kept();
        let (second, kept_second) = kept();
        let both = reporter.also(move |status| second.running(status.line, status.progress));
        both.running("Compiling", Some(0.5));
        Reporter::none().also(|_| {}).done("unseen");
        assert_eq!(first.lock().unwrap().len(), 1);
        assert_eq!(
            *kept_second.lock().unwrap(),
            [("Compiling".to_string(), Some(0.5), State::Running)]
        );
    }

    #[test]
    fn a_fraction_needs_a_total() {
        assert_eq!(fraction(1, 4), Some(0.25));
        assert_eq!(fraction(9, 4), Some(1.0));
        assert_eq!(fraction(1, 0), None);
        assert_eq!(megabytes(12_345_678), "12.3 MB");
    }

    #[test]
    fn a_state_reads_as_a_word() {
        assert_eq!(serde_json::to_value(State::Failed).unwrap(), "failed");
    }
}
