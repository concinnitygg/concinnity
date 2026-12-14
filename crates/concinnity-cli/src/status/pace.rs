//! How often a busy task reports: a line per item would flood a page that
//! only shows the latest, so most are dropped.

use std::time::{Duration, Instant};

// The least time between two lines that are not the last.
const GAP: Duration = Duration::from_millis(100);

/// Decides which of a stream of lines to report.
#[derive(Debug, Default)]
pub(crate) struct Pace {
    last: Option<Instant>,
}

impl Pace {
    /// Whether to report a line at `now`: the first, the `last` one of its
    /// task, and otherwise one a short while after the one before.
    pub(crate) fn due(&mut self, now: Instant, last: bool) -> bool {
        let due = last || self.last.is_none_or(|before| now >= before + GAP);
        if due {
            self.last = Some(now);
        }
        due
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_spaced_out_but_the_last_always_shows() {
        let mut pace = Pace::default();
        let start = Instant::now();
        assert!(pace.due(start, false));
        assert!(!pace.due(start + GAP / 2, false));
        assert!(pace.due(start + GAP / 2, true));
        assert!(!pace.due(start + GAP, false));
        assert!(pace.due(start + GAP * 2, false));
    }
}
