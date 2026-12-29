//! A cook's progress as status lines: one per stage as it starts, then its
//! count as items finish, such as "Compiling 120/340, 88 cached".

use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use concinnity_cook::{BuildProgress, BuildStage};

use super::{Pace, Reporter, fraction};

/// Reports a cook's progress, from whichever thread the cook reports on.
pub(crate) struct CookLines {
    status: Reporter,
    tally: Mutex<Tally>,
}

#[derive(Default)]
struct Tally {
    // The running stage's items the build cache already held.
    cached: u32,
    pace: Pace,
}

impl CookLines {
    pub(crate) fn new(status: Reporter) -> Self {
        Self {
            status,
            tally: Mutex::default(),
        }
    }

    /// Report the cook's `progress`.
    pub(crate) fn apply(&self, progress: BuildProgress<'_>) {
        self.apply_at(progress, Instant::now());
    }

    fn apply_at(&self, progress: BuildProgress<'_>, now: Instant) {
        // Held while reporting, so lines leave in the order they were counted.
        let mut tally = self.tally.lock().unwrap_or_else(PoisonError::into_inner);
        match progress {
            BuildProgress::Started { stage, total } => {
                *tally = Tally::default();
                tally.pace.due(now, false);
                let progress = fraction(0, u64::from(total));
                self.status.running(&line(stage, 0, total, 0), progress);
            }
            BuildProgress::ItemStarted { .. } => {}
            BuildProgress::ItemFinished {
                stage,
                done,
                total,
                reused,
                ..
            } => {
                tally.cached += u32::from(reused);
                if tally.pace.due(now, done >= total) {
                    let progress = fraction(u64::from(done), u64::from(total));
                    self.status
                        .running(&line(stage, done, total, tally.cached), progress);
                }
            }
        }
    }
}

// What a stage is doing, with its count once it has one.
fn line(stage: BuildStage, done: u32, total: u32, cached: u32) -> String {
    let doing = match stage {
        BuildStage::Import => "Importing",
        BuildStage::Compile => "Compiling",
        BuildStage::Write => "Writing",
        BuildStage::Thumbnails => "Rendering thumbnails",
    };
    let count = if total > 0 {
        format!(" {done}/{total}")
    } else {
        String::new()
    };
    let cached = if cached > 0 {
        format!(", {cached} cached")
    } else {
        String::new()
    };
    format!("{doing}{count}{cached}")
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::status::State;
    use crate::status::tests::kept;

    fn finished(done: u32, reused: bool) -> BuildProgress<'static> {
        BuildProgress::ItemFinished {
            stage: BuildStage::Compile,
            item: "asset",
            done,
            total: 4,
            reused,
        }
    }

    #[test]
    fn a_stage_counts_its_items_and_the_ones_cached() {
        let (reporter, lines) = kept();
        let cook = CookLines::new(reporter);
        let start = Instant::now();
        let later = |ms| start + Duration::from_millis(ms);
        cook.apply_at(
            BuildProgress::Started {
                stage: BuildStage::Compile,
                total: 4,
            },
            start,
        );
        cook.apply_at(finished(1, true), later(10));
        cook.apply_at(finished(2, true), later(200));
        cook.apply_at(finished(3, false), later(210));
        cook.apply_at(finished(4, false), later(220));
        let lines: Vec<(String, Option<f32>)> = lines
            .lock()
            .unwrap()
            .iter()
            .map(|(line, progress, state)| {
                assert_eq!(*state, State::Running);
                (line.clone(), *progress)
            })
            .collect();
        assert_eq!(
            lines,
            [
                ("Compiling 0/4".to_string(), Some(0.0)),
                ("Compiling 2/4, 2 cached".to_string(), Some(0.5)),
                ("Compiling 4/4, 2 cached".to_string(), Some(1.0)),
            ]
        );
    }

    #[test]
    fn a_stage_that_cannot_count_says_what_it_does() {
        assert_eq!(line(BuildStage::Write, 0, 0, 0), "Writing");
        assert_eq!(
            line(BuildStage::Thumbnails, 3, 9, 0),
            "Rendering thumbnails 3/9"
        );
    }

    // Each stage counts its own cached items.
    #[test]
    fn a_new_stage_starts_its_count_again() {
        let (reporter, lines) = kept();
        let cook = CookLines::new(reporter);
        let now = Instant::now();
        cook.apply_at(finished(4, true), now);
        cook.apply_at(
            BuildProgress::Started {
                stage: BuildStage::Write,
                total: 1,
            },
            now,
        );
        cook.apply_at(
            BuildProgress::ItemFinished {
                stage: BuildStage::Write,
                item: "blob",
                done: 1,
                total: 1,
                reused: false,
            },
            now,
        );
        let last = lines.lock().unwrap().last().unwrap().0.clone();
        assert_eq!(last, "Writing 1/1");
    }
}
