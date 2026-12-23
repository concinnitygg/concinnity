// What a comparison's runs say, side by side.

use std::io;
use std::path::PathBuf;

use crate::image::Score;
use crate::report::Report;

/// One run of one side.
pub(super) struct Run {
    pub(super) frame: PathBuf,
    pub(super) report: Report,
}

/// Every run made, in order.
#[derive(Default)]
pub(super) struct Runs {
    pub(super) before: Vec<Run>,
    pub(super) after: Vec<Run>,
}

impl Runs {
    /// Print the frames' scores and the times. A difference between the sides
    /// means something only past the one between runs of the same side, so
    /// each is printed with that beside it.
    pub(super) fn print(&self, at: f32) -> io::Result<()> {
        println!("\nframe at {at} s        {}", Score::HEADER);
        let across = self.before.iter().zip(&self.after);
        println!("before and after    {}", worst(across)?.row());
        let repeats = [&self.before, &self.after]
            .into_iter()
            .flat_map(|side| pairs(side));
        if self.before.len() > 1 {
            println!("runs of one side    {}", worst(repeats)?.row());
        }

        println!("\nmedian ms   before    after   change   spread");
        for (i, (name, _)) in Report::FIGURES.iter().enumerate() {
            let of = |side: &[Run]| Figure::of(side.iter().map(|run| run.report.figures[i]));
            println!("{name:<9} {}", row(&of(&self.before), &of(&self.after)));
        }
        self.unreliable().map_or(Ok(()), |why| {
            Err(io::Error::other(format!("the times say nothing: {why}")))
        })
    }

    // Why the times are not to be used, if they are not.
    fn unreliable(&self) -> Option<&'static str> {
        let any = |test: fn(&Report) -> bool| {
            let mut runs = self.before.iter().chain(&self.after);
            runs.any(|run| test(&run.report))
        };
        if any(|report| report.hidden > 0) {
            Some("the window was hidden or minimized for part of a run")
        } else if any(|report| report.frames == 0) {
            Some("a run ended before its warm-up did; give it a later --stop-at")
        } else if self.uneven() {
            Some("a run ended long before the others")
        } else {
            None
        }
    }

    // Whether a run measured much less than another, as one cut short does.
    fn uneven(&self) -> bool {
        let runs = self.before.iter().chain(&self.after);
        let seconds = runs.map(|run| run.report.seconds);
        let (least, most) = seconds.fold((f64::MAX, 0.0), |(least, most): (f64, f64), of| {
            (least.min(of), most.max(of))
        });
        least < most * 0.8
    }
}

// Every two of `items`.
fn pairs<T>(items: &[T]) -> impl Iterator<Item = (&T, &T)> {
    items
        .iter()
        .enumerate()
        .flat_map(|(i, a)| items[i + 1..].iter().map(move |b| (a, b)))
}

// The score of the pair that is furthest apart.
fn worst<'a>(pairs: impl Iterator<Item = (&'a Run, &'a Run)>) -> io::Result<Score> {
    let mut worst = Score::SAME;
    for (a, b) in pairs {
        let score = Score::of_files(&a.frame, &b.frame)?;
        if score.rmse > worst.rmse {
            worst = score;
        }
    }
    Ok(worst)
}

// One figure over one side's runs.
#[derive(Debug, PartialEq)]
struct Figure {
    median: f64,
    // From the least to the greatest, which one run does not have.
    spread: Option<f64>,
}

impl Figure {
    fn of(values: impl Iterator<Item = f64>) -> Self {
        let mut values: Vec<f64> = values.collect();
        values.sort_by(f64::total_cmp);
        let at = |i: usize| values.get(i).copied().unwrap_or_default();
        let last = values.len().saturating_sub(1);
        Self {
            median: f64::midpoint(at(last / 2), at(last.div_ceil(2))),
            spread: (last > 0).then(|| at(last) - at(0)),
        }
    }
}

// The change from `before` to `after` and the wider of their spreads, both as a
// share of `before`, so that one can be read against the other.
fn row(before: &Figure, after: &Figure) -> String {
    let change = after.median - before.median;
    let spread = before
        .spread
        .zip(after.spread)
        .map(|(before, after)| before.max(after));
    let share = |of: f64| (before.median > 0.0).then(|| of / before.median * 100.0);
    let or_none = |text: Option<String>| text.unwrap_or_else(|| "-".to_string());
    let mut row = format!(
        "{:>8.2} {:>8.2} {:>8} {:>8}",
        before.median,
        after.median,
        or_none(share(change).map(|of| format!("{of:+.1}%"))),
        or_none(spread.and_then(share).map(|of| format!("{of:.1}%"))),
    );
    if spread.is_some_and(|spread| change.abs() <= spread) {
        row.push_str("  within the spread");
    }
    row
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_is_read_against_the_spread_of_the_same_sides_runs() {
        let of = |values: &[f64]| Figure::of(values.iter().copied());
        let (median, spread) = (3.0, Some(7.0));
        assert_eq!(of(&[9.0, 2.0, 3.0]), Figure { median, spread });
        assert_eq!(of(&[8.0, 4.0]).median, 6.0);

        let before = of(&[9.5, 10.0, 10.5]);
        assert_eq!(
            row(&before, &of(&[11.9, 12.0, 12.2])),
            "   10.00    12.00   +20.0%    10.0%"
        );
        assert_eq!(
            row(&before, &of(&[9.0, 9.2, 9.6])),
            "   10.00     9.20    -8.0%    10.0%  within the spread"
        );
        // One run each has no spread, which is not a spread of none.
        assert_eq!(
            row(&of(&[10.0]), &of(&[10.0])),
            "   10.00    10.00    +0.0%        -"
        );
        assert_eq!(
            row(&of(&[0.0, 0.0]), &of(&[1.0, 1.0])),
            "    0.00     1.00        -        -"
        );
    }

    // The noise is the worst of any two runs of a side, not of two in a row.
    #[test]
    fn every_two_runs_of_a_side_are_compared() {
        let found: Vec<(&u8, &u8)> = pairs(&[1, 2, 3]).collect();
        assert_eq!(found, [(&1, &2), (&1, &3), (&2, &3)]);
        assert_eq!(pairs(&[1]).count(), 0);
    }

    #[test]
    fn a_hidden_window_or_a_short_run_makes_the_times_unusable() {
        let why = |frames, hidden, seconds| {
            let run = |frames, hidden, seconds| Run {
                frame: PathBuf::new(),
                report: Report {
                    frames,
                    seconds,
                    hidden,
                    figures: [1.0; 4],
                },
            };
            let runs = Runs {
                before: vec![run(90, 0, 5.5)],
                after: vec![run(frames, hidden, seconds)],
            };
            runs.unreliable().unwrap_or("fine")
        };
        assert_eq!(why(80, 0, 5.4), "fine");
        assert!(why(80, 4, 5.4).contains("hidden"));
        assert!(why(0, 0, 0.0).contains("warm-up"));
        assert!(why(74, 0, 2.1).contains("long before"));
    }
}
