//! Who wrote each line of a file: told by the line's text, so it stays true as
//! other lines come, go and move. A line a task leaves as it was, though it
//! writes the whole file, is not that task's.

use std::collections::BTreeMap;

/// Which task wrote each line of one file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Lines {
    // By the text of a line some task wrote, who wrote it each time it is in the
    // file, from the first: none where no task did.
    by: BTreeMap<String, Vec<Option<String>>>,
    // The task that last changed the file.
    last: Option<String>,
}

impl Lines {
    /// Task `task` makes the file, which holds `was`, hold `now`.
    pub(super) fn change(&mut self, task: &str, was: &str, now: &str) {
        let was = counted(was);
        let mut by = BTreeMap::new();
        for (line, times) in counted(now) {
            let mut wrote = self.by.remove(line).unwrap_or_default();
            // Something else may have changed the file since the last task did.
            wrote.resize(was.get(line).copied().unwrap_or_default(), None);
            wrote.resize(times, Some(task.to_string()));
            if wrote.iter().any(Option::is_some) {
                by.insert(line.to_string(), wrote);
            }
        }
        self.by = by;
        self.last = Some(task.to_string());
    }
}

// How many times each line is in `text`.
fn counted(text: &str) -> BTreeMap<&str, usize> {
    let mut times = BTreeMap::new();
    for line in text.lines() {
        *times.entry(line).or_default() += 1;
    }
    times
}

/// What a file holds, and who wrote it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Authored {
    pub(super) text: String,
    pub(super) lines: Lines,
}

impl Authored {
    /// The task that wrote the 1-based line `line`, if one did.
    pub(super) fn wrote(&self, line: usize) -> Option<&str> {
        let at = line.checked_sub(1)?;
        let text = self.text.lines().nth(at)?;
        let before = self.text.lines().take(at).filter(|l| *l == text).count();
        self.lines.by.get(text)?.get(before)?.as_deref()
    }

    /// The task that last changed it.
    pub(super) fn last(&self) -> Option<&str> {
        self.lines.last.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Who wrote each line of the file holding `text`.
    fn authors(lines: &Lines, text: &str) -> Vec<String> {
        let file = Authored {
            text: text.to_string(),
            lines: lines.clone(),
        };
        (1..=text.lines().count())
            .map(|line| file.wrote(line).unwrap_or("-").to_string())
            .collect()
    }

    #[test]
    fn a_line_is_the_tasks_that_wrote_it_wherever_it_moves() {
        let mut lines = Lines::default();
        lines.change("1", "user\n", "user\nmarket\n");
        lines.change("2", "user\nmarket\n", "lamps\nmarket\nuser\n");
        assert_eq!(authors(&lines, "lamps\nmarket\nuser\n"), ["2", "1", "-"]);
        // The user adds a line, and takes the market's out and puts it back.
        lines.change("2", "mine\nlamps\nuser\n", "mine\nlamps\nuser\nmore\n");
        let after = "mine\nlamps\nuser\nmore\nmarket\n";
        assert_eq!(authors(&lines, after), ["-", "2", "-", "2", "-"]);
        assert_eq!(authors(&lines, "\n"), ["-"]);
    }

    #[test]
    fn a_line_changed_is_the_tasks_that_changed_it() {
        let mut lines = Lines::default();
        lines.change("1", "a\n", "b\n");
        lines.change("2", "b\n", "c\n");
        assert_eq!(authors(&lines, "c\n"), ["2"]);
        assert_eq!(authors(&lines, "b\n"), ["-"]);
    }

    // The second of two alike is the one a duplicate is reported at.
    #[test]
    fn lines_alike_are_told_apart_in_order() {
        let mut lines = Lines::default();
        lines.change("1", "a\n", "a\na\n");
        lines.change("2", "a\na\n", "a\nb\na\na\n");
        assert_eq!(authors(&lines, "a\nb\na\na\n"), ["-", "2", "1", "2"]);
        lines.change("2", "a\nb\na\na\n", "a\n");
        assert_eq!(authors(&lines, "a\n"), ["-"]);
    }

    #[test]
    fn line_ends_and_a_missing_last_one_change_no_line() {
        let mut lines = Lines::default();
        lines.change("1", "a\r\nb", "a\nb\nc\n");
        assert_eq!(authors(&lines, "a\nb\nc\n"), ["-", "-", "1"]);
    }
}
