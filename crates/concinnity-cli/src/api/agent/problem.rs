//! A problem a check found, and how a list of them is shown: one found in
//! many assets of a file is one line, and a long list or text is cut.

use std::borrow::Cow;
use std::collections::HashMap;

use concinnity_cook::Diagnostic;
use concinnity_cook::authoring::world::duplicate_id_message;

// How many lines a list the agent or the page is shown holds.
const SHOWN: usize = 50;

// How many runs of lines, or assets of one line, a problem found in many
// places names.
const PLACES: usize = 20;

/// A problem the check found, with where it is in the project when known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Problem {
    pub(super) file: Option<String>,
    /// Its 1-based line in the file.
    pub(super) line: Option<usize>,
    pub(super) diagnostic: Diagnostic,
}

impl Problem {
    /// One with no known place, which `text` says all of.
    pub(super) fn unplaced(text: String) -> Self {
        Self {
            file: None,
            line: None,
            diagnostic: Diagnostic::world(text),
        }
    }

    /// Whether `other` is the same problem, wherever its line now is.
    pub(super) fn same(&self, other: &Self) -> bool {
        self.file == other.file && self.diagnostic == other.diagnostic
    }
}

// The same problem in one or more assets of one type in one file.
type Group<'a> = Vec<&'a Problem>;

// Where the problem of `group` is, then what is wrong: `coins.jsonl:21-40:
// Behavior 'coin' and 19 more: ...`. The lines tell its assets apart; where
// several are written on one, such as a prefab's, their names do.
fn shown(group: &[&Problem]) -> String {
    let Some(first) = group.first() else {
        return String::new();
    };
    let mut lines: Vec<usize> = group.iter().filter_map(|problem| problem.line).collect();
    lines.sort_unstable();
    lines.dedup();
    let place = match &first.file {
        None => String::new(),
        Some(file) if lines.is_empty() => format!("{file}: "),
        Some(file) => format!("{file}:{}: ", spans(&lines)),
    };
    let Some(asset) = first.diagnostic.asset_ref().filter(|_| group.len() > 1) else {
        return format!("{place}{}", first.diagnostic);
    };
    let most = if lines.len() < group.len() { PLACES } else { 1 };
    let names: Vec<String> = group
        .iter()
        .filter_map(|problem| problem.diagnostic.asset_ref())
        .take(most)
        .map(|asset| format!("'{}'", asset.name))
        .collect();
    let more = match group.len() - names.len() {
        0 => String::new(),
        more => format!(" and {more} more"),
    };
    format!(
        "{place}{} {}{more}: {}",
        asset.type_name,
        names.join(", "),
        first.diagnostic.message()
    )
}

// The sorted `lines` as `3,7,21-40`: the first 20 runs of them, then `...`.
fn spans(lines: &[usize]) -> String {
    let runs: Vec<&[usize]> = lines.chunk_by(|a, b| a + 1 == *b).collect();
    let mut shown: Vec<String> = runs
        .iter()
        .take(PLACES)
        .filter_map(|run| match run {
            [] => None,
            [line] => Some(line.to_string()),
            [first, .., last] => Some(format!("{first}-{last}")),
        })
        .collect();
    if runs.len() > PLACES {
        shown.push("...".to_string());
    }
    shown.join(",")
}

/// `problems` a line each, the same one in many assets of a file in one line:
/// the first 50 lines, then how many more problems there are, if any.
pub(super) fn listed(problems: &[Problem]) -> Vec<String> {
    let mut groups: Vec<Group<'_>> = Vec::new();
    let mut at = HashMap::new();
    for problem in problems {
        let message = problem.diagnostic.message();
        let asset = problem.diagnostic.asset_ref();
        // A duplicate `$id` is one mistake, whatever the id. Any other name in
        // a message may be what is wrong, so it tells two problems apart.
        let message = if asset.is_some_and(|a| message == duplicate_id_message(&a.name)) {
            Cow::Owned(duplicate_id_message(""))
        } else {
            Cow::Borrowed(message)
        };
        let key = (&problem.file, asset.map(|a| &a.type_name), message);
        let n = *at.entry(key).or_insert(groups.len());
        if n == groups.len() {
            groups.push(Group::new());
        }
        groups[n].push(problem);
    }
    let left: usize = groups.iter().skip(SHOWN).map(Vec::len).sum();
    groups.truncate(SHOWN);
    let mut lines: Vec<String> = groups.iter().map(|group| shown(group)).collect();
    if left > 0 {
        lines.push(format!("and {left} more"));
    }
    lines
}

/// The first 50 of `lines`, then a line with how many more, if any.
pub(in crate::api) fn capped(lines: &[String]) -> Vec<String> {
    let mut kept: Vec<String> = lines.iter().take(SHOWN).cloned().collect();
    if lines.len() > SHOWN {
        kept.push(format!("and {} more", lines.len() - SHOWN));
    }
    kept
}

/// `text`, cut to about `most` bytes, saying so when it is: after a line, or
/// inside one that would leave out more than half of that.
pub(super) fn cut(text: &str, most: usize) -> String {
    if text.len() <= most {
        return text.to_string();
    }
    let mut kept = String::new();
    for line in text.lines() {
        if kept.len() + line.len() > most {
            if kept.len() < most / 2 {
                kept.push_str(&line[..line.floor_char_boundary(most - kept.len())]);
                kept.push('\n');
            }
            break;
        }
        kept.push_str(line);
        kept.push('\n');
    }
    kept.push_str("(the rest is left out)");
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn problem(file: &str, line: usize, name: &str, message: &str) -> Problem {
        Problem {
            file: Some(file.to_string()),
            line: Some(line),
            diagnostic: Diagnostic::asset("Behavior", name, message),
        }
    }

    #[test]
    fn the_same_problem_in_a_file_is_one_line() {
        let mut problems: Vec<Problem> = (21..=40)
            .map(|line| problem("coins.jsonl", line, &format!("coin{line}"), "bad `if`"))
            .collect();
        problems.push(problem("coins.jsonl", 3, "sign", "bad `if`"));
        problems.push(problem("coins.jsonl", 3, "sign", "no 'car.root'"));
        problems.push(problem("rocks.jsonl", 5, "rock", "bad `if`"));
        problems.push(Problem::unplaced("app.jsonl: no camera".to_string()));
        assert_eq!(
            listed(&problems),
            [
                "coins.jsonl:3,21-40: Behavior 'coin21' and 20 more: bad `if`",
                "coins.jsonl:3: Behavior 'sign': no 'car.root'",
                "rocks.jsonl:5: Behavior 'rock': bad `if`",
                "app.jsonl: no camera",
            ]
        );
    }

    // An asset that names its own id where another's belongs has a problem of
    // its own; a second asset of one id is the same mistake for any id.
    #[test]
    fn only_a_duplicate_id_groups_over_the_name_in_its_message() {
        let own = |name: &str| format!("mesh '{name}' not found");
        let problems = [
            problem("a.jsonl", 1, "a", &own("a")),
            problem("a.jsonl", 2, "b", &own("b")),
            problem("a.jsonl", 3, "a", &duplicate_id_message("a")),
            problem("a.jsonl", 4, "b", &duplicate_id_message("b")),
        ];
        let twice = duplicate_id_message("a");
        assert_eq!(
            listed(&problems),
            [
                "a.jsonl:1: Behavior 'a': mesh 'a' not found".to_string(),
                "a.jsonl:2: Behavior 'b': mesh 'b' not found".to_string(),
                format!("a.jsonl:3-4: Behavior 'a' and 1 more: {twice}"),
            ]
        );
    }

    #[test]
    fn assets_of_one_line_are_named() {
        let of = |count: usize| -> Vec<Problem> {
            (0..count)
                .map(|n| problem("a.jsonl", 3, &format!("p{n}"), "bad"))
                .collect()
        };
        assert_eq!(
            listed(&of(3)),
            ["a.jsonl:3: Behavior 'p0', 'p1', 'p2': bad"]
        );
        let many = listed(&of(25));
        assert!(many[0].ends_with("'p19' and 5 more: bad"), "{many:?}");
    }

    #[test]
    fn a_long_line_under_a_short_one_is_cut_not_dropped() {
        let kept = cut(&format!("Heading:\n{}", "\u{e9}".repeat(100)), 50);
        assert!(kept.starts_with("Heading:\n\u{e9}\u{e9}"), "{kept}");
        assert!(kept.ends_with("\u{e9}\n(the rest is left out)"), "{kept}");
        assert!(kept.len() < 80, "{kept}");
    }

    #[test]
    fn a_problem_on_many_lines_apart_names_the_first_twenty() {
        let lines: Vec<usize> = (0..30).map(|n| n * 2).collect();
        let shown = spans(&lines);
        assert!(shown.ends_with(",36,38,..."), "{shown}");
        assert_eq!(spans(&lines[..20]).split(',').count(), 20);
    }

    #[test]
    fn a_long_list_is_cut_to_fifty_lines_and_a_count_of_problems() {
        let mut problems: Vec<Problem> = (0..51)
            .map(|n| problem("a.jsonl", n + 1, "a", &format!("problem {n}")))
            .collect();
        problems.push(problem("a.jsonl", 90, "b", "problem 50"));
        let kept = listed(&problems);
        assert_eq!(kept.len(), 51);
        assert_eq!(kept[49], "a.jsonl:50: Behavior 'a': problem 49");
        assert_eq!(kept[50], "and 2 more");
        let lines: Vec<String> = (0..52).map(|i| i.to_string()).collect();
        let kept = capped(&lines);
        assert_eq!((kept.len(), kept[50].as_str()), (51, "and 2 more"));
        assert_eq!(capped(&lines[..3]), lines[..3]);
    }
}
