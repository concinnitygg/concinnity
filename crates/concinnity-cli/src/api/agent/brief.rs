//! What a fresh agent is told beside its prompt: the web skill, the decisions
//! noted so far, and the latest requests and how they went.

use super::run::{RunView, State};

// How many past requests a new agent is told of.
pub(super) const RECENT: usize = 5;

// How many decisions a new agent is told of, the latest kept.
const DECISIONS: usize = 50;

// The most characters of one prompt, summary, error or decision a new agent
// is told, so a long one cannot crowd out the rest.
const LINE: usize = 300;

/// The instructions for an agent working on a project with `decisions` noted
/// and `recent` requests before this one.
pub(super) fn system(skill: &str, decisions: &[String], recent: &[RunView]) -> String {
    let mut text = skill.trim_end().to_string();
    if !decisions.is_empty() {
        text.push_str(
            "\n\n## Decisions so far\n\nKeep to these unless the user asks otherwise.\n\n",
        );
        let skip = decisions.len().saturating_sub(DECISIONS);
        for decision in &decisions[skip..] {
            text.push_str("- ");
            text.push_str(&line(decision));
            text.push('\n');
        }
    }
    if !recent.is_empty() {
        text.truncate(text.trim_end().len());
        text.push_str("\n\n## Earlier requests\n\nOldest first.\n\n");
        for run in recent {
            text.push_str("- \"");
            text.push_str(&line(&run.prompt));
            text.push_str("\": ");
            text.push_str(&outcome(run));
            text.push('\n');
        }
    }
    text.truncate(text.trim_end().len());
    text.push('\n');
    text
}

// How `run` went, in a line.
fn outcome(run: &RunView) -> String {
    let summary = run.summary.as_deref().map(line);
    match run.state {
        State::Done => summary.unwrap_or_else(|| "done".to_string()),
        State::Undone => "undone by the user".to_string(),
        State::Stopped => "stopped by the user".to_string(),
        State::Failed => format!(
            "failed: {}",
            run.error.as_deref().map_or_else(String::new, line)
        ),
        State::Starting | State::Working | State::Asking | State::Checking => {
            "unfinished".to_string()
        }
    }
}

// `text` on one line, cut to `LINE` characters.
fn line(text: &str) -> String {
    let mut line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if let Some((cut, _)) = line.char_indices().nth(LINE) {
        line.truncate(cut);
        line.truncate(line.trim_end().len());
        line.push_str("...");
    }
    line
}

#[cfg(test)]
mod tests {
    use super::super::adapter::Activity;
    use super::super::run::Run;
    use super::*;

    fn view(prompt: &str, state: State) -> RunView {
        let mut run = Run::new("1".into(), "/p".into(), prompt.into(), 0);
        run.sent_prompt();
        run.done("Added a\nlamp.".into(), Vec::new());
        match state {
            State::Done => {
                run.fold(Activity::TurnEnded { error: None });
                run.checked(Ok(()));
            }
            State::Stopped => run.stopped(),
            _ => run.exited("crashed".into()),
        }
        run.view().clone()
    }

    #[test]
    fn a_first_prompt_is_told_the_skill_alone() {
        assert_eq!(system("# Skill\n\n", &[], &[]), "# Skill\n");
    }

    #[test]
    fn the_decisions_and_earlier_requests_follow_the_skill() {
        let recent = [
            view("add a lamp", State::Done),
            view("add a\ndoor", State::Stopped),
            view("add a cat", State::Failed),
        ];
        let text = system("# Skill", &["lights are warm".into()], &recent);
        assert!(text.starts_with("# Skill\n\n## Decisions so far"), "{text}");
        assert!(text.contains("- lights are warm\n"), "{text}");
        assert!(text.contains("- \"add a lamp\": Added a lamp.\n"), "{text}");
        assert!(
            text.contains("- \"add a door\": stopped by the user\n"),
            "{text}"
        );
        assert!(
            text.contains("- \"add a cat\": failed: crashed\n"),
            "{text}"
        );
    }

    #[test]
    fn each_line_is_cut_to_its_cap() {
        let long = "word ".repeat(LINE);
        let mut run = view(&long, State::Failed);
        run.error = Some("e".repeat(LINE * 2));
        let text = system("# Skill", &["\u{e9}".repeat(LINE + 1)], &[run]);
        let lines: Vec<&str> = text.lines().filter(|l| l.starts_with("- ")).collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], format!("- {}...", "\u{e9}".repeat(LINE)));
        // The prompt and the error are each cut, so the line holds both.
        assert_eq!(lines[1].matches("...").count(), 2, "{}", lines[1]);
        assert!(lines[1].chars().count() < 2 * LINE + 40);
    }

    #[test]
    fn only_the_latest_decisions_are_told() {
        let decisions: Vec<String> = (0..DECISIONS + 3).map(|n| format!("d{n}")).collect();
        let text = system("# Skill", &decisions, &[]);
        assert!(!text.contains("- d2\n"));
        assert!(text.contains("- d3\n"));
    }
}
