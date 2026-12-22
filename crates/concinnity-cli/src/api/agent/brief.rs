//! What a prompt's agents are told. The coordinator: the web skill's
//! coordinator part, the decisions noted so far, the latest requests and how
//! they went, and the project's outline. A task's worker: the skill's worker
//! part and the decisions, then a first message with the request, its task,
//! what it holds, what earlier tasks did and the reference pages it needs.

use std::fmt::Write;

use super::area::{AREAS, id_prefix};
use super::claim::Claim;
use super::plan::Task;
use super::prompt::{Earlier, Failure, Heard, RunView};
use super::run::State;

// How many past requests a new agent is told of.
pub(super) const RECENT: usize = 5;

// How many decisions a new agent is told of, the latest kept.
const DECISIONS: usize = 50;

// How many of the user's answers a coordinator planning again is told of,
// the latest kept.
const ANSWERS: usize = 20;

// How many files one list in a brief names before it counts the rest.
const FILES: usize = 20;

// The most characters of one prompt, summary, error or decision a new agent
// is told, so a long one cannot crowd out the rest.
const LINE: usize = 300;

// The most characters of reference pages a worker is given in its first
// message; it reads the rest with `docs`.
const PAGES: usize = 60_000;

/// What a request is about.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct About<'a> {
    /// The file of the application it is about, when it names one.
    pub(super) app: Option<&'a str>,
    /// Whether that application was started for it, as it asks for a new one.
    pub(super) fresh: bool,
    /// What the user picked to start a new one from, if anything.
    pub(super) starter: Option<&'a str>,
}

/// The coordinator's instructions, for a project with `decisions` noted,
/// `recent` requests before this one, and `outline`, and a request `about`
/// an application when it names one.
pub(super) fn coordinator(
    skill: &str,
    decisions: &[String],
    recent: &[RunView],
    about: About<'_>,
    outline: &str,
) -> String {
    let mut text = system(skill, decisions, recent, about);
    text.push('\n');
    text.push_str(outline.trim_end());
    text.push('\n');
    text
}

/// A worker's first message: the user's `request`, its `task`, what it
/// holds, what `earlier` tasks did, and `pages`, the reference pages it needs.
pub(super) fn task(
    request: &str,
    task: &Task,
    claim: &Claim,
    earlier: &[Earlier],
    pages: &str,
) -> String {
    let mut text = String::from(
        "The user's request, for context only. Do only your task below; other tasks do \
         the rest.\n\n",
    );
    for line in request.trim().lines() {
        let _infallible = writeln!(text, "> {line}");
    }
    let _infallible = write!(
        text,
        "\n## Your task: {}\n\n{}\n",
        task.title.trim(),
        task.brief.trim()
    );
    text.push_str("\n## What you hold\n\n");
    for area in &claim.areas {
        let made = if task.new_areas.contains(area) {
            ", made for you: its index file is empty and included from the application"
        } else {
            ""
        };
        let _infallible = writeln!(
            text,
            "- `{AREAS}/{area}/`: every `$id` in it starts with `{}`{made}",
            id_prefix(area)
        );
    }
    for file in &claim.files {
        let _infallible = writeln!(text, "- `{file}`");
    }
    if !earlier.is_empty() {
        text.push_str("\n## Done before you\n\n");
        for done in earlier {
            let _infallible = write!(text, "- {}: {}", done.title, line(&done.summary));
            if !done.files.is_empty() {
                let _infallible = write!(text, " Files: {}.", files(&done.files));
            }
            text.push('\n');
        }
    }
    let pages = pages.trim();
    if !pages.is_empty() {
        text.push_str("\n## Reference pages\n\n");
        if let Some((cut, _)) = pages.char_indices().nth(PAGES) {
            text.push_str(&pages[..cut]);
            text.push_str("\n\n(cut here; read the rest with `docs`)\n");
        } else {
            text.push_str(pages);
            text.push('\n');
        }
    }
    text
}

/// What a coordinator started to plan again after a task failed is told.
pub(super) struct Replan<'a> {
    /// The user's request.
    pub(super) request: &'a str,
    /// The questions asked so far and the user's answers.
    pub(super) heard: &'a [Heard],
    /// What the tasks that finished did.
    pub(super) earlier: &'a [Earlier],
    /// Every task that failed, the latest last.
    pub(super) failures: &'a [Failure],
    /// The tasks of the plan so far not run yet.
    pub(super) pending: &'a [Task],
}

/// The message for a coordinator started after a task failed: the request,
/// the answers given, what is done, what failed and what was still to run.
pub(super) fn failed(replan: &Replan<'_>) -> String {
    let mut text = format!("The user's request:\n\n{}\n", replan.request.trim());
    if !replan.heard.is_empty() {
        text.push_str("\nThe user's answers so far, the latest last:\n\n");
        let skip = replan.heard.len().saturating_sub(ANSWERS);
        for heard in &replan.heard[skip..] {
            let _infallible = writeln!(text, "- {} {}", line(&heard.question), line(&heard.answer));
        }
    }
    if replan.earlier.is_empty() {
        text.push_str("\nNo task has finished yet.\n");
    } else {
        text.push_str("\nDone, and kept:\n\n");
        for done in replan.earlier {
            let _infallible = writeln!(text, "- {}: {}", done.title, line(&done.summary));
            if !done.files.is_empty() {
                let _infallible = writeln!(text, "  Changed: {}.", files(&done.files));
            }
        }
    }
    text.push_str("\nFailed, the latest last; their changes were put back unless named:\n\n");
    for failure in replan.failures {
        let _infallible = writeln!(text, "- {}: {}", failure.title, line(&failure.why));
        if !failure.stayed.is_empty() {
            let _infallible = writeln!(
                text,
                "  Its changes stay, as they could not be put back: {}.",
                files(&failure.stayed)
            );
        }
    }
    if !replan.pending.is_empty() {
        text.push_str("\nNot run yet:\n\n");
        for task in replan.pending {
            // A brief is the worker's whole task, so it is never cut.
            let brief = task.brief.split_whitespace().collect::<Vec<_>>().join(" ");
            let _infallible = writeln!(text, "- {}: {brief}", task.title);
            let parts: Vec<String> = task
                .new_areas
                .iter()
                .map(|area| format!("{AREAS}/{area} (new)"))
                .chain(task.areas.iter().map(|area| format!("{AREAS}/{area}")))
                .chain(task.files.iter().cloned())
                .collect();
            if !parts.is_empty() {
                let _infallible = writeln!(text, "  Writes: {}.", files(&parts));
            }
        }
    }
    text.push_str(
        "\nCall `plan` with the tasks that remain, which replace those not run yet, or \
         with no tasks and an `answer` that says why the request ends. Then end your turn.\n",
    );
    text
}

/// The instructions for an agent working on a project with `decisions` noted
/// and `recent` requests before this one, on a request `about` an application
/// when it names one.
pub(super) fn system(
    skill: &str,
    decisions: &[String],
    recent: &[RunView],
    about: About<'_>,
) -> String {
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
    if let Some(app) = about.app {
        text.truncate(text.trim_end().len());
        text.push_str("\n\n## The application\n\n");
        if about.fresh {
            let _infallible = writeln!(
                text,
                "The request is for a new application, which was started for it in `{app}` and \
                 holds nothing yet. New areas join it. Have a task give its `AppConfig` a name \
                 that fits the request, which none of the project's other applications has. \
                 Leave those as they are unless the request names them."
            );
            if let Some(starter) = about.starter {
                let _infallible = writeln!(
                    text,
                    "\nThe user picked \"{}\" to start from: take it as the kind of application \
                     asked for, wherever the request's own words do not say otherwise.",
                    line(starter)
                );
            }
        } else {
            let _infallible = writeln!(
                text,
                "The request is about the application in `{app}`. New areas join it. Leave the \
                 project's other applications as they are unless the request names them."
            );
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
        State::Starting
        | State::Pending
        | State::Planning
        | State::Working
        | State::Asking
        | State::Checking
        | State::Skipped => "unfinished".to_string(),
    }
}

// `paths`, joined, the first few and then how many more.
fn files(paths: &[String]) -> String {
    let mut text = paths[..paths.len().min(FILES)].join(", ");
    if paths.len() > FILES {
        let _infallible = write!(text, " and {} more", paths.len() - FILES);
    }
    text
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
    use super::super::prompt::Prompt;
    use super::*;

    fn view(prompt: &str, state: State) -> RunView {
        let mut run = Prompt::new("1".into(), "/p".into(), prompt.into(), 0);
        run.coordinator.sent();
        match state {
            State::Done => run.answered("Added a\nlamp.".into()),
            State::Stopped => run.stop(),
            _ => run.fail("crashed".into()),
        }
        run.view()
    }

    #[test]
    fn a_first_prompt_is_told_the_skill_alone() {
        assert_eq!(
            system("# Skill\n\n", &[], &[], About::default()),
            "# Skill\n"
        );
    }

    #[test]
    fn a_prompt_about_an_application_names_its_file_last() {
        let text = system(
            "# Skill",
            &["lights are warm".into()],
            &[],
            About {
                app: Some("bench.jsonl"),
                ..About::default()
            },
        );
        let (before, after) = text.split_once("\n\n## The application\n\n").unwrap();
        assert!(before.ends_with("- lights are warm"), "{before}");
        assert!(
            after.starts_with("The request is about the application in `bench.jsonl`."),
            "{after}"
        );
    }

    #[test]
    fn a_prompt_for_a_new_application_names_its_file_and_what_was_picked() {
        let about = About {
            app: Some("app-2.jsonl"),
            fresh: true,
            starter: Some("Racing"),
        };
        let text = system("# Skill", &[], &[], about);
        let (_, told) = text.split_once("\n\n## The application\n\n").unwrap();
        assert!(
            told.starts_with(
                "The request is for a new application, which was started for it in `app-2.jsonl`"
            ),
            "{told}"
        );
        assert!(told.contains("give its `AppConfig` a name"), "{told}");
        assert!(
            told.ends_with("say otherwise.\n") && told.contains("picked \"Racing\""),
            "{told}"
        );
        let plain = system(
            "# Skill",
            &[],
            &[],
            About {
                starter: None,
                ..about
            },
        );
        assert!(!plain.contains("picked"), "{plain}");
    }

    #[test]
    fn the_decisions_and_earlier_requests_follow_the_skill() {
        let recent = [
            view("add a lamp", State::Done),
            view("add a\ndoor", State::Stopped),
            view("add a cat", State::Failed),
        ];
        let text = system(
            "# Skill",
            &["lights are warm".into()],
            &recent,
            About::default(),
        );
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
        let text = system(
            "# Skill",
            &["\u{e9}".repeat(LINE + 1)],
            &[run],
            About::default(),
        );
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
        let text = system("# Skill", &decisions, &[], About::default());
        assert!(!text.contains("- d2\n"));
        assert!(text.contains("- d3\n"));
    }

    #[test]
    fn a_worker_is_told_its_task_its_claim_and_what_ran_before() {
        let task = Task {
            title: "Lamps".into(),
            brief: "Line the road with lamps.".into(),
            new_areas: vec!["lamps".into()],
            ..Task::default()
        };
        let claim = Claim {
            areas: ["lamps".to_string()].into(),
            files: ["app.jsonl".to_string()].into(),
        };
        let earlier = [Earlier {
            title: "Road".into(),
            summary: "Laid a road.".into(),
            files: vec!["areas/road/road.jsonl".into()],
        }];
        let text = super::task(
            "a road\nwith lamps",
            &task,
            &claim,
            &earlier,
            "# PointLight",
        );
        assert!(text.contains("> a road\n> with lamps\n"), "{text}");
        assert!(
            text.contains("## Your task: Lamps\n\nLine the road with lamps.\n"),
            "{text}"
        );
        assert!(
            text.contains("- `areas/lamps/`: every `$id` in it starts with `lamps.`, made for you"),
            "{text}"
        );
        assert!(text.contains("- `app.jsonl`\n"), "{text}");
        assert!(
            text.contains("- Road: Laid a road. Files: areas/road/road.jsonl.\n"),
            "{text}"
        );
        assert!(
            text.ends_with("## Reference pages\n\n# PointLight\n"),
            "{text}"
        );
        let long = "x".repeat(PAGES + 10);
        let cut = super::task("r", &task, &claim, &[], &long);
        assert!(cut.ends_with("(cut here; read the rest with `docs`)\n"));
    }

    #[test]
    fn a_coordinator_planning_again_is_told_the_answers_what_failed_and_what_was_left() {
        let heard = [Heard {
            question: "Which style?".into(),
            answer: "Gothic".into(),
        }];
        let earlier = [Earlier {
            title: "Market".into(),
            summary: "Added stalls.".into(),
            files: vec!["areas/market/market.jsonl".into()],
        }];
        let failures = [
            Failure {
                title: "Lamps".into(),
                why: "the check\nstill fails".into(),
                stayed: Vec::new(),
            },
            Failure {
                title: "Lamps again".into(),
                why: "its agent exited".into(),
                stayed: vec!["app.jsonl".into()],
            },
        ];
        let pending = [Task {
            title: "Road".into(),
            brief: "Pave the road\nto the gate.".into(),
            new_areas: vec!["road".into()],
            files: vec!["app.jsonl".into()],
            ..Task::default()
        }];
        let text = failed(&Replan {
            request: "a plaza\n",
            heard: &heard,
            earlier: &earlier,
            failures: &failures,
            pending: &pending,
        });
        assert_eq!(
            text,
            "The user's request:\n\na plaza\n\
             \nThe user's answers so far, the latest last:\n\n- Which style? Gothic\n\
             \nDone, and kept:\n\n- Market: Added stalls.\n  Changed: areas/market/market.jsonl.\n\
             \nFailed, the latest last; their changes were put back unless named:\n\n\
             - Lamps: the check still fails\n- Lamps again: its agent exited\n\
             \x20 Its changes stay, as they could not be put back: app.jsonl.\n\
             \nNot run yet:\n\n- Road: Pave the road to the gate.\n  Writes: areas/road (new), app.jsonl.\n\
             \nCall `plan` with the tasks that remain, which replace those not run yet, or \
             with no tasks and an `answer` that says why the request ends. Then end your turn.\n"
        );
        let first = failed(&Replan {
            request: "a plaza",
            heard: &[],
            earlier: &[],
            failures: &failures[..1],
            pending: &[],
        });
        assert!(first.contains("No task has finished yet."), "{first}");
        assert!(!first.contains("answers so far"), "{first}");
    }

    #[test]
    fn a_replan_names_the_latest_answers_and_the_first_files_of_a_long_list() {
        let heard: Vec<Heard> = (0..ANSWERS + 5)
            .map(|n| Heard {
                question: format!("Q{n}?"),
                answer: format!("A{n}"),
            })
            .collect();
        let many: Vec<String> = (0..FILES + 5).map(|n| format!("f{n}.jsonl")).collect();
        let earlier = [Earlier {
            title: "Market".into(),
            summary: "Added stalls.".into(),
            files: many.clone(),
        }];
        let failures = [Failure {
            title: "Lamps".into(),
            why: "x".repeat(LINE + 50),
            stayed: many.clone(),
        }];
        let pending = [Task {
            title: "Road".into(),
            brief: "Pave it.".into(),
            files: many,
            ..Task::default()
        }];
        let text = failed(&Replan {
            request: "a plaza",
            heard: &heard,
            earlier: &earlier,
            failures: &failures,
            pending: &pending,
        });
        assert!(!text.contains("- Q4? A4\n"), "{text}");
        assert!(text.contains("- Q5? A5\n"), "{text}");
        assert!(
            text.contains(&format!("- Q{n}? A{n}\n", n = ANSWERS + 4)),
            "{text}"
        );
        assert_eq!(text.matches("f19.jsonl and 5 more.").count(), 3, "{text}");
        assert!(!text.contains("f20.jsonl"), "{text}");
        assert!(
            text.contains(&format!("- Lamps: {}...\n", "x".repeat(LINE))),
            "{text}"
        );
        let outline = coordinator(
            "# Skill",
            &[],
            &[],
            About::default(),
            "## The project now\n",
        );
        assert_eq!(outline, "# Skill\n\n## The project now\n");
    }
}
