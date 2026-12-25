//! What an application's earlier requests tell a new prompt's agents. The
//! coordinator is told each request, how it went, what its tasks did and the
//! user's answers; a worker, which only builds its own task, what the user
//! asked for and answered. What does not fit is left out or shortened, and
//! the text says so.

use std::fmt::Write;
use std::path::Path;

use super::brief::{LINE, TEXT, UNSOLVED, line};
use super::prompt::{Heard, RunView};
use super::run::{State, TaskView};

// The most characters of an application's earlier requests a coordinator is
// told, and a worker, of which a prompt starts many.
const PLANNER: usize = 24_000;
const WORKER: usize = 8_000;

// The most characters of one earlier request a worker is told.
const ASKED: usize = 1500;

// The most characters of one answer to an earlier request's questions, and of
// all of one request's, the latest kept.
const ANSWER: usize = 600;
const ANSWERS: usize = 1800;

// How many of the latest requests a coordinator is told the problems of.
const LATEST: usize = 3;

// The characters the summaries of one request's tasks share, and share once
// not all requests fit, and the most and fewest one summary gets.
const SUMMARIES: usize = 8000;
const SHORT_SUMMARIES: usize = 2000;
const SUMMARY: usize = 1000;
const LEAST: usize = 100;

// How many requests about other applications a coordinator is told of.
const OTHERS: usize = 3;

const SHORTENED: &str = "Where `[...]` or `...` stands, text was left out.";

/// The requests before a new one, oldest first.
#[derive(Debug, Default)]
pub(super) struct Past {
    /// Those about its application.
    pub(super) own: Vec<RunView>,
    /// Those about the project's other applications.
    pub(super) others: Vec<RunView>,
}

/// What a coordinator is told of `past`, for a request about the application
/// in the file `app`, when it names one.
pub(super) fn coordinator(past: &Past, app: Option<&str>) -> String {
    let mut text = String::new();
    if !past.own.is_empty() {
        let _infallible = write!(
            text,
            "## Earlier requests\n\nWhat the user asked for before, oldest first, and what came of \
             it as reported then: a later task or request may have changed it since. Where two disagree, \
             the later one holds, and the new request wins over them all. One the user undid is taken \
             back: follow nothing it asked. A task's worker is told \
             the requests and the answers, not the reports, so put what it needs of those in its \
             brief. {SHORTENED}\n\n"
        );
        let latest = past.own.len().saturating_sub(LATEST);
        let entries = past
            .own
            .iter()
            .enumerate()
            .map(|(n, run)| told(run, n >= latest));
        push_fitting(&mut text, &entries.collect::<Vec<_>>(), PLANNER);
    }
    if !past.others.is_empty() {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str("## Requests about other applications\n\nThe latest, oldest first.\n\n");
        for run in &past.others[past.others.len().saturating_sub(OTHERS)..] {
            let _infallible = write!(text, "- \"{}\"", ends(&run.prompt, LINE));
            if let Some(file) = file_of(run).filter(|file| app != Some(*file)) {
                let _infallible = write!(text, " (`{file}`)");
            }
            let _infallible = writeln!(
                text,
                ": {}",
                match (run.state, &run.summary) {
                    (State::Done, Some(summary)) => ends(summary, LINE),
                    _ => outcome(run, LINE),
                }
            );
        }
    }
    text
}

/// What a worker is told of `past`.
pub(super) fn worker(past: &Past) -> String {
    // What one the user undid asked for is taken back.
    let kept = || past.own.iter().filter(|run| run.state != State::Undone);
    if kept().next().is_none() {
        return String::new();
    }
    let mut text = format!(
        "## Earlier requests\n\nWhat the user asked for before, oldest first, for background: it \
         says what they want of the application. Those requests are over, so do not carry them \
         out again, finish them or undo what they made. Keep your own work in line with them. \
         Where two disagree, the later one holds, and the new request and your task win over them \
         all. {SHORTENED}\n\n"
    );
    let entries = kept().map(|run| {
        let ended = match run.state {
            State::Done => "",
            State::Stopped => " (stopped by the user)",
            _ => " (failed)",
        };
        let mut entry = format!("- \"{}\"{ended}\n", ends(&run.prompt, ASKED));
        push_answers(&mut entry, &run.answers);
        vec![entry]
    });
    push_fitting(&mut text, &entries.collect::<Vec<_>>(), WORKER);
    text
}

// What a coordinator is told of `run`, whole and then ever shorter, with the
// problems its tasks left when it is one of the `latest`.
fn told(run: &RunView, latest: bool) -> Vec<String> {
    let mut asked = format!(
        "- \"{}\": {}\n",
        ends(&run.prompt, TEXT),
        outcome(run, TEXT)
    );
    if run.state == State::Undone {
        return vec![asked];
    }
    push_answers(&mut asked, &run.answers);
    if run.tasks.is_empty() {
        return vec![asked];
    }
    let mut whole = asked.clone();
    push_tasks(&mut whole, run, SUMMARIES);
    if latest {
        push_unsolved(&mut whole, run);
    }
    let mut short = asked.clone();
    push_tasks(&mut short, run, SHORT_SUMMARIES);
    asked.push_str("  - (what its tasks did is left out here)\n");
    vec![whole, short, asked]
}

// The name of the file of the application `run` was about.
fn file_of(run: &RunView) -> Option<&str> {
    Path::new(run.app.as_deref()?).file_name()?.to_str()
}

// Add `entries`, one for each request, oldest first and each whole and then
// ever shorter, so that `text` stays within `most` characters. The older ones
// are shortened first, then the latest, then those between the first, which
// says what the application is, and the latest are left out.
fn push_fitting(text: &mut String, entries: &[Vec<String>], most: usize) {
    let Some(last) = entries.len().checked_sub(1) else {
        return;
    };
    let sizes: Vec<Vec<usize>> = entries
        .iter()
        .map(|entry| entry.iter().map(|text| text.chars().count()).collect())
        .collect();
    // Room for the line that says how many are left out.
    let most = most.saturating_sub(text.chars().count() + 40);
    let mut total: usize = sizes.iter().map(|sizes| sizes[0]).sum();
    let mut level = vec![0; entries.len()];
    let shorten = |n: usize, level: &mut [usize], total: &mut usize| {
        if *total > most && level[n] + 1 < sizes[n].len() {
            *total -= sizes[n][level[n]];
            level[n] += 1;
            *total += sizes[n][level[n]];
        }
    };
    for _ in 0..2 {
        for n in 0..last {
            shorten(n, &mut level, &mut total);
        }
    }
    shorten(last, &mut level, &mut total);
    let mut skipped = 0;
    while total > most && skipped + 1 < last {
        skipped += 1;
        total -= sizes[skipped][level[skipped]];
    }
    shorten(last, &mut level, &mut total);
    for (n, entry) in entries.iter().enumerate() {
        if n == 1 && skipped > 0 {
            let _infallible = writeln!(text, "- ({skipped} more, left out here)");
        }
        if n == 0 || n > skipped {
            text.push_str(&entry[level[n]]);
        }
    }
}

// How `run` went, in a line of about `most` characters: its answer when it had no tasks, whose own
// summaries say what they did.
fn outcome(run: &RunView, most: usize) -> String {
    match run.state {
        State::Done => match &run.summary {
            Some(answer) if run.tasks.is_empty() => ends(answer, most),
            _ => "done".to_string(),
        },
        State::Undone => {
            "undone by the user, so taken back and nothing it made is there".to_string()
        }
        State::Stopped => "stopped by the user".to_string(),
        State::Failed => format!("failed: {}", ends(run.error.as_deref().unwrap_or(""), most)),
        _ => "unfinished".to_string(),
    }
}

fn push_answers(text: &mut String, answers: &[Heard]) {
    let mut left = ANSWERS;
    let mut told = Vec::new();
    for heard in answers.iter().rev() {
        let by = heard.task.as_ref().map_or_else(String::new, |task| {
            format!(" by the task \"{}\"", line(task))
        });
        let entry = format!(
            "  - Asked{by} \"{}\", the user answered \"{}\"\n",
            line(&heard.question),
            ends(&heard.answer, ANSWER)
        );
        let size = entry.chars().count();
        if size > left {
            break;
        }
        left -= size;
        told.push(entry);
    }
    let skipped = answers.len() - told.len();
    if skipped > 0 {
        let _infallible = writeln!(text, "  - ({skipped} older answers, left out here)");
    }
    text.extend(told.into_iter().rev());
}

fn done(run: &RunView) -> impl Iterator<Item = &TaskView> {
    run.tasks.iter().filter(|task| task.state == State::Done)
}

// What the finished tasks of `run` did, their summaries sharing `share`
// characters. One that did not end as planned also says which tasks were not
// finished: those of its last plan, which took the place of what an earlier
// one had left.
fn push_tasks(text: &mut String, run: &RunView, share: usize) {
    let most = (share / done(run).count().max(1)).clamp(LEAST, SUMMARY);
    for task in done(run) {
        let summary = ends(task.summary.as_deref().unwrap_or("done"), most);
        let _infallible = writeln!(text, "  - Finished: {}: {summary}", task.title);
    }
    if run.state == State::Done {
        return;
    }
    let plan = run.tasks.iter().map(|task| task.plan).max();
    let left = |task: &&TaskView| task.state != State::Done && Some(task.plan) == plan;
    for task in run.tasks.iter().filter(left) {
        let _infallible = writeln!(text, "  - Not finished: {}", task.title);
    }
}

// The problems the tasks of `run` left, the latest kept, as a later task may
// have solved what an earlier one left.
fn push_unsolved(text: &mut String, run: &RunView) {
    let unsolved: Vec<&String> = done(run).flat_map(|task| &task.unsolved).collect();
    let skip = unsolved.len().saturating_sub(UNSOLVED);
    if skip > 0 {
        let _infallible = writeln!(text, "  - ({skip} older problems, left out here)");
    }
    for problem in &unsolved[skip..] {
        let _infallible = writeln!(text, "  - Left unsolved: {}", line(problem));
    }
}

// `text` on one line. One longer than `most` characters keeps its start and
// its end, where a report says what it did and what it warns of.
fn ends(text: &str, most: usize) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let count = line.chars().count();
    if count <= most {
        return line;
    }
    let tail = most / 3;
    let head: String = line.chars().take(most - tail).collect();
    let tail: String = line.chars().skip(count - tail).collect();
    format!("{} [...] {}", head.trim_end(), tail.trim_start())
}

#[cfg(test)]
mod tests {
    use super::super::plan::Task;
    use super::super::prompt::{Prompt, Who};
    use super::super::provider::Activity;
    use super::super::run::Report;
    use super::*;

    // A request with a finished task for each of `done` and one still to run
    // for each of `left`, ended as `state`.
    fn ran(prompt: &str, done: &[&str], left: &[&str], state: State) -> RunView {
        let mut run = Prompt::new("1".into(), "/p".into(), prompt.into(), 0);
        let tasks = done.iter().chain(left).map(|title| Task {
            title: (*title).into(),
            ..Task::default()
        });
        run.take_tasks(tasks.collect());
        for title in done {
            let (id, _) = run.next_task(|_| true).unwrap();
            let task = run.worker(&id).unwrap();
            task.sent();
            task.done(Report {
                summary: format!("Built the {title}."),
                decisions: Vec::new(),
                unsolved: vec![format!("the {title} is dim")],
            });
            task.fold(Activity::TurnEnded { error: None });
            task.checked(Ok(()));
            run.task_over(&id, Vec::new());
        }
        run.heard(
            &Who::Coordinator,
            "Which keys?".into(),
            "keyboard only".into(),
        );
        match state {
            State::Stopped => run.stop(),
            State::Failed => run.fail("crashed".into()),
            _ => run.finished(),
        }
        run.view()
    }

    fn own(own: Vec<RunView>) -> Past {
        Past {
            own,
            others: Vec::new(),
        }
    }

    #[test]
    fn a_coordinator_is_told_what_each_request_did_and_what_was_answered() {
        let past = own(vec![
            ran("a plaza", &["Road", "Lamps"], &[], State::Done),
            ran("a market", &["Stalls"], &["Awnings"], State::Stopped),
            ran("a gate", &["Gate"], &[], State::Done).undone(),
        ]);
        let text = coordinator(&past, None);
        assert!(
            text.ends_with(
                "- \"a plaza\": done\n\
                 \x20 - Asked \"Which keys?\", the user answered \"keyboard only\"\n\
                 \x20 - Finished: Road: Built the Road.\n\
                 \x20 - Finished: Lamps: Built the Lamps.\n\
                 \x20 - Left unsolved: the Road is dim\n\
                 \x20 - Left unsolved: the Lamps is dim\n\
                 - \"a market\": stopped by the user\n\
                 \x20 - Asked \"Which keys?\", the user answered \"keyboard only\"\n\
                 \x20 - Finished: Stalls: Built the Stalls.\n\
                 \x20 - Not finished: Awnings\n\
                 \x20 - Left unsolved: the Stalls is dim\n\
                 - \"a gate\": undone by the user, so taken back and nothing it made is there\n"
            ),
            "{text}"
        );
    }

    #[test]
    fn a_worker_is_told_the_requests_and_answers_and_no_reports() {
        let past = own(vec![
            ran("a plaza", &["Road"], &[], State::Done),
            ran("a market", &[], &["Stalls"], State::Failed),
            ran("make it night", &["Night"], &[], State::Done).undone(),
        ]);
        let text = worker(&past);
        assert!(
            text.ends_with(
                "- \"a plaza\"\n\
                 \x20 - Asked \"Which keys?\", the user answered \"keyboard only\"\n\
                 - \"a market\" (failed)\n\
                 \x20 - Asked \"Which keys?\", the user answered \"keyboard only\"\n"
            ),
            "{text}"
        );
        assert!(text.contains("the later one holds"), "{text}");
        assert_eq!(worker(&Past::default()), "");
        let undone = own(vec![ran("a plaza", &["Road"], &[], State::Done).undone()]);
        assert_eq!(worker(&undone), "");
    }

    #[test]
    fn the_first_and_the_latest_requests_are_kept_when_not_all_fit() {
        let runs = (0..60)
            .map(|n| {
                ran(
                    &format!("ask {n}. {}", "x ".repeat(200)),
                    &[],
                    &[],
                    State::Done,
                )
            })
            .collect();
        let past = own(runs);
        let text = worker(&past);
        assert!(
            text.contains("- \"ask 0. ") && text.contains("- \"ask 59. "),
            "{text}"
        );
        assert!(!text.contains("- \"ask 1. "), "{text}");
        let told = text.matches("- \"ask ").count();
        assert!(
            text.contains(&format!("- ({} more, left out here)\n", 60 - told)),
            "{text}"
        );
        assert!(text.chars().count() <= WORKER, "{}", text.len());
    }

    #[test]
    fn many_long_summaries_share_what_there_is_and_keep_their_ends() {
        let titles: Vec<String> = (0..20).map(|n| format!("T{n}")).collect();
        let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
        let mut run = ran("a city", &titles, &[], State::Done);
        for task in &mut run.tasks {
            task.summary = Some(format!("Began. {}Not seen running.", "word ".repeat(400)));
        }
        let text = coordinator(&own(vec![run]), None);
        assert_eq!(text.matches(": Began. ").count(), 20, "{text}");
        assert_eq!(text.matches("Not seen running.\n").count(), 20, "{text}");
        assert!(
            text.contains("- (10 older problems, left out here)\n"),
            "{text}"
        );
        assert!(text.chars().count() < SUMMARIES + 3000, "{}", text.len());
    }

    #[test]
    fn requests_about_other_applications_are_told_apart_in_a_line() {
        let about = |app: &str| RunView {
            app: Some(app.into()),
            ..ran("a race", &["Track"], &[], State::Done)
        };
        let past = Past {
            own: Vec::new(),
            others: vec![about("assets/app.jsonl"), about("assets/app-2.jsonl")],
        };
        // The second was in the file the new application has now.
        let text = coordinator(&past, Some("app-2.jsonl"));
        assert!(
            text.starts_with("## Requests about other applications\n")
                && text.ends_with(
                    "- \"a race\" (`app.jsonl`): Built the Track.\n- \"a race\": Built the Track.\n"
                ),
            "{text}"
        );
        assert_eq!(worker(&past), "");
    }

    #[test]
    fn a_request_planned_again_names_only_what_its_last_plan_left() {
        let mut run = ran(
            "a city",
            &["Alpha", "Beta again"],
            &["Delta"],
            State::Stopped,
        );
        for task in &mut run.tasks {
            task.plan = 2;
        }
        let failed = |title: &str, state: State| TaskView {
            title: title.into(),
            plan: 1,
            state,
            ..run.tasks[2].clone()
        };
        let first = [
            failed("Beta", State::Failed),
            failed("Gamma", State::Skipped),
        ];
        run.tasks.extend(first);
        let text = coordinator(&own(vec![run]), None);
        assert_eq!(text.matches("Not finished").count(), 1, "{text}");
        assert!(text.contains("  - Not finished: Delta\n"), "{text}");
    }

    #[test]
    fn an_older_request_is_shortened_only_once_not_all_fit() {
        let long = |n: usize| {
            let mut run = ran(&format!("ask {n}"), &["A", "B", "C", "D"], &[], State::Done);
            for task in &mut run.tasks {
                task.summary = Some(format!("{}{n}.", "word ".repeat(180)));
            }
            run
        };
        let text = coordinator(&own((0..5).map(long).collect()), None);
        assert!(!text.contains(" [...] "), "{text}");
        let text = coordinator(&own((0..10).map(long).collect()), None);
        assert!(text.contains(" [...] "), "{text}");
        let (_, latest) = text.split_once("- \"ask 9\"").unwrap();
        assert!(!latest.contains("[...]"), "{latest}");
        assert!(
            text.contains("- \"ask 0\"") && text.contains("- \"ask 1\""),
            "{text}"
        );
        assert!(text.chars().count() <= PLANNER, "{}", text.len());
    }

    #[test]
    fn a_failed_request_tells_the_end_of_its_reason() {
        let mut run = ran("a gate", &[], &["Gate"], State::Failed);
        let why = format!("{}Choose stone or wood.", "word ".repeat(100));
        run.error = Some(why.clone());
        let text = coordinator(&own(vec![run.clone()]), None);
        assert!(text.contains(&why), "{text}");
        run.error = Some(format!("{}{why}", "word ".repeat(TEXT)));
        let text = coordinator(&own(vec![run]), None);
        assert!(text.contains("Choose stone or wood.\n"), "{text}");
    }

    #[test]
    fn the_longest_requests_stay_within_the_limits() {
        let title = "T".repeat(60);
        let titles = vec![title.as_str(); 25];
        let long = "word ".repeat(TEXT);
        let mut run = ran(&long, &titles, &titles, State::Failed);
        run.error = Some(long.clone());
        for task in &mut run.tasks {
            task.summary = Some(long.clone());
            task.unsolved = vec![long.clone()];
        }
        run.answers = (0..30)
            .map(|n| Heard {
                task: Some(title.clone()),
                question: long.clone(),
                answer: format!("{long}{n}."),
            })
            .collect();
        for count in [1, 2, 3, 20] {
            let past = own(vec![run.clone(); count]);
            let planner = coordinator(&past, None);
            assert!(
                planner.chars().count() <= PLANNER,
                "{count}: {}",
                planner.len()
            );
            let worker = worker(&past);
            assert!(
                worker.chars().count() <= WORKER,
                "{count}: {}",
                worker.len()
            );
            assert!(worker.contains("word 29.\""), "the latest answer: {worker}");
        }
    }
}
