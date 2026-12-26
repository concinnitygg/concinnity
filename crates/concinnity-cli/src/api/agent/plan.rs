//! A prompt's plan: the tasks the planner splits it into, each with what
//! its worker writes and the tasks it needs done first, checked whole before
//! any task runs. No area or file is given to two tasks of one plan, so tasks
//! never write the same file, and tasks with nothing between them run at once.

use std::collections::BTreeSet;
use std::path::Path;

use serde::Deserialize;

use super::area;
use super::claim::{Ask, wanted};
use super::scope::Scope;
use crate::project::Layout;

/// The most tasks one plan holds.
pub(super) const TASKS: usize = 50;

// The most characters of a task's title.
const TITLE_CHARS: usize = 60;

// The most characters of a plan's direction.
const DIRECTION_CHARS: usize = 2000;

/// What the planner plans, in one call.
#[derive(Clone, Debug, Default, Deserialize)]
pub(in crate::api) struct Plan {
    #[serde(default)]
    pub(super) tasks: Vec<Task>,
    /// What the new application the request asks for is called.
    #[serde(default)]
    pub(super) title: Option<String>,
    /// The look every task keeps to, which each worker is told.
    #[serde(default)]
    pub(super) direction: Option<String>,
    /// Whether a last task looks at the whole application once the others
    /// are done, and improves what it sees.
    #[serde(default)]
    pub(super) polish: bool,
    /// The reply to a request that needs no change, or why the request ends.
    #[serde(default)]
    pub(super) answer: Option<String>,
}

impl Plan {
    /// Its title, when it says something.
    pub(super) fn title(&self) -> Option<&str> {
        self.title
            .as_deref()
            .filter(|title| title.chars().any(char::is_alphanumeric))
    }
}

/// What the coordinator does with a request.
#[derive(Clone, Debug)]
pub(in crate::api) enum Route {
    /// It needs no change: this is the reply.
    Reply(String),
    /// A small fix, which one worker makes.
    Fix(Task),
    /// The planner plans it, told this of it when the coordinator says
    /// something.
    Planner(Option<String>),
}

/// One task of a plan.
#[derive(Clone, Debug, Default, Deserialize)]
pub(in crate::api) struct Task {
    /// What the user sees of it.
    pub(super) title: String,
    /// What its worker is told to build, which the user never sees.
    pub(super) brief: String,
    #[serde(default)]
    pub(super) new_areas: Vec<String>,
    #[serde(default)]
    pub(super) areas: Vec<String>,
    #[serde(default)]
    pub(super) files: Vec<String>,
    /// The reference pages its worker is given.
    #[serde(default)]
    pub(super) docs: Vec<String>,
    /// The numbers of the tasks, counted from 1, that must be done before it
    /// starts, each before it in the plan.
    #[serde(default)]
    pub(super) after: Vec<usize>,
}

impl Task {
    /// What its worker is granted when it starts.
    pub(super) fn ask(&self) -> Ask {
        Ask {
            new_areas: self.new_areas.clone(),
            areas: self.areas.clone(),
            files: self.files.clone(),
        }
    }

    /// What it writes in the project at `at`, as other agents are told of it.
    pub(super) fn writes(&self, at: &Layout) -> Vec<String> {
        let folder = |name: &String| area::folder_of(at, name);
        self.new_areas
            .iter()
            .map(|name| format!("{} (new)", folder(name)))
            .chain(self.areas.iter().map(folder))
            .chain(self.files.iter().cloned())
            .collect()
    }
}

/// Check `plan` for the project of `scope`, which its agents may write within,
/// whole: `app` is the file of the application the prompt is about,
/// if it names one, `new` whether it asks for one that has no file yet, and
/// `topic` says whether a reference page is there.
///
/// # Errors
///
/// What is wrong with it, naming the task.
pub(super) fn check(
    app: Option<&str>,
    new: bool,
    plan: &Plan,
    scope: &Scope,
    topic: impl Fn(&str) -> bool,
) -> Result<(), String> {
    let at = scope.layout();
    let folder = at.root();
    if plan.tasks.is_empty() {
        return if plan.answer.as_deref().is_some_and(|a| !a.trim().is_empty()) {
            Ok(())
        } else {
            Err("a plan with no tasks needs an `answer` for the user".to_string())
        };
    }
    if plan.tasks.len() > TASKS {
        return Err(format!(
            "a plan holds at most {TASKS} tasks; join the smaller ones"
        ));
    }
    if plan
        .direction
        .as_deref()
        .is_some_and(|direction| direction.chars().count() > DIRECTION_CHARS)
    {
        return Err(format!(
            "the direction is a few sentences, at most {DIRECTION_CHARS} characters"
        ));
    }
    let mut taken: BTreeSet<String> = BTreeSet::new();
    for (n, task) in plan.tasks.iter().enumerate() {
        let named = || format!("task {} ('{}')", n + 1, task.title.trim());
        let title = task.title.trim();
        if title.is_empty() || title.chars().count() > TITLE_CHARS {
            return Err(format!(
                "{}: a title is a few words, at most {TITLE_CHARS} characters",
                named()
            ));
        }
        if task.brief.trim().is_empty() {
            return Err(format!("{}: the brief is empty", named()));
        }
        let ask = task.ask();
        // Its file would be a guess at the application's, which is made from
        // the title.
        if new && let Some(file) = ask.files.iter().find(|file| loose(folder, file)) {
            return Err(format!(
                "{}: {file} is not there; the server makes the new application's file from the \
                 plan's `title`, so give the task an area instead",
                named()
            ));
        }
        wanted(&ask, scope).map_err(|e| format!("{}: {e}", named()))?;
        if let Some(part) = ask
            .parts(at)
            .into_iter()
            .find(|part| !taken.insert(part.clone()))
        {
            return Err(format!(
                "{}: {part} is given to an earlier task; no two tasks write the same area or \
                 file, so join them",
                named()
            ));
        }
        if let Some(other) = task.after.iter().find(|other| **other == 0 || **other > n) {
            return Err(format!(
                "{}: `after` names task {other}; a task waits only for tasks before it, \
                 numbered from 1",
                named()
            ));
        }
        if let Some(page) = task.docs.iter().find(|page| !topic(page)) {
            return Err(format!("{}: there is no reference page {page}", named()));
        }
    }
    if !new && plan.tasks.iter().any(|task| !task.new_areas.is_empty()) {
        area::app_of(folder, app)?;
    }
    Ok(())
}

/// Check the small fix `task` for the project of `scope`, as a plan of that
/// one task is checked, and that it changes only parts already there: `app`
/// is the file of the application the prompt is about, if it names one.
///
/// # Errors
///
/// What is wrong with it.
pub(super) fn check_fix(
    app: Option<&str>,
    task: &Task,
    scope: &Scope,
    topic: impl Fn(&str) -> bool,
) -> Result<(), String> {
    if !task.new_areas.is_empty() || !task.after.is_empty() {
        return Err("a fix changes only what is there; call `to_planner` for more".to_string());
    }
    if task.areas.is_empty() && task.files.is_empty() {
        return Err("a fix names the areas or files it changes".to_string());
    }
    let folder = scope.layout().root();
    if let Some(file) = task
        .files
        .iter()
        .find(|file| !folder.join(file.trim_start_matches("./")).is_file())
    {
        return Err(format!(
            "{file} is not there; a fix changes only what is there, so call `to_planner`"
        ));
    }
    let plan = Plan {
        tasks: vec![task.clone()],
        ..Plan::default()
    };
    check(app, false, &plan, scope, topic).map_err(|e| {
        e.strip_prefix(&format!("task 1 ('{}'): ", task.title.trim()))
            .map_or_else(|| e.clone(), str::to_string)
    })
}

// Whether `file` names a `.jsonl` file directly in `folder` that is not there.
fn loose(folder: &Path, file: &str) -> bool {
    let file = Path::new(file.trim_start_matches("./"));
    file.components().count() == 1
        && file.extension().is_some_and(|ext| ext == "jsonl")
        && !folder.join(file).exists()
}

/// The title of the first of `later`, the tasks not run yet, that is given a
/// part of `ask` in the project at `at`.
pub(super) fn owner<'a>(
    later: impl IntoIterator<Item = &'a Task>,
    ask: &Ask,
    at: &Layout,
) -> Option<String> {
    let parts = ask.parts(at);
    later
        .into_iter()
        .find(|task| !task.ask().parts(at).is_disjoint(&parts))
        .map(|task| task.title.clone())
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::agent::scope::tests::{layout, scope};

    const APP: &str = "[\"AppConfig\",{\"name\":\"arena\"}]\n";

    fn task(title: &str, new_areas: &[&str], files: &[&str]) -> Task {
        Task {
            title: title.into(),
            brief: "build it".into(),
            new_areas: new_areas.iter().map(|a| (*a).to_string()).collect(),
            areas: Vec::new(),
            files: files.iter().map(|f| (*f).to_string()).collect(),
            docs: Vec::new(),
            after: Vec::new(),
        }
    }

    fn checked(tree: &TempTree, plan: &Plan) -> Result<(), String> {
        check(None, false, plan, &scope(tree.path()), |page| {
            page == "Prop"
        })
    }

    #[test]
    fn a_plan_of_disjoint_tasks_passes() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        let mut lamps = task("Lamps", &["lamps"], &[]);
        lamps.docs = vec!["Prop".into()];
        let plan = Plan {
            tasks: vec![task("Market", &["market"], &["app.jsonl"]), lamps],
            answer: None,
            ..Plan::default()
        };
        assert_eq!(checked(&tree, &plan), Ok(()));
    }

    // The project has two applications, so a plan about neither is refused
    // unless it makes one of its own, whose file no task may guess at.
    #[test]
    fn a_plan_of_a_new_application_needs_none_there_and_names_no_file_for_it() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write("bench.jsonl", APP);
        let checked = |new, files: &[&str]| {
            let plan = Plan {
                tasks: vec![task("Market", &["market"], files)],
                ..Plan::default()
            };
            check(None, new, &plan, &scope(tree.path()), |_| true)
        };
        assert!(checked(false, &[]).is_err());
        assert_eq!(checked(true, &[]), Ok(()));
        assert_eq!(checked(true, &["bench.jsonl"]), Ok(()));
        for guess in ["pong.jsonl", "./pong.jsonl"] {
            let refused = checked(true, &[guess]).unwrap_err();
            assert!(refused.contains("from the plan's `title`"), "{refused}");
        }
    }

    #[test]
    fn a_task_waits_only_for_tasks_before_it() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        let mut lamps = task("Lamps", &["lamps"], &[]);
        lamps.after = vec![1];
        let plan = |lamps: Task| Plan {
            tasks: vec![task("Market", &["market"], &[]), lamps],
            answer: None,
            ..Plan::default()
        };
        assert_eq!(checked(&tree, &plan(lamps.clone())), Ok(()));
        for wrong in [0, 2, 3] {
            lamps.after = vec![wrong];
            let refused = checked(&tree, &plan(lamps.clone())).unwrap_err();
            assert!(refused.starts_with("task 2 ('Lamps')"), "{refused}");
            assert!(
                refused.contains(&format!("names task {wrong}")),
                "{refused}"
            );
        }
    }

    #[test]
    fn two_tasks_may_not_share_an_area_or_a_file() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write("assets/areas/market/market.jsonl", "");
        let mut stalls = task("Stalls", &[], &[]);
        stalls.areas = vec!["market".into()];
        let plan = Plan {
            tasks: vec![task("Market", &[], &["app.jsonl"]), stalls.clone()],
            answer: None,
            ..Plan::default()
        };
        assert_eq!(checked(&tree, &plan), Ok(()));
        let plan = Plan {
            tasks: vec![stalls.clone(), stalls],
            answer: None,
            ..Plan::default()
        };
        let refused = checked(&tree, &plan).unwrap_err();
        assert!(
            refused.starts_with("task 2 ('Stalls'): assets/areas/market"),
            "{refused}"
        );
        let plan = Plan {
            tasks: vec![
                task("A", &[], &["app.jsonl"]),
                task("B", &[], &["./app.jsonl"]),
            ],
            answer: None,
            ..Plan::default()
        };
        assert!(checked(&tree, &plan).unwrap_err().contains("app.jsonl"));
    }

    #[test]
    fn a_plan_is_refused_whole_naming_the_task_at_fault() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        let refusals = [
            (vec![task("", &["a"], &[])], "a title"),
            (
                vec![task("Lamps", &["Bad Name"], &[])],
                "cannot name an area",
            ),
            (vec![task("Lamps", &[], &[])], "names nothing"),
            (
                vec![task("Lamps", &[], &["notes.txt"])],
                "not a file an agent",
            ),
        ];
        for (tasks, why) in refusals {
            let refused = checked(
                &tree,
                &Plan {
                    tasks,
                    answer: None,
                    ..Plan::default()
                },
            )
            .unwrap_err();
            assert!(refused.contains(why), "{refused}");
        }
        let mut brief = task("Lamps", &["lamps"], &[]);
        brief.brief = " ".into();
        let refused = checked(
            &tree,
            &Plan {
                tasks: vec![brief],
                answer: None,
                ..Plan::default()
            },
        );
        assert!(refused.unwrap_err().contains("brief is empty"));
        let mut docs = task("Lamps", &["lamps"], &[]);
        docs.docs = vec!["Lampp".into()];
        let refused = checked(
            &tree,
            &Plan {
                tasks: vec![docs],
                answer: None,
                ..Plan::default()
            },
        );
        assert!(refused.unwrap_err().contains("no reference page Lampp"));
        let many = (0..=TASKS)
            .map(|n| task(&format!("T{n}"), &[&format!("t{n}")], &[]))
            .collect();
        let refused = checked(
            &tree,
            &Plan {
                tasks: many,
                answer: None,
                ..Plan::default()
            },
        );
        assert!(refused.unwrap_err().contains(&format!("at most {TASKS}")));
        let wordy = Plan {
            tasks: vec![task("Lamps", &["lamps"], &[])],
            direction: Some("warm ".repeat(DIRECTION_CHARS / 5 + 1)),
            ..Plan::default()
        };
        assert!(checked(&tree, &wordy).unwrap_err().contains("direction"));
    }

    #[test]
    fn no_tasks_needs_an_answer() {
        let tree = TempTree::new();
        assert!(checked(&tree, &Plan::default()).is_err());
        let answered = Plan {
            tasks: Vec::new(),
            answer: Some("There are two lamps.".into()),
            ..Plan::default()
        };
        assert_eq!(checked(&tree, &answered), Ok(()));
    }

    #[test]
    fn a_new_area_among_several_applications_needs_the_one_the_prompt_is_about() {
        let tree = TempTree::new();
        let plan = Plan {
            tasks: vec![task("Lamps", &["lamps"], &[])],
            answer: None,
            ..Plan::default()
        };
        assert_eq!(checked(&tree, &plan), Ok(()));
        tree.write("a.jsonl", APP);
        tree.write("b.jsonl", APP);
        let refused = checked(&tree, &plan).unwrap_err();
        assert!(refused.contains("several applications"), "{refused}");
        let about = |app| check(Some(app), false, &plan, &scope(tree.path()), |_| true);
        assert_eq!(about("b.jsonl"), Ok(()));
        assert_eq!(
            about("c.jsonl"),
            Err("no application is in c.jsonl".to_string())
        );
    }

    #[test]
    fn a_part_a_later_task_is_given_names_that_task() {
        let tree = TempTree::new();
        let at = layout(tree.path());
        let later = [
            task("Lamps", &["lamps"], &[]),
            task("Hall", &[], &["hall.jsonl"]),
        ];
        let ask = Ask {
            areas: vec!["lamps".into()],
            ..Ask::default()
        };
        assert_eq!(owner(&later, &ask, &at), Some("Lamps".to_string()));
        let ask = Ask {
            files: vec!["app.jsonl".into()],
            ..Ask::default()
        };
        assert_eq!(owner(&later, &ask, &at), None);
    }
}
