//! A prompt's plan: the tasks the planner splits it into, each with the tasks
//! it needs done first, checked whole before any task runs. Tasks with nothing
//! between them run at once. The files a task is expected to change are told to
//! the others and reserved for no one.

use serde::Deserialize;

use super::scope::Scope;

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
    /// The files or folders it is expected to make or change, which the workers
    /// of the others are told.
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

/// Check `plan` whole; `topic` says whether a reference page is there.
///
/// # Errors
///
/// What is wrong with it, naming the task.
pub(super) fn check(plan: &Plan, topic: impl Fn(&str) -> bool) -> Result<(), String> {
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
    for (n, task) in plan.tasks.iter().enumerate() {
        let named = || format!("task {} ('{}')", n + 1, task.title.trim());
        check_task(task, &topic).map_err(|e| format!("{}: {e}", named()))?;
        if let Some(other) = task.after.iter().find(|other| **other == 0 || **other > n) {
            return Err(format!(
                "{}: `after` names task {other}; a task waits only for tasks before it, \
                 numbered from 1",
                named()
            ));
        }
    }
    Ok(())
}

// What any task needs, planned or a small fix.
fn check_task(task: &Task, topic: impl Fn(&str) -> bool) -> Result<(), String> {
    let title = task.title.trim();
    if title.is_empty() || title.chars().count() > TITLE_CHARS {
        return Err(format!(
            "a title is a few words, at most {TITLE_CHARS} characters"
        ));
    }
    if task.brief.trim().is_empty() {
        return Err("the brief is empty".to_string());
    }
    if let Some(page) = task.docs.iter().find(|page| !topic(page)) {
        return Err(format!("there is no reference page {page}"));
    }
    Ok(())
}

/// Check the small fix `task` for the project of `scope`: it changes only what is
/// there already.
///
/// # Errors
///
/// What is wrong with it.
pub(super) fn check_fix(
    task: &Task,
    scope: &Scope,
    topic: impl Fn(&str) -> bool,
) -> Result<(), String> {
    if task.files.is_empty() {
        return Err("a fix names the files or folders it changes".to_string());
    }
    let root = scope.layout().root();
    for file in &task.files {
        if !scope
            .find(file)
            .is_ok_and(|named| root.join(named).exists())
        {
            return Err(format!(
                "{file} is not there; a fix changes only what is there, so call `to_planner`"
            ));
        }
    }
    check_task(task, topic)
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::agent::scope::tests::scope;

    fn task(title: &str) -> Task {
        Task {
            title: title.into(),
            brief: "build it".into(),
            ..Task::default()
        }
    }

    fn plan(tasks: Vec<Task>) -> Plan {
        Plan {
            tasks,
            ..Plan::default()
        }
    }

    fn checked(plan: &Plan) -> Result<(), String> {
        check(plan, |page| page == "Prop")
    }

    #[test]
    fn two_tasks_may_expect_to_change_the_same_file() {
        let shares = |title: &str| Task {
            files: vec!["app.jsonl".into()],
            docs: vec!["Prop".into()],
            ..task(title)
        };
        let plan = plan(vec![shares("Market"), shares("Lamps")]);
        assert_eq!(checked(&plan), Ok(()));
    }

    #[test]
    fn a_task_waits_only_for_tasks_before_it() {
        let after = |n| Task {
            after: vec![n],
            ..task("Lamps")
        };
        assert_eq!(checked(&plan(vec![task("Market"), after(1)])), Ok(()));
        for wrong in [0, 2, 3] {
            let refused = checked(&plan(vec![task("Market"), after(wrong)])).unwrap_err();
            assert!(refused.starts_with("task 2 ('Lamps')"), "{refused}");
            assert!(
                refused.contains(&format!("names task {wrong}")),
                "{refused}"
            );
        }
    }

    #[test]
    fn a_plan_is_refused_whole_naming_the_task_at_fault() {
        let empty = Task {
            brief: " ".into(),
            ..task("Lamps")
        };
        let lost = Task {
            docs: vec!["Lampp".into()],
            ..task("Lamps")
        };
        let many = (0..=TASKS).map(|n| task(&format!("T{n}"))).collect();
        for (tasks, why) in [
            (vec![task("")], "a title"),
            (vec![task("Market"), empty], "task 2 ('Lamps'): the brief"),
            (vec![lost], "no reference page Lampp"),
            (many, &format!("at most {TASKS}")),
        ] {
            let refused = checked(&plan(tasks)).unwrap_err();
            assert!(refused.contains(why), "{refused}");
        }
        let wordy = Plan {
            direction: Some("warm ".repeat(DIRECTION_CHARS / 5 + 1)),
            ..plan(vec![task("Lamps")])
        };
        assert!(checked(&wordy).unwrap_err().contains("direction"));
    }

    #[test]
    fn no_tasks_needs_an_answer() {
        assert!(checked(&Plan::default()).is_err());
        let answered = Plan {
            answer: Some("There are two lamps.".into()),
            ..Plan::default()
        };
        assert_eq!(checked(&answered), Ok(()));
    }

    #[test]
    fn a_fix_names_files_that_are_there() {
        let tree = TempTree::new();
        tree.write("app.jsonl", "[\"AppConfig\",{\"name\":\"arena\"}]\n");
        tree.write("assets/areas/hall/hall.jsonl", "");
        tree.write("src/main.rs", "");
        let fix = |files: &[&str]| {
            let files = files.iter().map(|file| (*file).to_string()).collect();
            let task = Task {
                files,
                ..task("Brighter lamp")
            };
            check_fix(&task, &scope(tree.path()), |_| true)
        };
        assert_eq!(fix(&["app.jsonl", "assets/areas/hall"]), Ok(()));
        assert!(fix(&[]).unwrap_err().contains("names the files"));
        for missing in ["assets/areas/market", "src/main.rs"] {
            let refused = fix(&["app.jsonl", missing]).unwrap_err();
            assert!(refused.contains("`to_planner`"), "{refused}");
        }
    }
}
