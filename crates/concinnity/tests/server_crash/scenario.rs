//! What a scenario is: the tasks of one prompt and what each one's agent does,
//! the user's edit while it runs, and what must be left once the server that
//! was killed under it has been started again.

use serde_json::{Value, json};

/// Files of the project, by their path in it: each one's text.
pub(crate) type Files = Vec<(String, String)>;

/// One prompt, and the server killed under it.
///
/// The server is killed once every task that ends as `PutBack` or `Stays` has
/// carried out its steps, every one that ends as `Done` is over, and the user's
/// edit, if there is one, is made.
pub(crate) struct Scenario {
    pub(crate) name: &'static str,
    pub(crate) tasks: Vec<Task>,
    pub(crate) edit: Option<Edit>,
    /// The whole project once the next server has recovered it. It must
    /// load.
    pub(crate) recovered: Files,
    pub(crate) undo: Undo,
}

/// One task of the prompt, as the coordinator plans it, and its agent's part.
pub(crate) struct Task {
    pub(crate) title: &'static str,
    /// The areas it makes, the files it writes, and the numbers, from 1, of the
    /// tasks it runs after.
    pub(crate) new_areas: Vec<&'static str>,
    pub(crate) files: Vec<&'static str>,
    pub(crate) after: Vec<u32>,
    pub(crate) steps: Vec<Step>,
    pub(crate) end: End,
}

/// What an agent does next.
pub(crate) enum Step {
    /// Write a file whole, as `Write` asks to.
    Write(String, String),
    /// Write a file with a line more at its end.
    Append(&'static str, String),
    /// Ask to hold more, with the arguments of the `claim` tool.
    Claim(Value),
    /// Wait for something to have happened.
    Await(Event),
}

/// What an agent or the test waits for.
#[derive(Clone, Copy)]
pub(crate) enum Event {
    /// The task's agent was started.
    Began(&'static str),
    /// The task's agent has carried out its steps and now does nothing.
    Holding(&'static str),
    /// The task is done, and the server has kept what it changed.
    Over(&'static str),
    /// The user's edit is made.
    Edited,
}

impl Event {
    /// The name of the file that says it happened.
    pub(crate) fn mark(self) -> String {
        match self {
            Self::Began(task) => format!("{task}.began"),
            Self::Holding(task) => format!("{task}.holding"),
            Self::Over(task) => format!("{task}.over"),
            Self::Edited => "edited".to_string(),
        }
    }
}

/// How a task ends.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum End {
    /// Its agent finishes, before the server is killed.
    Done,
    /// The server is killed under it, and the next one puts it back.
    PutBack,
    /// The server is killed under it, and the next one leaves all of it, saying
    /// why in words that hold these.
    Stays(&'static str),
}

/// A line the user adds to a file while the prompt runs.
pub(crate) struct Edit {
    pub(crate) once: Event,
    pub(crate) file: &'static str,
    pub(crate) line: String,
}

/// What the prompt's Undo does after the recovery.
#[derive(Clone, Copy)]
pub(crate) enum Undo {
    /// Nothing of the prompt is left, so there is nothing to undo.
    Nothing,
    /// The project is as it was before the prompt.
    Restores,
    /// It is refused, naming this file alone, and changes nothing.
    Refused(&'static str),
}

/// The application's file.
pub(crate) const APP: &str = "app.jsonl";

/// The project before every prompt.
pub(crate) fn start() -> Files {
    vec![(APP.to_string(), app(&[]))]
}

/// The application's file with `lines` after its `AppConfig`.
pub(crate) fn app(lines: &[String]) -> String {
    format!("[\"AppConfig\",{{\"name\":\"arena\"}}]\n{}", lines.concat())
}

pub(crate) fn light(id: &str) -> String {
    format!("[\"PointLight\",{{\"$id\":\"{id}\"}}]\n")
}

fn include(path: &str) -> String {
    format!("[\"Include\",{{\"path\":\"{path}\"}}]\n")
}

/// The line that joins the area `name` to the application's file.
pub(crate) fn joined(name: &str) -> String {
    include(&index(name))
}

/// The index file of the area `name`.
pub(crate) fn index(name: &str) -> String {
    format!("assets/areas/{name}/{name}.jsonl")
}

/// The files of the area `name` as `makes_area` leaves them: an index that
/// includes a file with one light.
pub(crate) fn area(name: &str) -> Files {
    let kit = format!("assets/areas/{name}/kit.jsonl");
    vec![
        (index(name), include(&kit)),
        (kit, light(&format!("{name}.lamp"))),
    ]
}

impl Task {
    /// A task that makes an area of its own name, does `then`, and ends as
    /// `end`.
    pub(crate) fn makes_area(title: &'static str, then: Vec<Step>, end: End) -> Self {
        // The file an index includes is there before the index names it.
        let mut steps: Vec<Step> = area(title)
            .into_iter()
            .rev()
            .map(|(path, text)| Step::Write(path, text))
            .collect();
        steps.extend(then);
        Self {
            title,
            new_areas: vec![title],
            files: Vec::new(),
            after: Vec::new(),
            steps,
            end,
        }
    }

    /// What its agent is told, by which the agent knows its part.
    pub(crate) fn brief(&self) -> String {
        format!("build <{}>", self.title)
    }

    /// The task as the `plan` tool takes it.
    pub(crate) fn planned(&self) -> Value {
        json!({
            "title": self.title,
            "brief": self.brief(),
            "new_areas": self.new_areas,
            "files": self.files,
            "after": self.after,
        })
    }

    /// Whether the server is killed under it.
    pub(crate) fn interrupted(&self) -> bool {
        self.end != End::Done
    }
}
