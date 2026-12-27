//! What a scenario is: the tasks of one prompt and what each one's agent does,
//! the user's edit, when the server is killed under it, and what must then be
//! left.

use serde_json::{Value, json};

/// Files of the project, by their path in it: each one's text.
pub(crate) type Files = Vec<(String, String)>;

/// The text of a file in [`Files`] that holds [`PNG`]: the stage writes the
/// picture for it, and reads the picture back as it.
pub(crate) const PICTURE: &str = "(the picture)";

/// A picture of one pixel, which a texture cooks from.
pub(crate) const PNG: [u8; 70] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4,
    0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xdf, 0xe0, 0xf0,
    0x1f, 0x00, 0x07, 0x00, 0x02, 0xbf, 0x2b, 0xd7, 0xc7, 0xe2, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
    0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

/// One prompt, and the server killed under it. `Scenario::of` is one with
/// nothing in it, which the scenarios fill in.
pub(crate) struct Scenario {
    pub(crate) name: &'static str,
    /// The project before the prompt.
    pub(crate) start: Files,
    /// What the application is called, when the prompt asks for a new one.
    pub(crate) title: Option<&'static str>,
    /// The change the coordinator sends to one worker, before any plan.
    pub(crate) fix: Option<Task>,
    pub(crate) tasks: Vec<Task>,
    /// The tasks of the plan made once one of the others failed.
    pub(crate) again: Vec<Task>,
    /// The task that improves the look once the others are done, planned with
    /// them.
    pub(crate) polish: Option<Task>,
    /// The tokens the prompt may use.
    pub(crate) token_limit: Option<u64>,
    /// What the one problem the ended prompt shows says.
    pub(crate) shows: Option<&'static str>,
    /// What the planner is told before the last plan it makes.
    pub(crate) told: Vec<String>,
    pub(crate) edit: Option<Edit>,
    pub(crate) kill: Kill,
    /// What the project may then be: one of these.
    pub(crate) left: Vec<Files>,
    /// The file its tasks add numbered lines to at once, beside what is `left`.
    pub(crate) raced: Option<Raced>,
    /// Whether the prompt fails when it is not cut short.
    pub(crate) fails: bool,
    /// Whether the server checks and cooks what the prompt wrote, as it does
    /// for what an application builds from.
    pub(crate) checks: bool,
    pub(crate) undo: Undo,
    /// The files only its agents' commands changed, which the prompt does not
    /// list as its own.
    pub(crate) commanded: Vec<&'static str>,
    /// Whether the user has its agents' commands sandboxed, as by default.
    pub(crate) sandboxed: bool,
}

/// A file two agents add the lines of `Step::Race` to at once.
#[derive(Clone, Copy)]
pub(crate) struct Raced {
    pub(crate) file: &'static str,
    /// How many each has added, when the server was not killed as they did.
    pub(crate) lines: Option<usize>,
}

/// When the server is killed.
#[derive(Clone, Copy)]
pub(crate) enum Kill {
    /// Once every task has ended, or has carried out its steps when it ends as
    /// `Cut`, and the user's edit is made.
    Played,
    /// Once the prompt has ended.
    Ended,
    /// As soon as this is on the disk.
    Seen(Sight),
    /// So many milliseconds after this was on the disk.
    After(Sight, u64),
    /// Not until the prompt is stopped, as the user does, and has ended.
    Stopped,
}

/// How a command an agent starts leaves a process running.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Left {
    /// It runs on, in a process group of its own, as an agent program starts a
    /// command.
    Grouped,
    /// A shell puts it in the background from a subshell, `(cmd &)`, and exits.
    Forked,
    /// A shell in a session of its own, as Codex starts a command, puts it in
    /// the background, `cmd &`, and exits.
    Backgrounded,
}

/// What a write leaves on the disk, in the order it does.
#[derive(Clone, Copy)]
pub(crate) enum Sight {
    /// What a file held before the prompt, kept.
    Kept,
    /// The record of what the prompt is about to write.
    Noted,
    /// What is to be in this file of the project, before it is in place.
    Partial(&'static str),
    /// This file of the project, other than it was before the prompt.
    Written(&'static str),
    /// This file of the project, gone.
    Gone(&'static str),
}

/// One task of the prompt, as the planner plans it, and its agent's part.
pub(crate) struct Task {
    pub(crate) title: &'static str,
    /// The files it is expected to change, and the numbers, from 1, of the tasks
    /// it runs after.
    pub(crate) files: Vec<&'static str>,
    pub(crate) after: Vec<u32>,
    pub(crate) steps: Vec<Step>,
    pub(crate) end: End,
}

/// What an agent does next.
pub(crate) enum Step {
    Read(&'static str),
    /// Write a file whole.
    Write(String, String),
    /// Ask to write a file whole, which is refused in words that hold the last.
    Refused(&'static str, String, &'static str),
    /// Read a file, and write it with a line more at its end.
    Append(&'static str, String),
    /// Read a file, and write it whole.
    Rewrite(String, String),
    /// Put the second text in place of the first in a file.
    Edit(&'static str, String, String),
    /// Ask for the same, which is refused in words that hold the last.
    EditRefused(&'static str, String, String, &'static str),
    /// Ask to read a file, which may not be shown as text, and take whatever
    /// the answer is.
    Glimpse(&'static str),
    /// Read a file, and delete it.
    Delete(&'static str),
    /// Delete a file, with no read first.
    Removes(&'static str),
    /// Move a file to the second path, with no read first.
    Moves(&'static str, &'static str),
    /// Make a link at the first path to the file at the second, named from the
    /// project's folder, ask to delete it and to move it, which are refused, and
    /// take the link away. Where no link can be made, nothing is done.
    LinkRefused(&'static str, &'static str),
    /// Ask to delete a file, which is refused in words that hold the last.
    DeleteRefused(&'static str, &'static str),
    /// Read a file, and move it to the second path.
    Move(&'static str, &'static str),
    /// Ask to move a file, which is refused in words that hold the last.
    MoveRefused(&'static str, &'static str, &'static str),
    /// Make a link at the first path to the folder at the second, named from
    /// the project's folder, ask to write a file through it, which is refused
    /// in words that hold the last, and take the link away. Where no link can
    /// be made, as on Windows without the right to make one, nothing is done.
    RefusedThrough(&'static str, &'static str, &'static str),
    /// Find the files that match a pattern: these, in order.
    Finds(&'static str, Vec<&'static str>),
    /// Search for a text: it is in these files alone.
    Searches(&'static str, Vec<&'static str>),
    /// Its instructions hold this.
    Knows(&'static str),
    /// Its instructions do not hold this.
    Lacks(&'static str),
    /// Call the task done, and be told of a problem whose words hold this.
    Told(&'static str),
    /// Use this many tokens.
    Spend(u64),
    /// Write a file as the first text, then as the second, over and over until
    /// the server is gone.
    Swap(&'static str, String, String),
    /// Call `check`: nothing is this task's, and what it says holds this.
    Checks(&'static str),
    /// Take a line out of a file others may be changing.
    Drop(&'static str, String),
    /// Add a line to the end of a file others may be changing: each time that is
    /// refused, read the file again and add it to what is there.
    Add(&'static str, String),
    /// Add so many lines to a file, one by one, as `Add` does: `raced(TASK, N)`.
    Race(&'static str, usize),
    /// Write a file as a command of the agent's own does, past the server's
    /// tools: it must have been given its shell.
    Shell(&'static str, String),
    /// Start a command of its own that leaves a process running, as `Left`
    /// says, and say that process's id.
    Spawns(Left),
    /// It was given its shell, or was not.
    Runs(bool),
    /// Its shell runs in its sandbox, or with none and the web beside it.
    Sandboxed(bool),
    /// Write a file beside the project's folder as a command does, which only
    /// one with no sandbox may.
    ShellOutside(&'static str, String),
    /// Say that something happened.
    Mark(Event),
    /// Wait for something to have happened.
    Await(Event),
}

/// What an agent or the test waits for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Event {
    /// The task's agent was started.
    Began(&'static str),
    /// The task's agent has written what the user is to edit.
    Wrote(&'static str),
    /// The task's agent has carried out its steps and now does nothing.
    Holding(&'static str),
    /// The task has ended, and the server has kept what it changed.
    Over(&'static str),
    /// The task is clean, and waits for another to cook.
    Waits(&'static str),
    /// The server was killed.
    Killed,
    /// The user's edit is made.
    Edited,
}

impl Event {
    /// The name of the file that says it happened.
    pub(crate) fn mark(self) -> String {
        match self {
            Self::Began(task) => format!("{task}.began"),
            Self::Wrote(task) => format!("{task}.wrote"),
            Self::Holding(task) => format!("{task}.holding"),
            Self::Over(task) => format!("{task}.over"),
            Self::Waits(task) => format!("{task}.waits"),
            Self::Killed => "killed".to_string(),
            Self::Edited => "edited".to_string(),
        }
    }
}

/// How a task ends.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum End {
    /// Its agent finishes, and the application cooks if it can.
    Done,
    /// Its agent calls it done each time it is told what is wrong, changing
    /// nothing, until it fails for a reason that holds this.
    Fails(&'static str),
    /// Its agent writes this over the file each time it is told what is wrong,
    /// and calls it done, until it fails for a reason that holds the last.
    Breaks(&'static str, &'static str, &'static str),
    /// Its agent hands it back, for this.
    HandsBack(&'static str),
    /// Its agent exits before it calls it done.
    Dies,
    /// The server is killed under it.
    Cut,
}

/// A line the user adds to a file.
pub(crate) struct Edit {
    pub(crate) once: Event,
    pub(crate) file: &'static str,
    pub(crate) line: String,
}

/// What the prompt's Undo does.
#[derive(Clone, Copy)]
pub(crate) enum Undo {
    /// The project is as it was before the prompt, to the byte. It is not
    /// offered when the project is already.
    Restores,
    /// The project is as this, with an edit the user made to a file before the
    /// prompt first wrote it.
    RestoresTo(fn() -> Files),
    /// It is refused, naming this file alone, and changes nothing.
    Refused(&'static str),
    /// The user edits the second file once the first is back: the Undo stops
    /// there, names it and leaves it, and is then refused for it.
    Overtaken(&'static str, &'static str),
}

/// The application's file.
pub(crate) const APP: &str = "app.jsonl";

/// The application's file with `lines` after its `AppConfig`.
pub(crate) fn app(lines: &[String]) -> String {
    format!("[\"AppConfig\",{{\"name\":\"arena\"}}]\n{}", lines.concat())
}

pub(crate) fn light(id: &str) -> String {
    format!("[\"PointLight\",{{\"$id\":\"{id}\"}}]\n")
}

/// Line `n` of those the task `title` adds by `Step::Race`.
pub(crate) fn raced(title: &str, n: usize) -> String {
    light(&format!("{title}_{n}"))
}

pub(crate) fn include(path: &str) -> String {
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

impl Scenario {
    /// One whose prompt does nothing to a project of one application, and is
    /// killed with its tasks' steps carried out.
    pub(crate) fn of(name: &'static str) -> Self {
        Self {
            name,
            start: vec![(APP.to_string(), app(&[]))],
            title: None,
            fix: None,
            tasks: Vec::new(),
            again: Vec::new(),
            polish: None,
            token_limit: None,
            shows: None,
            told: Vec::new(),
            edit: None,
            kill: Kill::Played,
            left: Vec::new(),
            raced: None,
            fails: false,
            checks: true,
            undo: Undo::Restores,
            commanded: Vec::new(),
            sandboxed: true,
        }
    }

    /// Every task of the prompt, in the order they are given out.
    pub(crate) fn all(&self) -> impl Iterator<Item = &Task> {
        let planned = self.fix.iter().chain(&self.tasks).chain(&self.again);
        planned.chain(&self.polish)
    }
}

impl Task {
    /// A task that writes `files` by `steps`, and ends as `end`.
    pub(crate) fn writes(
        title: &'static str,
        files: &[&'static str],
        steps: Vec<Step>,
        end: End,
    ) -> Self {
        Self {
            title,
            files: files.to_vec(),
            after: Vec::new(),
            steps,
            end,
        }
    }

    /// A task that makes an area of its own name and joins it to the application
    /// in `app`, does `then`, and ends as `end`.
    pub(crate) fn makes_area(
        app: &'static str,
        title: &'static str,
        then: Vec<Step>,
        end: End,
    ) -> Self {
        // The file an `Include` names is there before the line that names it.
        let mut steps: Vec<Step> = area(title)
            .into_iter()
            .rev()
            .map(|(path, text)| Step::Write(path, text))
            .collect();
        steps.push(Step::Add(app, joined(title)));
        steps.extend(then);
        Self::writes(title, &[app], steps, end)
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
            "files": self.files,
            "after": self.after,
        })
    }

    /// The task as the `fix` tool takes it.
    pub(crate) fn fix(&self) -> Value {
        json!({ "title": self.title, "brief": self.brief(), "files": self.files })
    }
}
