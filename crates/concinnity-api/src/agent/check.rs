//! The server's check of a run's work: validate the project, send each problem
//! to whoever wrote the line it is in, and cook the application once nothing
//! is left that is the run's to fix.

use concinnity_host::store::source::Root;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use serde_json::Value;

use concinnity_cook::Diagnostic;
use concinnity_cook::authoring::world::{ParseError, entry_id, parse_entry, parse_world_lines};

use super::area;
use super::problem::{Problem, cut, listed};
use super::used::{Apart, Used};
use super::writes::{Other, Standing};
use crate::authoring::named;
use crate::authoring::{locate, validate};
use crate::host::group::{Cut, end_group, read_all, start_group, wait_group};
use crate::host::{Exit, Spawned};
use crate::project::Layout;
use crate::project::apps_under;

// How long a cook may take before it is ended.
const COOK_LIMIT: Duration = Duration::from_mins(15);

/// What the check of a project found.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Checked {
    /// How many asset files it read.
    pub(super) files: usize,
    /// Those in what the applications use.
    pub(super) problems: Vec<Problem>,
    /// The files the applications use.
    pub(super) used: BTreeSet<String>,
    /// The files no application uses.
    pub(super) unused: Vec<Unused>,
    /// The files in areas that no application includes, as far as can be told.
    apart: Vec<Apart>,
    /// The applications' own files.
    apps: Vec<String>,
}

/// Files no application uses, checked apart from those that are.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Unused {
    /// What the user is told is not used.
    pub(super) name: String,
    files: Vec<String>,
    problems: Vec<Problem>,
}

/// What a task's problems are told apart by.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Routing {
    /// Its number.
    pub(super) task: String,
    /// The files it wrote.
    pub(super) wrote: BTreeSet<String>,
    /// The files the prompt's earlier tasks wrote.
    pub(super) earlier: BTreeSet<String>,
    /// The prompt's tasks that are done.
    pub(super) done: BTreeSet<String>,
    /// The project before it began.
    pub(super) before: Known,
    /// The problems there before the prompt's first task began.
    pub(super) outset: Vec<Problem>,
    /// The prompt's other running tasks, and who wrote what.
    pub(super) standing: Standing,
    /// Once a task has failed, what it changed, which the next plan sees to.
    pub(super) later: BTreeSet<String>,
    /// The files that changed since it began other than by the server's
    /// writes, by its commands, another's or the user: they have it checked,
    /// and are never taken for its.
    pub(super) changed: BTreeSet<String>,
}

impl Routing {
    // The other running task numbered `id`, if it is one.
    fn other(&self, id: &str) -> Option<&Other> {
        self.standing.others.iter().find(|other| other.id == id)
    }

    // The task that wrote the line `problem` is in. One in a file and no line of
    // it is the last task's to change the file, unless it is `old`: there before
    // the prompt.
    fn author(&self, problem: &Problem, old: bool) -> Option<&str> {
        let file = self.standing.authored.get(problem.file.as_ref()?)?;
        match problem.line {
            Some(line) => file.wrote(line),
            None => file.last().filter(|_| !old),
        }
    }

    // Whether a task that is done made the file `apart` begins with, which an
    // application included then.
    fn taken_out(&self, apart: &Apart) -> bool {
        let maker = self.standing.made.get(&apart.top);
        maker.is_some_and(|maker| self.done.contains(maker) && !self.left_out(apart))
    }

    // Whether including what is `apart` is the task's to do: it made the file,
    // or wrote there and the task that made it runs no more.
    fn left_out(&self, apart: &Apart) -> bool {
        self.standing.made.get(&apart.top).is_some_and(|maker| {
            *maker == self.task
                || self.other(maker).is_none()
                    && apart.files.iter().any(|file| self.wrote.contains(file))
        })
    }
}

/// What a check found, kept to tell a later one's findings apart by.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Known {
    /// Every problem, in what an application used or not.
    pub(super) problems: Vec<Problem>,
    /// The files the applications used.
    pub(super) used: BTreeSet<String>,
}

// What of a check a task has to do with.
#[derive(Debug, Default, PartialEq, Eq)]
struct Judged {
    /// The problems in what the applications use, and those the prompt has a
    /// part in elsewhere.
    pub(super) problems: Vec<Problem>,
    /// What no application uses, each once.
    pub(super) unused: Vec<String>,
    /// The files an application used before the task and none does now, which
    /// the task did not write.
    pub(super) dropped: Vec<String>,
}

impl Checked {
    /// All it found, in what an application uses or not.
    pub(super) fn known(self) -> Known {
        let unused = self.unused.into_iter().flat_map(|unused| unused.problems);
        Known {
            problems: self.problems.into_iter().chain(unused).collect(),
            used: self.used,
        }
    }

    /// What it found, by whose each is, for the task of `routing`. A file in an
    /// area it made that no application includes is a problem of its own.
    pub(super) fn routed(self, routing: &Routing) -> Routed {
        let apps = self.apps.join(" or ");
        let left_out = |apart: &&Apart| routing.left_out(apart);
        let left_out: Vec<Problem> = self
            .apart
            .iter()
            .filter(left_out)
            .map(|apart| not_included(&apart.top, &apps))
            .collect();
        let taken_out = self.apart.iter().filter(|apart| routing.taken_out(apart));
        let taken_out: Vec<String> = taken_out.map(|apart| apart.top.clone()).collect();
        let Judged {
            problems,
            unused,
            dropped,
        } = self.judged(routing);
        let mut routed = Routed {
            unused,
            dropped,
            ..route(&problems, routing)
        };
        routed.mine.extend(left_out);
        for file in taken_out {
            if !routed.dropped.contains(&file) {
                routed.dropped.push(file);
            }
        }
        routed
    }

    // This check for the task of `routing`. Files no application uses may
    // lack what they need from ones that are gone, and are never cooked, so
    // their problems count only once the prompt writes there, and then not what
    // was there before in lines it did not write. What another running task
    // wrote is that one's to include.
    fn judged(self, routing: &Routing) -> Judged {
        let wrote = |file: &String| routing.wrote.contains(file);
        let others = |file: &String| writer(&routing.standing.others, file).is_some();
        let mut judged = Judged {
            problems: self.problems,
            unused: Vec::new(),
            dropped: Vec::new(),
        };
        // An area another running task wrote in is its to include, all of it.
        let theirs: BTreeSet<String> = self
            .unused
            .iter()
            .filter(|unused| unused.files.iter().any(others))
            .map(|unused| unused.name.clone())
            .collect();
        for unused in self.unused {
            let dropped = unused.files.iter().filter(|file| {
                routing.before.used.contains(*file) && !wrote(file) && !others(file)
            });
            for file in dropped {
                if !judged.dropped.contains(file) {
                    judged.dropped.push(file.clone());
                }
            }
            let own = |file: &String| wrote(file) || routing.earlier.contains(file);
            if unused.files.iter().any(own) {
                let counts = |problem: &Problem| {
                    let old = routing.outset.iter().any(|known| known.same(problem));
                    !old || routing.author(problem, old).is_some()
                };
                judged
                    .problems
                    .extend(unused.problems.into_iter().filter(counts));
            } else if theirs.contains(&unused.name) {
                continue;
            }
            if !judged.unused.contains(&unused.name) {
                judged.unused.push(unused.name);
            }
        }
        judged
    }
}

// The file at `file`, in an area, is in no application, of which `apps` are the
// files.
fn not_included(file: &str, apps: &str) -> Problem {
    Problem {
        file: Some(file.to_string()),
        line: None,
        diagnostic: Diagnostic::world(format!(
            "no application includes this file, so nothing in it is ever loaded. Add \
             [\"Include\",{{\"path\":\"{file}\"}}] to the file of the application it is for \
             ({apps}), or to a file that one includes"
        )),
    }
}

/// Validate every asset file of the project at `at`: each application, and each
/// file neither one nor another file includes, as a whole, which checks the
/// files it includes within it. Each problem once, prefixed with the file and
/// line it is in.
pub(super) fn check(at: &Layout) -> Checked {
    let root = at.root();
    let found = at.files();
    let name = |path: &Path| named(root, path);
    let mut problems: Vec<Problem> = found
        .unreadable
        .iter()
        .map(|(dir, e)| Problem::unplaced(format!("{}: {e}", name(dir))))
        .collect();
    let used = Used::of(&found.files, at);
    let root = &at.held();
    let unread: Vec<Unread> = found
        .files
        .iter()
        .filter_map(|file| {
            let text = std::fs::read_to_string(file).ok()?;
            let error = parse_world_lines(&text).err()?;
            Some(Unread {
                file: name(file),
                error,
            })
        })
        .collect();
    for top in &used.tops {
        add(&mut problems, whole(top, root, &unread));
    }
    let mut unused: Vec<Unused> = Vec::new();
    for tree in used.unused {
        let mut own = Vec::new();
        add(&mut own, whole(&tree.top, root, &unread));
        own.retain(|p| !problems.contains(p) && !unused.iter().any(|u| u.problems.contains(p)));
        unused.push(Unused {
            name: tree.name,
            files: tree.files,
            problems: own,
        });
    }
    Checked {
        files: found.files.len(),
        problems,
        used: used.included,
        unused,
        apart: used
            .apart
            .into_iter()
            .filter(|apart| area::area_of(at, &apart.top).is_some())
            .collect(),
        apps: apps_under(at.root())
            .iter()
            .map(|app| named(at.root(), &app.path))
            .collect(),
    }
}

// A file with lines that are no entry.
struct Unread {
    file: String,
    error: ParseError,
}

impl Unread {
    // Whether `message`, an error of a file that includes it, says what is wrong
    // in it. A path in it may be written with either separator.
    fn is_quoted(&self, message: &str) -> bool {
        let mut lines = self.error.0.iter();
        let slashed = message.replace('\\', "/");
        slashed.contains(&self.file) && lines.all(|line| message.contains(&line.to_string()))
    }

    // A problem for each such line, where it is.
    fn problems(&self) -> impl Iterator<Item = Problem> {
        self.error.0.iter().map(|line| Problem {
            file: Some(self.file.clone()),
            line: Some(line.line),
            diagnostic: Diagnostic::world(&line.message),
        })
    }
}

// Put each of `more` in `problems` that is not there yet.
fn add(problems: &mut Vec<Problem>, more: impl IntoIterator<Item = Problem>) {
    for problem in more {
        if !problems.contains(&problem) {
            problems.push(problem);
        }
    }
}

// The problems of the file `top` in the project an agent reads from `held` and
// of those it includes, checked as a whole. The lines of an `unread` one are
// problems of their own, not of the line that includes it.
fn whole(top: &Path, held: &Root, unread: &[Unread]) -> Vec<Problem> {
    let root = held.dir();
    let label = named(root, top);
    if let Some(unread) = unread.iter().find(|unread| unread.file == label) {
        return unread.problems().collect();
    }
    let errors = match validate(top, Some(held)) {
        Ok(Ok(_)) => return Vec::new(),
        Ok(Err(errors)) => errors,
        Err(e) => {
            return vec![Problem {
                file: Some(label),
                line: None,
                diagnostic: Diagnostic::world(e.to_string()),
            }];
        }
    };
    locate(top, Some(held), errors)
        .into_iter()
        .flat_map(|error| {
            let said = error.diagnostic.message();
            if let Some(unread) = unread.iter().find(|unread| unread.is_quoted(said)) {
                return unread.problems().collect();
            }
            vec![match &error.file {
                Some(at) => Problem {
                    file: Some(named(root, at)),
                    line: error.line,
                    diagnostic: error.diagnostic,
                },
                None => Problem::unplaced(format!("{label}: {}", error.diagnostic)),
            }]
        })
        .collect()
}

/// The problems a check found, by whose they are.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Routed {
    /// In lines the run wrote: the run's to fix.
    pub(super) mine: Vec<Problem>,
    /// The prompt's, in lines no running task wrote: its doing, maybe, or an
    /// earlier task's.
    pub(super) appeared: Vec<Problem>,
    /// There before the prompt's first task began, or left by a task that
    /// failed, for the next plan: never sent.
    pub(super) noted: Vec<Problem>,
    /// In lines another running task of the prompt wrote: that task's, so neither
    /// sent nor noted here.
    pub(super) theirs: Vec<Problem>,
    /// The number of the first task `theirs` waits on.
    pub(super) waits_for: Option<String>,
    /// What no application uses, whose problems are left out.
    pub(super) unused: Vec<String>,
    /// The files an application used when the run began or a task before it was
    /// done, which it did not write: its change may have taken them out.
    pub(super) dropped: Vec<String>,
}

// The first task of `others` that wrote `file`.
fn writer<'a>(others: &'a [Other], file: &str) -> Option<&'a Other> {
    others.iter().find(|other| other.files.contains(file))
}

impl Routed {
    /// Whether nothing is wrong, whoever it would be to fix.
    pub(super) fn is_clean(&self) -> bool {
        self.mine.is_empty() && self.theirs.is_empty() && self.elsewhere().is_empty()
    }

    /// Every problem that is not the run's to fix.
    pub(super) fn elsewhere(&self) -> Vec<Problem> {
        self.appeared.iter().chain(&self.noted).cloned().collect()
    }
}

/// `found` split by whose each problem is, for the task of `routing`. One in a
/// line a running task wrote is that task's, however old, whoever else wrote in
/// the file. Of the others, one there before the prompt's first task began, in a
/// line no task wrote, is only noted, and the rest are the prompt's own, one an
/// earlier task of it left among them. So no task is failed for a line another
/// wrote, or sent to change it.
///
/// A problem is the same one as an earlier one when its file and what it says
/// are, whatever line it moved to, and each earlier one matches one found. A
/// new one no file is named for is the run's when it wrote anything and no
/// other task runs; while one does, it may be either's, so it is not the run's,
/// which keeps the cook from running.
fn route(found: &[Problem], routing: &Routing) -> Routed {
    let mut outset: Vec<&Problem> = routing.outset.iter().collect();
    let mut before: Vec<&Problem> = routing.before.problems.iter().collect();
    let mut routed = Routed::default();
    for problem in found {
        let own = problem.clone();
        let file = problem.file.as_deref();
        let there = taken(&mut before, problem);
        let old = taken(&mut outset, problem);
        let author = routing.author(problem, old);
        let mine = file.map_or(
            !old && !there && !routing.wrote.is_empty() && routing.standing.others.is_empty(),
            |_| author == Some(routing.task.as_str()),
        );
        let later = file.map_or_else(
            || there && !routing.later.is_empty(),
            |file| routing.later.contains(file),
        );
        if mine {
            routed.mine.push(own);
        } else if let Some(other) = author.and_then(|author| routing.other(author)) {
            routed.waits_for.get_or_insert_with(|| other.id.clone());
            routed.theirs.push(own);
        } else if old && author.is_none() || later {
            routed.noted.push(own);
        } else {
            routed.appeared.push(own);
        }
    }
    routed
}

// Whether `problem` is one of `known`, which each match takes one out of.
fn taken(known: &mut Vec<&Problem>, problem: &Problem) -> bool {
    let at = known.iter().position(|known| known.same(problem));
    at.map(|at| known.swap_remove(at)).is_some()
}

/// The problems of the project at `at` that a prompt left there, whose tasks
/// wrote `wrote`, with `outset` those there before its first task began.
pub(super) fn left_by(at: &Layout, wrote: BTreeSet<String>, outset: &[Problem]) -> Vec<Problem> {
    let routing = Routing {
        earlier: wrote,
        outset: outset.to_vec(),
        ..Routing::default()
    };
    check(at).routed(&routing).appeared
}

/// What follows a run's check.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    /// Nothing is the run's to fix. The application cooked, unless problems
    /// that are not the run's are left, which would fail the cook too.
    Clean,
    /// These are the run's to fix.
    Fix(String),
    /// The run cannot go on, for this.
    Fail(String),
    /// Nothing is the run's, but the running task with this number left
    /// problems that keep the application from cooking: check again once
    /// that one checks or ends.
    Wait(String),
    /// The cook failed on an asset the running task `id` wrote: it is that one's
    /// to fix, and this run waits.
    Theirs { id: String, why: String },
}

/// Why a cook did not pass.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum CookFailed {
    /// The application did not cook, for this; the agent may fix it.
    Broken(String),
    /// The cook was ended before it finished, for this.
    Ended(String),
}

/// Check the project at `at` for the run of `routing`, and cook it with `cook`
/// once nothing is left to fix. `standing` says who wrote what as things then
/// are. The problems come back beside the verdict, by whose they are; while any
/// is left, nothing is cooked.
pub(super) fn verify(
    at: &Layout,
    mut routing: Routing,
    standing: &dyn Fn() -> Standing,
    cook: &dyn Fn(&Path) -> Result<(), CookFailed>,
) -> (Verdict, Routed) {
    let (checked, now) = settled(at, standing);
    routing.standing = now;
    let routing = &routing;
    let mut routed = checked.routed(routing);
    if !routed.mine.is_empty() {
        return (Verdict::Fix(listed(&routed.mine).join("\n")), routed);
    }
    if let Some(other) = &routed.waits_for {
        return (Verdict::Wait(other.clone()), routed);
    }
    // The cook checks each application whole, so it cannot pass while a
    // problem is left in what one uses.
    if !routed.elsewhere().is_empty() {
        return (Verdict::Clean, routed);
    }
    let verdict = match cook(at.root()) {
        Ok(()) => Verdict::Clean,
        Err(CookFailed::Broken(e)) => {
            let names = |files: &BTreeSet<String>| names(at, files, &e);
            // The task that wrote the asset or the source file it names, else one
            // that wrote in the area it names.
            // A source file it names that a running task wrote is that one's,
            // whoever wrote the line naming it.
            let source = |files: &BTreeSet<String>| names_source(&e, files);
            let wrote_source = source(&routing.wrote);
            let their_source = routing.standing.others.iter().find(|o| source(&o.files));
            let author = asset_author(&routing.standing, &e);
            let mine = wrote_source
                || their_source.is_none()
                    && author.map_or_else(|| names(&routing.wrote), |id| id == routing.task);
            let other = their_source
                .filter(|_| !wrote_source)
                .or_else(|| match author {
                    Some(id) => routing.other(id),
                    None => routing.standing.others.iter().find(|o| names(&o.files)),
                });
            // In a line of a file changed past the server's writes, which no
            // task can be shown to have written: no one's to fix, and shown on
            // the prompt.
            let unowned = !wrote_source
                && their_source.is_none()
                && author.is_none()
                && declared_in(at, &routing.changed, &e);
            if unowned {
                routed
                    .appeared
                    .push(Problem::unplaced(format!("The cook failed: {e}")));
                Verdict::Clean
            } else if mine {
                Verdict::Fix(format!("The cook failed: {e}"))
            } else if let Some(other) = other {
                Verdict::Theirs {
                    id: other.id.clone(),
                    why: e,
                }
            } else if names(&routing.later) {
                routed
                    .noted
                    .push(Problem::unplaced(format!("The cook failed: {e}")));
                Verdict::Clean
            } else {
                Verdict::Fix(format!("The cook failed: {e}"))
            }
        }
        Err(CookFailed::Ended(e)) => Verdict::Fail(format!("the cook was ended: {e}")),
    };
    (verdict, routed)
}

// How many times a check is made over while files change under it.
const TRIES: usize = 5;

/// A check of the project at `at`, and who wrote what of it by `now`: made again
/// while that changes as the check reads, so a line it names is the one there.
/// An agent writes far less often than a check takes, so a few times are enough.
pub(super) fn settled<T: PartialEq>(at: &Layout, now: impl Fn() -> T) -> (Checked, T) {
    let mut before = now();
    let mut tries = 1;
    loop {
        let checked = check(at);
        let after = now();
        if before == after || tries == TRIES {
            return (checked, after);
        }
        before = after;
        tries += 1;
    }
}

// Whether the first line of `error` names `id`, whole. Only that line names an
// asset; those under it may quote a shader, where `lamps.x` is no id. An id of
// one plain word counts only in quotes.
fn names_id(error: &str, id: &str) -> bool {
    let error = error.lines().next().unwrap_or_default();
    let part = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    !id.is_empty()
        && error.match_indices(id).any(|(at, _)| {
            let (before, after) = (&error[..at], &error[at + id.len()..]);
            let quoted = before.ends_with('\'') && after.starts_with('\'');
            let whole = !before.ends_with(part) && !after.starts_with(part);
            quoted || whole && id.contains('.')
        })
}

// The length of the longest path in `value`, the args of an entry, that the first
// line of `error` names, or 0. A cook quotes a source file as the entry has it,
// or with the project's folder before it.
fn names_file(error: &str, value: &Value) -> usize {
    match value {
        Value::String(path) if path.contains('.') => {
            let error = error.lines().next().unwrap_or_default();
            let named = error.match_indices(path.as_str()).any(|(at, _)| {
                let (before, after) = (&error[..at], &error[at + path.len()..]);
                before.ends_with(['\'', '/', '\\']) && after.starts_with('\'')
            });
            if named { path.len() } else { 0 }
        }
        Value::Array(values) => longest(error, values.iter()),
        Value::Object(fields) => longest(error, fields.values()),
        _ => 0,
    }
}

fn longest<'a>(error: &str, values: impl Iterator<Item = &'a Value>) -> usize {
    values.map(|v| names_file(error, v)).max().unwrap_or(0)
}

// Whether the first line of `error` names one of `files`, as a cook quotes a
// source file.
fn names_source(error: &str, files: &BTreeSet<String>) -> bool {
    files
        .iter()
        .any(|file| names_file(error, &Value::String(file.clone())) > 0)
}

// Whether a line of one of `files` declares an asset that `error` names, or
// names the source file it does.
fn declared_in(at: &Layout, files: &BTreeSet<String>, error: &str) -> bool {
    files.iter().any(|file| {
        let text = std::fs::read_to_string(at.root().join(file)).unwrap_or_default();
        text.lines().any(|line| {
            parse_entry(line.trim()).is_ok_and(|entry| {
                entry_id(&entry).is_some_and(|id| names_id(error, id))
                    || entry
                        .get("args")
                        .is_some_and(|args| names_file(error, args) > 0)
            })
        })
    })
}

// The task that wrote the line declaring an asset that `error` names, or else a
// line with the source file it names: many errors of one give no asset.
fn asset_author<'a>(standing: &'a Standing, error: &str) -> Option<&'a str> {
    let mut of_file = None;
    let mut most = 0;
    for file in standing.authored.values() {
        for (at, line) in file.text.lines().enumerate() {
            let Some(author) = file.wrote(at + 1) else {
                continue;
            };
            let Ok(entry) = parse_entry(line.trim()) else {
                continue;
            };
            if entry_id(&entry).is_some_and(|id| names_id(error, id)) {
                return Some(author);
            }
            let named = entry.get("args").map_or(0, |args| names_file(error, args));
            if named > most {
                (of_file, most) = (Some(author), named);
            }
        }
    }
    of_file
}

// Whether `error` names an id in an area of the project at `at` that one of
// `files` is in: such an id starts with the area's name and a dot. Only the
// first line names an asset; those under it may quote a shader, where `lamps.x`
// is no id.
fn names(at: &Layout, files: &BTreeSet<String>, error: &str) -> bool {
    let error = error.lines().next().unwrap_or_default();
    let areas = files.iter().filter_map(|file| area::area_of(at, file));
    areas.collect::<BTreeSet<_>>().iter().any(|area| {
        error.match_indices(&area::id_prefix(area)).any(|(at, _)| {
            // The name starts there, not inside a longer one.
            error[..at]
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        })
    })
}

/// The cook going on now, which the server ends as it stops: in a group of
/// its own, a cook is out of reach of the Ctrl+C that stops the server.
#[derive(Default)]
pub(super) struct Cooking(Mutex<Option<u32>>);

impl Cooking {
    /// End the cook going on, with all it started.
    pub(super) fn end(&self) {
        if let Some(pid) = *self.0.lock().unwrap_or_else(PoisonError::into_inner) {
            end_group(pid);
        }
    }

    fn set(&self, pid: Option<u32>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = pid;
    }
}

// Forgets the cook once it is over, however that came.
struct Cooked<'a>(&'a Cooking);

impl Drop for Cooked<'_> {
    fn drop(&mut self) {
        self.0.set(None);
    }
}

/// Cook each application of the project at `project` with the `cn` at `cn`, in a
/// process of its own run there, as `cn cook` would, kept in `cooking` while it
/// runs: nothing, or why one failed. A cook is ended, with all it started, once
/// `stop` is set or once it has taken 15 minutes.
pub(super) fn cook(
    cn: &Path,
    project: &Path,
    stop: &AtomicBool,
    cooking: &Cooking,
) -> Result<(), CookFailed> {
    for app in apps_under(project) {
        let command = crate::child::cook(cn, project, &app.path);
        let Spawned {
            pid,
            input,
            output,
            errors,
            process,
        } = start_group(command, |_| Ok(()))
            .map_err(|e| CookFailed::Broken(format!("the cook did not start: {e}")))?;
        cooking.set(Some(pid));
        let _cooked = Cooked(cooking);
        drop(read_all(output));
        let stderr = read_all(errors);
        let waited = wait_group(pid, process, stop, Some(COOK_LIMIT));
        // Kept open until here: its end tells the cook that the server is gone.
        drop(input);
        let exit = waited.map_err(|cut| {
            let why = match cut {
                Cut::Stopped => "it was stopped",
                Cut::TooLong => "it took longer than 15 minutes",
                Cut::Unwatched => "it could not be watched",
            };
            CookFailed::Ended(format!("{}: {why}", app.name))
        })?;
        if exit != Exit::Code(0) {
            let stderr = stderr.join().unwrap_or_default();
            let why =
                reason(&stderr).unwrap_or_else(|| "it failed with no reason given".to_string());
            return Err(CookFailed::Broken(format!("{}: {why}", app.name)));
        }
    }
    Ok(())
}

// The most of a cook's error an agent is sent, in bytes.
const REASON: usize = 4000;

// Why a cook that printed `stderr` failed: its error, which comes last, with
// the lines under it, such as where in a shader the compiler stopped.
fn reason(stderr: &str) -> Option<String> {
    const LABEL: &str = "Error: ";
    let start = stderr
        .rmatch_indices(LABEL)
        .map(|(at, _)| at)
        .find(|&at| at == 0 || stderr[..at].ends_with('\n'))?;
    let why = stderr[start + LABEL.len()..].trim();
    Some(cut(why, REASON))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::{BTreeMap, BTreeSet};
    #[cfg(unix)]
    use std::sync::atomic::Ordering;
    #[cfg(unix)]
    use std::time::Instant;

    use concinnity_testing::TempTree;

    use super::*;
    use crate::agent::lines::{Authored, Lines};
    use crate::agent::scope::tests::layout;

    const APP: &str = concat!(
        r#"["AppConfig",{"name":"arena"}]"#,
        "\n",
        r#"["Material",{"$id":"warm"}]"#,
        "\n",
        r#"["ProceduralMesh",{"$id":"cube","generator":"box"}]"#,
        "\n",
        r#"["Include",{"path":"assets/areas/market/market.jsonl"}]"#,
        "\n",
    );

    const INDEX: &str = "assets/areas/market/market.jsonl";

    // What a run that wrote the market's index file wrote.
    fn market() -> BTreeSet<String> {
        BTreeSet::from([INDEX.to_string()])
    }

    // The number of the task a check is for.
    const ME: &str = "7.1";

    // How things stand in the project at `root` with every line of `wrote` the
    // checked task's, and of what each of `others` wrote that one's. A file that
    // is not there has nine lines.
    fn standing(root: &Path, wrote: &BTreeSet<String>, others: &[Other]) -> Standing {
        let mut standing = Standing {
            others: others.to_vec(),
            ..Standing::default()
        };
        let theirs = others.iter().map(|other| (other.id.as_str(), &other.files));
        for (task, files) in theirs.chain([(ME, wrote)]) {
            for file in files {
                let text = std::fs::read_to_string(root.join(file))
                    .unwrap_or_else(|_| "1\n2\n3\n4\n5\n6\n7\n8\n9\n".to_string());
                let mut lines = Lines::default();
                lines.change(task, "", &text);
                let authored = Authored { text, lines };
                standing.authored.insert(file.clone(), authored);
            }
        }
        standing
    }

    // The routing of the first task of a prompt, which wrote `wrote`, where no
    // file an application used before it is told of.
    fn routing(wrote: &BTreeSet<String>, before: &[Problem], others: &[Other]) -> Routing {
        Routing {
            task: ME.to_string(),
            wrote: wrote.clone(),
            before: Known {
                problems: before.to_vec(),
                used: BTreeSet::new(),
            },
            outset: before.to_vec(),
            standing: standing(Path::new("nowhere"), wrote, others),
            ..Routing::default()
        }
    }

    // The verdict on the task `routing` is of.
    fn judge(
        tree: &TempTree,
        wrote: &BTreeSet<String>,
        before: &[Problem],
        others: &[Other],
        cook: &dyn Fn(&Path) -> Result<(), CookFailed>,
    ) -> (Verdict, Routed) {
        let now = || standing(tree.path(), wrote, others);
        verify(
            &layout(tree.path()),
            routing(wrote, before, &[]),
            &now,
            cook,
        )
    }

    fn problem(file: Option<&str>, line: usize, what: &str) -> Problem {
        Problem {
            file: file.map(str::to_string),
            line: Some(line),
            diagnostic: Diagnostic::world(what),
        }
    }

    #[test]
    fn a_problem_is_the_runs_when_it_is_in_a_file_the_run_wrote() {
        let found = [
            problem(Some(INDEX), 1, "mine"),
            problem(Some(INDEX), 4, "old and moved"),
            problem(Some("app.jsonl"), 3, "the user's"),
            problem(None, 0, "unplaced and old"),
            problem(None, 0, "unplaced and new"),
        ];
        let before = [
            problem(Some(INDEX), 2, "old and moved"),
            problem(None, 0, "unplaced and old"),
        ];
        let of = |problems: &[usize]| -> Vec<Problem> {
            problems.iter().map(|&i| found[i].clone()).collect()
        };
        let routed = route(&found, &routing(&market(), &before, &[]));
        // An old one in a file the run wrote is the run's too.
        assert_eq!(routed.mine, of(&[0, 1, 4]));
        assert_eq!(routed.appeared, of(&[2]));
        assert_eq!(routed.noted, of(&[3]));
        let routed = route(&found, &routing(&BTreeSet::new(), &before, &[]));
        assert!(
            routed.mine.is_empty(),
            "a run that wrote nothing broke nothing"
        );
        assert_eq!(routed.elsewhere().len(), found.len());
    }

    const LAMPS: &str = "assets/areas/lamps/lamps.jsonl";

    fn lamps() -> Other {
        Other {
            id: "7.2".into(),
            files: BTreeSet::from([LAMPS.to_string()]),
        }
    }

    #[test]
    fn a_problem_in_what_only_another_running_task_wrote_is_that_ones() {
        let found = [
            problem(Some(INDEX), 1, "mine"),
            problem(Some("assets/areas/lamps/lamps.jsonl"), 2, "half done"),
            problem(None, 0, "unplaced and new"),
            problem(None, 0, "unplaced and old"),
        ];
        let before = [problem(None, 0, "unplaced and old")];
        let routed = route(&found, &routing(&market(), &before, &[lamps()]));
        assert_eq!(routed.mine, found[0..=0]);
        assert_eq!(routed.theirs, found[1..=1]);
        // An unplaced new one may be either task's while both run, so it is
        // noted, never waited on: two tasks would wait on each other.
        assert_eq!(routed.appeared, found[2..=2]);
        assert_eq!(routed.noted, found[3..=3]);
        assert_eq!(routed.waits_for.as_deref(), Some("7.2"));
        assert_eq!(routed.elsewhere().len(), 2, "theirs are not noted here");
        let alone = route(&found[2..3], &routing(&market(), &[], &[]));
        assert_eq!(
            alone.mine.len(),
            1,
            "with no other running, it is the run's"
        );
        // In a file both wrote it is the one's that wrote the line, and the
        // other waits for it, however old it is.
        let mut shared = routing(&market(), &[], &[lamps()]);
        let text = "user\nlamps\nmarket\n";
        let mut lines = Lines::default();
        lines.change("7.2", "user\n", "user\nlamps\n");
        lines.change(ME, "user\nlamps\n", text);
        let file = Authored {
            text: text.to_string(),
            lines,
        };
        shared.standing.authored.insert(INDEX.to_string(), file);
        let whole = Problem {
            line: None,
            ..problem(Some(INDEX), 0, "whole")
        };
        let found = [
            problem(Some(INDEX), 1, "user's, old"),
            problem(Some(INDEX), 1, "user's, new"),
            problem(Some(INDEX), 2, "lamps, old"),
            problem(Some(INDEX), 3, "market's"),
            whole.clone(),
        ];
        shared.outset = vec![found[0].clone(), found[2].clone()];
        let routed = route(&found, &shared);
        assert_eq!(routed.noted, found[0..=0]);
        assert_eq!(routed.appeared, found[1..=1]);
        assert_eq!(routed.theirs, found[2..=2]);
        // One in no line is the last to change the file's, unless it is old.
        assert_eq!(routed.mine, found[3..]);
        shared.outset = vec![whole];
        assert_eq!(route(&found[4..], &shared).noted, found[4..]);
    }

    // What an earlier task of the prompt left is the prompt's own, and stays
    // apart from what was there before it.
    #[test]
    fn a_problem_an_earlier_task_left_goes_to_the_task_that_writes_its_line() {
        let hall = "assets/areas/hall/hall.jsonl";
        let found = [
            problem(Some(INDEX), 1, "left"),
            problem(Some(hall), 1, "there before the prompt"),
            problem(None, 0, "left, in no file"),
        ];
        let there = Routing {
            outset: found[1..=1].to_vec(),
            ..routing(&BTreeSet::new(), &found, &[])
        };
        // The task did not write there: it is told of it.
        let routed = route(&found, &there);
        assert_eq!(routed.noted, found[1..=1]);
        assert_eq!(routed.appeared, [found[0].clone(), found[2].clone()]);
        // The task that writes the line fixes it.
        let writes = Routing {
            outset: there.outset.clone(),
            ..routing(&market(), &found, &[])
        };
        let routed = route(&found, &writes);
        assert_eq!(routed.mine, found[0..=0]);
        // One a failed task left is the next plan's to see to, and still keeps
        // the application from cooking.
        let routed = route(
            &found,
            &Routing {
                later: market(),
                ..there
            },
        );
        assert_eq!(routed.noted, found);
        assert!(routed.appeared.is_empty() && routed.mine.is_empty());
    }

    // A check reads what an application names anywhere in the project, hidden
    // folders too, and says where its problems are.
    #[test]
    fn a_check_reads_what_an_application_names_anywhere_in_the_project() {
        let tree = TempTree::new();
        for file in ["src/data.jsonl", "assets/.kept/data.jsonl"] {
            let app = format!(
                "[\"AppConfig\",{{\"name\":\"arena\"}}]\n[\"Include\",{{\"path\":\"{file}\"}}]\n"
            );
            tree.write("app.jsonl", &app);
            tree.write(file, "[\"NotARealAssetType\",{}]\n");
            let checked = check(&layout(tree.path()));
            assert!(!checked.problems.is_empty(), "{file}");
            assert!(
                checked
                    .problems
                    .iter()
                    .all(|p| p.file.as_deref() == Some(file)),
                "{file}: {:?}",
                checked.problems
            );
        }
    }

    #[test]
    fn a_clean_task_waits_while_another_left_problems_and_is_not_cooked() {
        let tree = TempTree::new();
        let app = format!("{APP}[\"Include\",{{\"path\":\"assets/areas/lamps/lamps.jsonl\"}}]\n");
        tree.write("app.jsonl", &app);
        tree.write(
            INDEX,
            "[\"Prop\",{\"$id\":\"market.stall\",\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        tree.write("assets/areas/lamps/lamps.jsonl", "[\"NoSuchType\",{}]\n");
        let cooked = Cell::new(0);
        let cook = |_: &Path| {
            cooked.set(cooked.get() + 1);
            Ok(())
        };
        let (verdict, routed) = judge(&tree, &market(), &[], &[lamps()], &cook);
        assert_eq!(verdict, Verdict::Wait("7.2".into()), "{routed:?}");
        assert_eq!(cooked.get(), 0);
        // One there before the prompt, in a line no task wrote, never makes the
        // task wait.
        let before = check(&layout(tree.path())).known().problems;
        let idle = Other {
            files: BTreeSet::new(),
            ..lamps()
        };
        let (verdict, routed) = judge(&tree, &market(), &before, &[idle], &cook);
        assert_eq!(verdict, Verdict::Clean, "{routed:?}");
        assert_eq!(routed.noted.len(), 1);
        assert_eq!(cooked.get(), 0);
    }

    #[test]
    fn a_cook_error_naming_another_tasks_id_is_that_ones() {
        let tree = TempTree::new();
        let (at, others) = (layout(tree.path()), [lamps()]);
        let named = |e: &str| {
            others
                .iter()
                .find(|o| names(&at, &o.files, e))
                .map(|o| o.id.clone())
        };
        assert_eq!(named("mesh for 'lamps.post' not found"), Some("7.2".into()));
        assert_eq!(named("streetlamps.post is missing"), None, "a longer name");
        assert_eq!(named("market.stall is missing"), None);
        // One in an area the task wrote in too is its own to fix.
        tree.write("app.jsonl", "[\"AppConfig\",{\"name\":\"arena\"}]\n");
        let broken = |_: &Path| Err(CookFailed::Broken("lamps.post is missing".into()));
        let of = |wrote| judge(&tree, &wrote, &[], &others, &broken).0;
        assert!(matches!(of(market()), Verdict::Theirs { .. }));
        let both = BTreeSet::from([INDEX.to_string(), LAMPS.to_string()]);
        assert!(matches!(of(both), Verdict::Fix(_)));
        // Where each wrote a line of one file, it is the one's whose asset it is.
        let text = "[\"Texture\",{\"$id\":\"tex\"}]\n[\"Prop\",{\"$id\":\"lamps.post\"}]\n";
        let mut lines = Lines::default();
        lines.change("7.2", "", "[\"Texture\",{\"$id\":\"tex\"}]\n");
        lines.change(ME, "[\"Texture\",{\"$id\":\"tex\"}]\n", text);
        let text = text.to_string();
        let shared = Standing {
            authored: BTreeMap::from([(LAMPS.to_string(), Authored { text, lines })]),
            ..Standing::default()
        };
        for (error, author) in [
            ("Texture 'tex': Invalid PNG signature", Some("7.2")),
            ("lamps.post is missing", Some(ME)),
            ("a tex is missing", None),
            ("streetlamps.post.x is missing", None),
        ] {
            assert_eq!(asset_author(&shared, error), author, "{error}");
        }
        // Many errors of a source file name only its path, as the cook does here.
        let files = [
            r#"["Texture",{"$id":"tex","source":"assets/bad.png"}]"#,
            r#"["AudioClip",{"$id":"clip","source":"assets/bad.wav"}]"#,
            r#"["Mesh",{"$id":"mesh","source":"assets/bad.glb"}]"#,
            r#"["EnvironmentMap",{"$id":"env","source":"./assets/bad.hdr"}]"#,
        ];
        let theirs = files.map(|line| format!("{line}\n")).concat();
        let text = theirs.clone() + "[\"Texture\",{\"$id\":\"mine\",\"source\":\"bad.png\"}]\n";
        let mut lines = Lines::default();
        lines.change("7.2", "", &theirs);
        lines.change(ME, &theirs, &text);
        let sources = Standing {
            others: vec![lamps()],
            authored: BTreeMap::from([(LAMPS.to_string(), Authored { text, lines })]),
            ..Standing::default()
        };
        const PNG: &str = "arena: '/work/it's/assets/bad.png': failed to read PNG info: Invalid \
                           PNG signature.";
        for (error, author) in [
            (PNG, Some("7.2")),
            (
                "arena: AudioClip: 'assets/bad.wav' is not a decodable audio file: unsupported \
                 feature: core (probe): no suitable format reader found",
                Some("7.2"),
            ),
            (
                "arena: Asset 'mesh': glTF import failed: '/work/assets/bad.glb': not a valid \
                 glTF/GLB file: expected value at line 1 column 1",
                Some("7.2"),
            ),
            (
                "arena: '/work/assets/bad.glb': not a valid glTF/GLB file: expected value at \
                 line 1 column 1",
                Some("7.2"),
            ),
            (
                "arena: failed to decode HDR '/work/./assets/bad.hdr': missing Radiance magic \
                 header, got \"junk\"",
                Some("7.2"),
            ),
            (
                "arena: '/work/bad.png': failed to read PNG info: Invalid PNG signature.",
                Some(ME),
            ),
            (
                "arena: failed to open texture source '/work/assets/none.png': No such file or \
                 directory (os error 2)",
                None,
            ),
            ("arena: '/work/assets/worse-bad.png': unreadable", None),
        ] {
            assert_eq!(asset_author(&sources, error), author, "{error}");
        }
        // Though this task wrote in the file, and in the area, too.
        tree.write(LAMPS, "");
        let now = || Standing {
            others: vec![lamps()],
            ..shared.clone()
        };
        let cook = |_: &Path| Err(CookFailed::Broken("Texture 'tex': no picture".into()));
        let both = routing(&BTreeSet::from([LAMPS.to_string()]), &[], &[]);
        let (verdict, _) = verify(&at, both, &now, &cook);
        assert!(matches!(verdict, Verdict::Theirs { .. }), "{verdict:?}");
        let cook = |_: &Path| Err(CookFailed::Broken(PNG.into()));
        let both = routing(&BTreeSet::from([LAMPS.to_string()]), &[], &[]);
        let (verdict, _) = verify(&at, both, &|| sources.clone(), &cook);
        assert!(matches!(verdict, Verdict::Theirs { .. }), "{verdict:?}");
        let quoted = "Shader 'market.neon': compiling 'f':\nneon.hlsl:3:1: error: lamps.x";
        assert_eq!(named(quoted), None, "a shader's own line names no id");
    }

    // Two of the same problem where one was before: one is new.
    #[test]
    fn old_problems_are_counted_off_one_by_one() {
        let found = [problem(None, 0, "twice"), problem(None, 0, "twice")];
        let before = [problem(None, 0, "twice")];
        let routed = route(&found, &routing(&market(), &before, &[]));
        assert_eq!(routed.noted.len(), 1);
        assert_eq!(routed.mine.len(), 1);
    }

    #[test]
    fn the_check_names_each_problem_by_its_file_and_takes_any_id() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\",\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        let checked = check(&layout(tree.path()));
        assert_eq!((checked.files, checked.problems), (2, Vec::new()));
        assert_eq!(
            checked.used,
            BTreeSet::from(["app.jsonl".to_string(), INDEX.to_string()])
        );
        // An id that does not start with its area's name is only unadvised.
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"stall\",\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        assert_eq!(check(&layout(tree.path())).problems, Vec::new());
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"NotARealAssetType\",{}]\n",
        );
        let checked = check(&layout(tree.path()));
        assert!(!checked.problems.is_empty());
        for p in &checked.problems {
            assert_eq!(
                p.file.as_deref(),
                Some("assets/areas/market/market.jsonl"),
                "{p:?}"
            );
            assert_eq!(p.line, Some(1), "{p:?}");
        }
    }

    // A shader's error says where it is under its first line, and what the
    // cook printed before its error is left out.
    #[test]
    fn a_cooks_error_is_kept_whole() {
        let stderr = "Building app.jsonl\nError: not this\nFailed after 1ms\n\
                      Error: Shader 'market.neon': compiling 'f':\n\
                      assets/areas/market/neon.hlsl:3:12: error: undeclared 'glow'\n    glow;\n";
        assert_eq!(
            reason(stderr).unwrap(),
            "Shader 'market.neon': compiling 'f':\n\
             assets/areas/market/neon.hlsl:3:12: error: undeclared 'glow'\n    glow;"
        );
        assert_eq!(reason("Failed after 1ms\nan Error: inside a line\n"), None);
    }

    #[test]
    fn a_long_error_ends_at_a_line_and_says_so() {
        let long = format!("Error: first\n{}", "a line\n".repeat(REASON));
        let kept = reason(&long).unwrap();
        assert!(kept.starts_with("first\na line\n"));
        assert!(kept.ends_with("\na line\n(the rest is left out)"));
        assert!(kept.len() < REASON + 50);
        let one = reason(&format!("Error: {}", "x".repeat(2 * REASON))).unwrap();
        assert!(one.starts_with("xxx") && one.len() < REASON + 50);
    }

    #[test]
    fn the_cook_runs_only_once_nothing_is_left_to_fix() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\",\"mesh\":\"cone\"}]\n",
        );
        let cooked = Cell::new(0);
        let cook = |_: &Path| {
            cooked.set(cooked.get() + 1);
            Ok(())
        };
        let (verdict, _) = judge(&tree, &market(), &[], &[], &cook);
        assert!(
            matches!(verdict, Verdict::Fix(ref p) if p.contains("cone")),
            "{verdict:?}"
        );
        assert_eq!(cooked.get(), 0);
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\",\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        assert_eq!(
            judge(&tree, &market(), &[], &[], &cook),
            (Verdict::Clean, Routed::default())
        );
        assert_eq!(cooked.get(), 1);
        let failing = |_: &Path| Err(CookFailed::Broken("no texture".to_string()));
        assert_eq!(
            judge(&tree, &market(), &[], &[], &failing).0,
            Verdict::Fix("The cook failed: no texture".to_string())
        );
        let ended = |_: &Path| Err(CookFailed::Ended("arena: it took longer".to_string()));
        assert_eq!(
            judge(&tree, &market(), &[], &[], &ended).0,
            Verdict::Fail("the cook was ended: arena: it took longer".to_string())
        );
    }

    // A cook error in a line of a file that changed past the server's writes,
    // which no task wrote, is no one's: a command's, another task's or the
    // user's. The run is not sent to fix it, and the prompt shows it.
    #[test]
    fn a_cook_error_in_a_file_no_task_can_be_shown_to_have_changed_is_no_ones() {
        const MINE: &str = "assets/scenes/mine.jsonl";
        let tree = TempTree::new();
        tree.write(
            "app.jsonl",
            format!("{APP}[\"Include\",{{\"path\":\"{MINE}\"}}]\n"),
        );
        tree.write(
            MINE,
            "[\"Texture\",{\"$id\":\"tex\",\"source\":\"assets/none.png\"}]\n",
        );
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\",\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        let cook = |_: &Path| Err(CookFailed::Broken("Texture 'tex': no picture".into()));
        let wrote = BTreeSet::new();
        let now = || standing(tree.path(), &wrote, &[]);
        let changed = Routing {
            changed: BTreeSet::from([MINE.to_string()]),
            ..routing(&wrote, &[], &[])
        };
        let (verdict, routed) = verify(&layout(tree.path()), changed, &now, &cook);
        assert_eq!(verdict, Verdict::Clean);
        let shown = routed.elsewhere();
        assert!(
            shown
                .iter()
                .any(|p| format!("{p:?}").contains("no picture")),
            "{shown:?}"
        );
        let (verdict, _) = verify(&layout(tree.path()), routing(&wrote, &[], &[]), &now, &cook);
        assert!(matches!(verdict, Verdict::Fix(_)), "{verdict:?}");
    }

    // A source file the run wrote that does not cook is its own to fix, though
    // the line naming it is in a file that changed past the server's writes.
    #[test]
    fn a_source_file_the_run_wrote_is_its_whoever_changed_the_line_naming_it() {
        const MINE: &str = "assets/scenes/mine.jsonl";
        const PICTURE: &str = "assets/bad.png";
        let tree = TempTree::new();
        tree.write(
            "app.jsonl",
            format!("{APP}[\"Include\",{{\"path\":\"{MINE}\"}}]\n"),
        );
        tree.write(
            MINE,
            format!("[\"Texture\",{{\"$id\":\"tex\",\"source\":\"{PICTURE}\"}}]\n"),
        );
        tree.write(PICTURE, "no picture\n");
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\",\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        let error = format!("arena: '{}/{PICTURE}': failed to read PNG info", "/work");
        let cook = |_: &Path| Err(CookFailed::Broken(error.clone()));
        let wrote = BTreeSet::from([PICTURE.to_string()]);
        let now = || standing(tree.path(), &wrote, &[]);
        let (verdict, _) = verify(&layout(tree.path()), routing(&wrote, &[], &[]), &now, &cook);
        assert!(matches!(verdict, Verdict::Fix(_)), "{verdict:?}");
        let changed = Routing {
            changed: BTreeSet::from([MINE.to_string()]),
            ..routing(&wrote, &[], &[])
        };
        let (verdict, _) = verify(&layout(tree.path()), changed, &now, &cook);
        assert!(matches!(verdict, Verdict::Fix(_)), "{verdict:?}");
    }

    // A problem the user leaves in a file the run did not write is noted, and
    // the run is not sent to fix it; nothing cooks while it is there.
    #[test]
    fn a_problem_the_run_did_not_make_is_noted_and_not_cooked_over() {
        let tree = TempTree::new();
        let app = format!("{APP}[\"Include\",{{\"path\":\"assets/scenes/mine.jsonl\"}}]\n");
        tree.write("app.jsonl", app);
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\",\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        tree.write(
            "assets/scenes/mine.jsonl",
            "[\"Prop\",{\"mesh\":\"cone\"}]\n",
        );
        let cook =
            |_: &Path| -> Result<(), CookFailed> { panic!("nothing cooks over a broken project") };
        let (verdict, routed) = judge(&tree, &market(), &[], &[], &cook);
        assert_eq!(verdict, Verdict::Clean);
        assert_eq!(routed.appeared.len(), 1, "{routed:?}");
        let shown = listed(&routed.appeared);
        assert!(
            shown[0].starts_with("assets/scenes/mine.jsonl:1: "),
            "{shown:?}"
        );
    }

    // The areas of an application that is gone, one of which declared what the
    // other reads, are named in one line and cooked past, until a task writes
    // in one.
    #[test]
    fn files_no_application_uses_are_named_and_keep_nothing_from_cooking() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write(INDEX, "");
        tree.write(
            "assets/areas/car/car.jsonl",
            "[\"Variables\",{\"$id\":\"car.vars\",\"vars\":[{\"name\":\"phase\",\"value\":{\"float\":0.0}}]}]\n",
        );
        let coin = "[\"Behavior\",{\"do\":[{\"if\":{\"cond\":{\"eq\":[{\"var\":\"phase\"},{\"float\":0.0}]}}}]}]\n";
        tree.write("assets/areas/coins/coins.jsonl", coin);
        tree.write(
            "assets/areas/coins/spare.jsonl",
            "[\"Prop\",{\"$id\":\"stray\"}]\n",
        );
        let before = check(&layout(tree.path())).known().problems;
        assert!(!before.is_empty());
        let cooked = Cell::new(0);
        let cook = |_: &Path| {
            cooked.set(cooked.get() + 1);
            Ok(())
        };
        let (verdict, routed) = judge(&tree, &market(), &before, &[], &cook);
        assert_eq!(verdict, Verdict::Clean);
        assert_eq!(cooked.get(), 1);
        let left = Routed {
            unused: vec![
                "assets/areas/car".to_string(),
                "assets/areas/coins".to_string(),
            ],
            ..Routed::default()
        };
        assert_eq!(routed, left);
        // Written in, its problems count again, an old one in a line the task
        // wrote too, and keep the application from cooking.
        let coins = "assets/areas/coins/coins.jsonl".to_string();
        let wrote = BTreeSet::from([coins.clone()]);
        let (verdict, routed) = judge(&tree, &wrote, &before, &[], &cook);
        assert!(matches!(verdict, Verdict::Fix(_)), "{routed:?}");
        assert_eq!((routed.mine.len(), cooked.get()), (1, 1), "{routed:?}");
        tree.write(&coins, format!("{coin}[\"NoSuchType\",{{}}]\n"));
        let (verdict, routed) = judge(&tree, &wrote, &before, &[], &cook);
        assert!(matches!(verdict, Verdict::Fix(_)), "{routed:?}");
        assert_eq!(cooked.get(), 1);
        // Written by another running task, it is that one's to include.
        let other = Other {
            files: wrote,
            ..lamps()
        };
        let (verdict, routed) = judge(&tree, &market(), &before, &[other], &cook);
        assert_eq!(verdict, Verdict::Clean, "{routed:?}");
        assert_eq!(routed.unused, ["assets/areas/car"]);
    }

    // Whether the task's change is in the application's file or in one it
    // includes, the file it takes out is told, and its own is not.
    #[test]
    fn a_file_the_task_took_out_of_the_application_is_told() {
        let tree = TempTree::new();
        let stalls = "assets/areas/market/stalls.jsonl";
        let lamps_file = "assets/areas/lamps/lamps.jsonl";
        let include = |path: &str| format!("[\"Include\",{{\"path\":\"{path}\"}}]\n");
        let prop = |id: &str| {
            format!("[\"Prop\",{{\"$id\":\"{id}\",\"mesh\":\"cube\",\"material\":\"warm\"}}]\n")
        };
        tree.write("app.jsonl", format!("{APP}{}", include(lamps_file)));
        tree.write(INDEX, include(stalls));
        tree.write(stalls, prop("market.stall"));
        tree.write(lamps_file, prop("lamps.post"));
        let before = check(&layout(tree.path())).known();
        let wrote = |files: &[&str]| Routing {
            wrote: files.iter().map(ToString::to_string).collect(),
            before: before.clone(),
            ..Routing::default()
        };
        let alone = Standing::default;
        let cook = |_: &Path| Ok(());
        tree.write(INDEX, "");
        let (verdict, routed) = verify(&layout(tree.path()), wrote(&[INDEX]), &alone, &cook);
        assert_eq!(verdict, Verdict::Clean, "{routed:?}");
        assert_eq!(routed.dropped, [stalls]);
        let (_, routed) = verify(&layout(tree.path()), wrote(&[INDEX, stalls]), &alone, &cook);
        assert_eq!(routed.dropped, [""; 0], "its own");
        tree.write(INDEX, include(stalls));
        tree.write("app.jsonl", APP);
        let (_, routed) = verify(&layout(tree.path()), wrote(&["app.jsonl"]), &alone, &cook);
        assert_eq!(routed.dropped, [lamps_file]);
        let others = || Standing {
            others: vec![lamps()],
            ..Standing::default()
        };
        let app = wrote(&["app.jsonl"]);
        let (_, routed) = verify(&layout(tree.path()), app, &others, &cook);
        assert_eq!(routed.dropped, [""; 0], "the running task's to include");
    }

    // What an earlier task of the prompt left out of the application is still
    // the prompt's, so a later task that breaks it hears of it.
    #[test]
    fn a_problem_in_an_unused_file_an_earlier_task_wrote_is_noted() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write(INDEX, "");
        let extra = "assets/areas/market/extra.jsonl";
        tree.write(extra, "[\"Prop\",{\"mesh\":\"cone\"}]\n");
        let routing = Routing {
            wrote: BTreeSet::from(["app.jsonl".to_string()]),
            earlier: BTreeSet::from([extra.to_string()]),
            ..Routing::default()
        };
        let cook = |_: &Path| -> Result<(), CookFailed> { panic!("a problem is left") };
        let (_, routed) = verify(&layout(tree.path()), routing, &Standing::default, &cook);
        assert_eq!(routed.appeared.len(), 1, "{routed:?}");
    }

    // A file in an area is its maker's to include, and names the applications it
    // may go in; one that was there before the prompt is no task's.
    #[test]
    fn an_area_no_application_includes_goes_back_to_the_task_that_made_it() {
        let tree = TempTree::new();
        tree.write("app.jsonl", "[\"AppConfig\",{\"name\":\"arena\"}]\n");
        tree.write("garden.jsonl", "[\"AppConfig\",{\"name\":\"garden\"}]\n");
        tree.write(INDEX, "[\"Material\",{\"$id\":\"market.warm\"}]\n");
        let at = layout(tree.path());
        let left_out = |maker: Option<&str>, others: &[Other], wrote: &BTreeSet<String>| {
            let mut routing = routing(wrote, &[], others);
            let made = maker.map(|maker| (INDEX.to_string(), maker.to_string()));
            routing.standing.made = made.into_iter().collect();
            listed(&check(&at).routed(&routing).mine)
        };
        let mine = left_out(Some(ME), &[], &market());
        assert_eq!(mine.len(), 1, "{mine:?}");
        assert!(mine[0].starts_with(&format!("{INDEX}: no application includes")));
        assert!(mine[0].contains("(app.jsonl or garden.jsonl)"), "{mine:?}");
        assert!(left_out(None, &[], &market()).is_empty());
        // Another's is that one's while it runs, and then the next to write
        // there.
        assert!(left_out(Some("7.2"), &[lamps()], &market()).is_empty());
        assert_eq!(left_out(Some("7.2"), &[], &market()).len(), 1);
        assert!(left_out(Some("7.2"), &[], &BTreeSet::new()).is_empty());
        // One a done task made was included then: the task that is checked may
        // have taken it out.
        let mut after = routing(&BTreeSet::new(), &[], &[]);
        after.standing.made = BTreeMap::from([(INDEX.to_string(), "7.2".to_string())]);
        assert!(check(&at).routed(&after).dropped.is_empty());
        after.done = BTreeSet::from(["7.2".to_string()]);
        assert_eq!(check(&at).routed(&after).dropped, [INDEX]);
        // An `Include` of another's that names nothing yet hides none of it, but
        // a line that does not parse may be the one that includes it.
        let app = "[\"AppConfig\",{\"name\":\"arena\"}]\n";
        tree.write(
            "app.jsonl",
            format!("{app}[\"Include\",{{\"path\":\"{LAMPS}\"}}]\n"),
        );
        assert_eq!(left_out(Some(ME), &[], &market()).len(), 1);
        tree.write("app.jsonl", format!("{app}[\"Include\"\n"));
        assert!(left_out(Some(ME), &[], &market()).is_empty());
        tree.write(
            "app.jsonl",
            format!("{app}[\"Include\",{{\"path\":\"{INDEX}\"}}]\n"),
        );
        assert!(left_out(Some(ME), &[], &market()).is_empty());
    }

    // Lines that are no entry are each a problem where they are, in the file
    // they are in, not in the line that includes it.
    #[test]
    fn each_line_that_does_not_parse_is_a_problem_of_its_own() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write(
            INDEX,
            "[\"Material\"\n[\"Material\",{\"$id\":\"market.a\"}]\n7\n",
        );
        let places = || -> Vec<(Option<String>, Option<usize>)> {
            let found = check(&layout(tree.path())).problems.into_iter();
            found.map(|p| (p.file, p.line)).collect()
        };
        let index = |line| (Some(INDEX.to_string()), Some(line));
        assert_eq!(places(), [index(1), index(3)]);
        tree.write("app.jsonl", format!("{APP}nothing\n"));
        assert!(places().contains(&(Some("app.jsonl".to_string()), Some(5))));
    }

    // A check that read a file as it changed is made again.
    #[test]
    fn a_check_is_made_again_while_what_it_reads_changes() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        let asked = Cell::new(0);
        let settles = |after: u32| {
            asked.set(0);
            let now = || {
                asked.set(asked.get() + 1);
                asked.get().min(after)
            };
            settled(&layout(tree.path()), now).1
        };
        assert_eq!((settles(1), asked.get()), (1, 2));
        assert_eq!((settles(3), asked.get()), (3, 4));
        settles(u32::MAX);
        assert_eq!(asked.get() as usize, TRIES + 1);
    }

    // A `cn` that cooks forever and starts a ticker of its own, which counts
    // into `tick` in the tree for as long as it lives.
    #[cfg(unix)]
    fn endless(tree: &TempTree) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;
        tree.write("app.jsonl", APP);
        tree.write(
            "cn",
            format!(
                "#!/bin/sh\n(i=0; while :; do i=$((i+1)); echo $i > '{}'; sleep 0.02; done) &\n\
                 wait\n",
                tree.join("tick").display()
            ),
        );
        let cn = tree.join("cn");
        std::fs::set_permissions(&cn, std::fs::Permissions::from_mode(0o755)).unwrap();
        cn
    }

    // Whether what the `endless` cook started has stopped counting, judged by
    // its count, not by whether its process is gone, which waits on whoever
    // adopted it to reap it.
    #[cfg(unix)]
    fn stopped_ticking(tree: &TempTree) -> bool {
        let tick = || std::fs::read_to_string(tree.join("tick")).unwrap_or_default();
        let first = tick();
        std::thread::sleep(Duration::from_millis(300));
        tree.join("tick").exists() && tick() == first
    }

    #[cfg(unix)]
    #[test]
    fn a_cook_is_ended_with_what_it_started_when_the_run_stops() {
        let tree = TempTree::new();
        let cn = endless(&tree);
        let stop = AtomicBool::new(false);
        let started = Instant::now();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !tree.join("tick").exists() {
                    std::thread::sleep(Duration::from_millis(20));
                }
                stop.store(true, Ordering::Relaxed);
            });
            let failed = cook(&cn, tree.path(), &stop, &Cooking::default()).unwrap_err();
            assert!(
                matches!(&failed, CookFailed::Ended(why) if why.ends_with("it was stopped")),
                "{failed:?}"
            );
        });
        assert!(started.elapsed() < Duration::from_secs(10));
        assert!(
            stopped_ticking(&tree),
            "what the cook started was ended with it"
        );
    }

    #[cfg(unix)]
    #[test]
    fn the_server_ending_ends_the_cook_and_what_it_started() {
        let tree = TempTree::new();
        let cn = endless(&tree);
        let (stop, cooking) = (AtomicBool::new(false), Cooking::default());
        std::thread::scope(|scope| {
            let cooked = scope.spawn(|| cook(&cn, tree.path(), &stop, &cooking));
            while std::fs::read_to_string(tree.join("tick")).is_err() {
                std::thread::sleep(Duration::from_millis(20));
            }
            cooking.end();
            assert!(cooked.join().unwrap().is_err());
        });
        assert!(
            stopped_ticking(&tree),
            "what the cook started was ended with it"
        );
    }

    // A cook reads its stdin closing as the server being gone.
    #[cfg(unix)]
    #[test]
    fn a_cook_keeps_its_stdin_open_until_it_is_done() {
        use std::os::unix::fs::PermissionsExt;
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        // It fails if its stdin ends while it works.
        tree.write(
            "cn",
            "#!/bin/sh\nexec 3<&0\n(cat <&3; touch closed) &\nsleep 0.3\n\
             kill $! 2>/dev/null\nwait\ntest ! -e closed\n",
        );
        let cn = tree.join("cn");
        std::fs::set_permissions(&cn, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cooked = cook(
            &cn,
            tree.path(),
            &AtomicBool::new(false),
            &Cooking::default(),
        );
        assert!(cooked.is_ok(), "{cooked:?}");
    }

    #[test]
    fn a_problem_that_was_there_before_is_noted_and_not_cooked_over() {
        let tree = TempTree::new();
        tree.write(
            "app.jsonl",
            format!("{APP}[\"Prop\",{{\"mesh\":\"cone\"}}]\n"),
        );
        tree.write("assets/areas/market/market.jsonl", "");
        let before = check(&layout(tree.path())).known().problems;
        assert!(!before.is_empty());
        let cook =
            |_: &Path| -> Result<(), CookFailed> { panic!("nothing cooks over a broken project") };
        let (verdict, routed) = judge(&tree, &market(), &before, &[], &cook);
        assert_eq!(verdict, Verdict::Clean);
        assert_eq!(routed.noted.len(), before.len());
    }
}
