//! What a server that stopped left of a prompt's tasks, put back in two
//! steps. The plan reads the project once and decides, writing nothing,
//! whether each open task is put back or stays; then the plan is carried out.
//!
//! A task is put back only when all of it is known: when the prompt last
//! ran, where the application is, that nothing the task touched changed
//! since, and that all there is to take away was made for the task. In any
//! doubt the whole task stays, and none of it goes to the prompt's undo.

use std::collections::BTreeSet;

use super::area;
use super::generated::Generated;
use super::history::History;
use super::journal::{
    AHEAD_NS, Journal, MAYBE_ALIVE_NS, Open, PUT_OFF_TRIES, Snapshot, TaskRecord,
};
use super::prompt::{CUT_SHORT, RunView};
use super::run::{FileChange, Run, State, TaskView};
use super::runner::{Ended, Kept};
use super::scope::Scope;
use crate::authoring::named;
use crate::project::Layout;

/// Put back the tasks a server that stopped left open in the project at `at`,
/// as a failed task is put back: what was written for each and what its agent
/// was let write goes, its new areas and their lines in the application's file
/// with them, and each prompt's record and kept view say so, so the prompt's
/// undo finds every file as its record left it. A prompt that said it ran
/// moments before `now` is left for a later call, as its server may be running
/// yet, and so is one whose project cannot be read. No prompt may be running in
/// the project. Returns how long a prompt's tasks still wait to be put back, if
/// any do.
pub(super) fn recover(
    at: &Layout,
    journal: &Journal,
    history: &History,
    now: u128,
) -> Option<Wait> {
    let mut waits = None;
    for id in journal.interrupted() {
        let view = history.find(&id);
        let app = view.as_ref().and_then(|view| view.app.clone());
        let opens = journal.opened(&id);
        // An application the prompt's tasks began with is still one when its
        // `AppConfig` line does not read, or its file is gone.
        let begun = opens
            .iter()
            .flat_map(|open| open.before.keys())
            .filter(|path| !path.contains('/'))
            .cloned();
        let halted = Halted {
            journal,
            scope: Scope::of(at.clone()).with_apps(begun.chain(app.clone())),
            id: &id,
            app: app.as_deref(),
        };
        match halted.plan(opens, now) {
            Plan::Wait(wait) => waits = waits.max(Some(wait)),
            Plan::PutOff(opens, why) => {
                tracing::warn!(
                    "what a prompt the server stopped under left could not be read: {why}"
                );
                // With no count of the tries kept, waiting could go on for
                // good: the tasks stay as they are instead.
                match journal.put_off_from(&id, now) {
                    Ok(()) => waits = Some(Wait::Minute),
                    Err(_) => halted.carry_out(unread(opens, &why), view, history),
                }
            }
            Plan::Settle(tasks) => halted.carry_out(tasks, view, history),
        }
    }
    waits
}

/// How long a prompt's tasks wait to be put back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Wait {
    /// Its server may be running yet: a few seconds.
    Moment,
    /// Its project could not be read, and is read again in about a minute.
    Minute,
}

// Every one of `opens` staying as it is, as the project could not be read
// for `why`.
fn unread(opens: Vec<Open>, why: &str) -> Vec<(Open, Decision)> {
    let stay = || Decision::Stay(format!("the project could not be read: {why}"));
    opens.into_iter().map(|open| (open, stay())).collect()
}

// What is to be done about a prompt a server stopped under.
enum Plan {
    // Nothing yet: it may be running, or was put off a while ago.
    Wait(Wait),
    // Its project could not be read, for the reason given, so its open tasks
    // are tried again after a while.
    PutOff(Vec<Open>, String),
    // What becomes of each of its open tasks, the last begun first.
    Settle(Vec<(Open, Decision)>),
}

// What becomes of one open task.
#[derive(Debug)]
enum Decision {
    PutBack(Back),
    // It stays as it is, and why.
    Stay(String),
}

// What putting a task back takes.
#[derive(Debug)]
struct Back {
    // What it changed, as far as it is the task's.
    record: TaskRecord,
    files: Vec<FileChange>,
    // The areas made for it.
    made: Vec<String>,
    // Whether its agent was let write the application's file itself.
    wrote_app: bool,
}

// What is read, once, of a prompt and its project to decide from.
struct Seen {
    // When the prompt last said it ran, when that can be read.
    stamp: Option<u128>,
    // The project as it is.
    after: Snapshot,
    // The application's file, when one is found.
    app: Option<String>,
    // The project's files that changed after the prompt last ran.
    changed: BTreeSet<String>,
    // What each open task's agent was let write, in the tasks' order.
    let_written: Vec<BTreeSet<String>>,
    // What the prompt's other tasks changed as they ended while each open
    // task ran, in the tasks' order.
    beside: Vec<BTreeSet<String>>,
}

// A prompt a server stopped under, and its project.
struct Halted<'a> {
    journal: &'a Journal,
    scope: Scope,
    id: &'a str,
    // The file of the application the prompt is about, when it names one.
    app: Option<&'a str>,
}

impl Halted<'_> {
    // Read the prompt's project, once, and decide what becomes of each of its
    // open tasks `opens`. Nothing in the project is written.
    fn plan(&self, opens: Vec<Open>, now: u128) -> Plan {
        let (journal, folder) = (self.journal, self.scope.layout().root());
        // A stamp well past now was noted before the clock was set back:
        // when the server stopped is then not known.
        let stamp = journal
            .last_alive(self.id)
            .filter(|at| *at <= now + AHEAD_NS);
        if stamp.is_some_and(|at| now < at + MAYBE_ALIVE_NS) {
            return Plan::Wait(Wait::Moment);
        }
        if journal.put_off(self.id, now) {
            return Plan::Wait(Wait::Minute);
        }
        let decisions = match journal.snapshot(&self.scope) {
            Ok(after) => {
                let changed = stamp.map_or_else(Vec::new, |at| {
                    Journal::later(at, after.keys().map(String::as_str), folder)
                });
                let seen = Seen {
                    stamp,
                    app: area::application(folder, self.app)
                        .ok()
                        .map(|app| named(folder, &app.path)),
                    changed: changed.into_iter().collect(),
                    let_written: opens
                        .iter()
                        .map(|open| journal.let_written(&open.task))
                        .collect(),
                    beside: opens
                        .iter()
                        .map(|open| journal.changed_beside(&open.task))
                        .collect(),
                    after,
                };
                decide(&opens, &seen, &self.scope)
            }
            Err(e) if journal.put_offs(self.id) + 1 < PUT_OFF_TRIES => {
                return Plan::PutOff(opens, e.to_string());
            }
            // A project that stays unreadable holds no later prompt up.
            Err(e) => return Plan::Settle(unread(opens, &e.to_string())),
        };
        Plan::Settle(opens.into_iter().zip(decisions).collect())
    }

    // Carry out what was decided for each task, the last begun first, and
    // keep the prompt as it then is.
    fn carry_out(&self, tasks: Vec<(Open, Decision)>, view: Option<RunView>, history: &History) {
        let (journal, at) = (self.journal, self.scope.layout());
        let folder = at.root();
        let mut view = view;
        // What putting the tasks back has written so far.
        let mut written = BTreeSet::new();
        // Whether a task stays as it is.
        let mut stays = false;
        // Its application, and whether its file has not changed since the
        // prompt last ran, so half of it is the server's own doing.
        let started = journal.started(self.id).map(|new| {
            let changed =
                |at| !Journal::later(at, [new.file.as_str()].into_iter(), folder).is_empty();
            let since = journal.last_alive(self.id).is_none_or(changed);
            (new, !since)
        });
        let generated = Generated::of(folder);
        let befores: Vec<Snapshot> = tasks.iter().map(|(open, _)| open.before.clone()).collect();
        for (n, (open, decision)) in tasks.into_iter().enumerate() {
            let kept = Kept {
                at,
                app: self.app,
                journal,
                generated: &generated,
                prompt: self.id,
                live: befores[n + 1..].iter().collect(),
            };
            stays |= matches!(decision, Decision::Stay(_));
            let task = put_back_or_stay(&kept, &open, decision, &mut written);
            if let Some(view) = &mut view {
                match view.tasks.iter_mut().find(|t| t.id == task.id) {
                    Some(shown) => {
                        shown.state = State::Failed;
                        shown.error.clone_from(&task.error);
                        shown.files.clone_from(&task.files);
                        shown.claim.clone_from(&task.claim);
                        shown.rev += 1;
                    }
                    None => view.tasks.push(task),
                }
            }
            journal.shut(&open.task);
        }
        if let Err(e) = journal.keep(self.id, TaskRecord::default(), &[]) {
            tracing::warn!("the prompt's record could not be settled: {e}");
        }
        // The application started for the prompt goes when nothing of the
        // prompt is kept, as it does when a prompt ends so, unless a task
        // stays, whose files may be the application's.
        if let Some((new, untouched)) = started
            && !stays
            && !journal.has(self.id)
        {
            let gone = if untouched {
                new.take_away_partial(folder)
            } else {
                new.take_away(folder)
            };
            if let Err(e) = gone {
                tracing::warn!("the unused application could not be taken away: {e}");
            }
        }
        journal.over(self.id);
        let Some(mut view) = view else {
            return;
        };
        view.files.clear();
        for file in view.tasks.iter().flat_map(|t| &t.files) {
            if !view.files.iter().any(|f| f.path == file.path) {
                view.files.push(file.clone());
            }
        }
        view.undoable = journal.has(self.id);
        view.rev += 1;
        if let Err(e) = history.save(&view, folder) {
            tracing::warn!("the prompt could not be kept: {e}");
        }
    }
}

// Decide, from what was `seen`, what becomes of each of `opens`, a prompt's
// open tasks, the last begun first. A task that stays holds its files for
// the prompt's other tasks, begun before it or after, which stay too when
// they share one.
fn decide(opens: &[Open], seen: &Seen, scope: &Scope) -> Vec<Decision> {
    // The files that are not a task's to write back.
    let mut held = seen.changed.clone();
    let mut decisions: Vec<Option<Decision>> = opens.iter().map(|_| None).collect();
    // A task that stays may hold a file of one decided before it, so each
    // one still to be put back is decided again until no more stay.
    for _ in 0..=opens.len() {
        let stayed = held.len();
        for (n, decision) in decisions.iter_mut().enumerate() {
            if !matches!(decision, Some(Decision::Stay(_))) {
                *decision = Some(decide_one(opens, n, seen, scope, &mut held));
            }
        }
        if held.len() == stayed {
            break;
        }
    }
    decisions.into_iter().flatten().collect()
}

// Decide what becomes of the task at `n` of `opens`, adding what it holds,
// when it stays, to `held`, the files that are not a task's to write back.
fn decide_one(
    opens: &[Open],
    n: usize,
    seen: &Seen,
    scope: &Scope,
    held: &mut BTreeSet<String>,
) -> Decision {
    let at = scope.layout();
    let (open, let_written, beside) = (&opens[n], &seen.let_written[n], &seen.beside[n]);
    // Made for the task for sure: the grant said it wrote the index, and
    // the index was not there before the task.
    let sure = |name: &&String| {
        let index = area::index_of(at, name);
        open.wrote.contains(&index) && !open.before.contains_key(&index)
    };
    let made: Vec<String> = open.made.iter().filter(sure).cloned().collect();
    // Named by the task, there now and not before it, and not known to
    // be made for it: the grant may have made it, or someone else.
    let unsure = open.made.iter().find(|name| {
        let within = format!("{}/", area::folder_of(at, name));
        let there = |files: &Snapshot| files.keys().any(|path| path.starts_with(&within));
        !sure(name) && there(&seen.after) && !there(&open.before)
    });
    let index: Vec<String> = made.iter().map(|name| area::index_of(at, name)).collect();
    let joined = seen.app.clone().filter(|_| !made.is_empty());
    let theirs = |path: &str| {
        let_written.contains(path)
            || open.wrote.iter().any(|wrote| wrote == path)
            || index.iter().any(|index| index == path)
            || joined.as_deref() == Some(path)
    };
    let (record, recorded) = Journal::task(&open.before, &seen.after, &open.folders, theirs, scope);
    let touched: Vec<&str> = record.paths().filter(|path| held.contains(*path)).collect();
    // The application's file is known when it is the one the task began
    // with or wrote: another that took its place is not the task's.
    let app = seen.app.as_ref().filter(|app| {
        open.before.contains_key(*app) || let_written.contains(*app) || open.wrote.contains(*app)
    });
    let stays = if seen.stamp.is_none() {
        Some("when the server stopped is not known".to_string())
    } else if app.is_none() {
        Some("the application's file was not found".to_string())
    } else if let Some(name) = unsure {
        Some(format!(
            "whether the area {name} was made for it is not known"
        ))
    } else if !touched.is_empty() {
        Some(format!("these changed since: {}", touched.join(", ")))
    } else {
        // What a task that ended meanwhile changed is no longer as this
        // one found it, so it cannot go back to that. The application's
        // file is no such file for a task that only joined areas to it:
        // its lines come out, and the rest stays as it is.
        let joins = joined.as_deref().filter(|app| !let_written.contains(*app));
        let shared: Vec<&str> = record
            .paths()
            .filter(|path| beside.contains(*path) && joins != Some(*path))
            .collect();
        (!shared.is_empty()).then(|| {
            format!(
                "another task changed these while it ran: {}",
                shared.join(", ")
            )
        })
    };
    match stays {
        Some(why) => {
            held.extend(record.paths().map(str::to_string));
            held.extend(open.made.iter().map(|name| area::index_of(at, name)));
            // An area it names may have joined the application's file,
            // whether or not it is known to be the task's.
            if !open.made.is_empty() {
                held.extend(seen.app.clone());
            }
            Decision::Stay(why)
        }
        None => Decision::PutBack(Back {
            wrote_app: seen
                .app
                .as_ref()
                .is_some_and(|app| let_written.contains(app)),
            record: record.since(open.since),
            files: recorded.agent,
            made,
        }),
    }
}

// Do what was decided for the task `open` describes, and return the task as
// the page then shows it. `written` is what putting earlier ones back wrote,
// which this adds to.
fn put_back_or_stay(
    kept: &Kept<'_>,
    open: &Open,
    decision: Decision,
    written: &mut BTreeSet<String>,
) -> TaskView {
    let mut run = Run::new(open.task.clone(), open.title.clone(), 0);
    let back = match decision {
        Decision::PutBack(back) => back,
        Decision::Stay(why) => {
            run.claimed(open.claim.clone(), open.wrote.clone(), &[]);
            run.exited(CUT_SHORT.to_string());
            run.finish(Vec::new(), &[]);
            run.put_back(Some(why));
            return run.view().clone();
        }
    };
    run.claimed(open.claim.clone(), open.wrote.clone(), &back.made);
    run.exited(CUT_SHORT.to_string());
    run.finish(back.files, &[]);
    // A file an earlier put-back wrote is as that left it, not as it was
    // read: it is noted again, and no other, so a file someone changed
    // meanwhile still reads as changed.
    let mut record = back.record;
    for path in written.iter() {
        let taken = record.take(path);
        if taken.is_empty() {
            continue;
        }
        match kept.journal.noted_now(taken, kept.at.root()) {
            Ok(noted) => record.join(noted),
            Err(e) => {
                run.put_back(Some(format!("a file could not be read: {e}")));
                return run.view().clone();
            }
        }
    }
    if record.is_empty() {
        return run.view().clone();
    }
    written.extend(record.paths().map(str::to_string));
    let above = area::folders_since(kept.at, &open.folders);
    let ended = Ended::Halted {
        wrote_app: back.wrote_app,
    };
    let put = kept.put_back(record, &mut run, false, &above, ended);
    if let Some((why, names)) = put.stayed {
        let left: Vec<String> = names
            .iter()
            .map(|name| area::index_of(kept.at, name))
            .collect();
        run.left_behind(&format!("{why}: {}", left.join(", ")));
    }
    run.view().clone()
}

#[cfg(test)]
#[cfg(unix)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::agent::claim::{Ask, Claim, Claims};
    use crate::api::agent::journal::{self, UndoError};
    use crate::api::agent::plan::Task;
    use crate::api::agent::prompt::Prompt;
    use crate::api::agent::scope::tests::scope;
    use crate::api::console::apps::taken;

    const APP: &str = "[\"AppConfig\",{\"name\":\"arena\"}]\n";

    fn index_of(name: &str) -> String {
        format!("assets/areas/{name}/{name}.jsonl")
    }

    fn paths(files: &[FileChange]) -> Vec<String> {
        files.iter().map(|file| file.path.clone()).collect()
    }

    fn states(view: &RunView) -> Vec<State> {
        view.tasks.iter().map(|t| t.state).collect()
    }

    // A project whose prompt's first task named the application and is kept,
    // and whose later tasks, each a new area, had begun when the server
    // stopped: what recovering it has to work with.
    struct Stopped {
        project: TempTree,
        store: TempTree,
        folder: PathBuf,
        scope: Scope,
    }

    const NAMED: &str = "[\"AppConfig\",{\"name\":\"circuit\"}]\n";

    const MINE: &str = "[\"mine\"]\n";

    // Long enough after a prompt last ran that it is taken to have stopped.
    const LATER: Duration = Duration::from_secs(10);

    fn real_now() -> u128 {
        journal::nanos(std::time::SystemTime::now())
    }

    // Set when the file at `path` was last written to `at`.
    fn written_at(path: &Path, at: std::time::SystemTime) {
        let file = fs::File::options().write(true).open(path).unwrap();
        file.set_modified(at).unwrap();
    }

    impl Stopped {
        // The server stopped once the area `map` was made and the journal
        // told so: its index file and its line in the application's file
        // are there.
        fn after_the_grant() -> Self {
            Self::granted(&["map"], true)
        }

        // The server stopped while the area `map` was being made: it is
        // there, and its task holds nothing yet as far as the journal was
        // told.
        fn during_the_grant() -> Self {
            Self::granted(&["map"], false)
        }

        // The server stopped once each of `areas` was made for a task of its
        // own, the tasks running at once, the journal `told` what each holds
        // or not yet.
        fn granted(areas: &[&str], told: bool) -> Self {
            let project = TempTree::new();
            let store = TempTree::new();
            project.write("app.jsonl", APP);
            project.write("assets/notes.txt", "");
            let folder = project.path().canonicalize().unwrap();
            let scope = scope(&folder);
            let journal = Journal::at(store.join("journal"));
            let history = History::at(store.join("history"));
            let before = journal.snapshot(&scope).unwrap();
            fs::write(folder.join("app.jsonl"), NAMED).unwrap();
            let after = journal.snapshot(&scope).unwrap();
            journal
                .record("1", &before, &after, &BTreeSet::new(), |_| true, &scope)
                .unwrap();
            let mut prompt = Prompt::new("1".into(), String::new(), "a circuit".into(), 1);
            let task = |title: &str| Task {
                title: title.into(),
                ..Task::default()
            };
            let tasks = std::iter::once("Name the app").chain(areas.iter().copied());
            prompt.take_tasks(tasks.map(task).collect());
            history.save(&prompt.view(), project.path()).unwrap();
            let claims = Claims::default();
            for (n, area) in areas.iter().enumerate() {
                let id = format!("1.{}", n + 2);
                let (files, folders) = journal.noted(&scope).unwrap();
                let open = Open {
                    task: id.clone(),
                    title: (*area).into(),
                    since: n as u64 + 2,
                    before: files,
                    folders,
                    claim: Claim::default(),
                    wrote: Vec::new(),
                    made: vec![(*area).into()],
                };
                journal.alive("1");
                journal.open(&open).unwrap();
                let ask = Ask {
                    new_areas: vec![(*area).into()],
                    ..Ask::default()
                };
                let granted = claims.grant(None, &id, &ask, &scope).unwrap();
                if told {
                    let open = Open {
                        claim: granted.claim,
                        wrote: granted.wrote,
                        ..open
                    };
                    journal.open(&open).unwrap();
                }
                assert!(folder.join(area::index_of(scope.layout(), area)).exists());
            }
            let joined = fs::read_to_string(folder.join("app.jsonl")).unwrap() != NAMED;
            assert_eq!(joined, !areas.is_empty());
            Self {
                project,
                store,
                folder,
                scope,
            }
        }

        // The server stopped later, with the task's agent partway through
        // writing the area.
        fn midway() -> Self {
            let stopped = Self::granted(&["map"], true);
            for path in ["assets/areas/map/map.jsonl", "assets/areas/map/kit.jsonl"] {
                stopped.journal().let_write("1.2", path);
                fs::write(stopped.folder.join(path), "[]\n").unwrap();
            }
            stopped
        }

        fn journal(&self) -> Journal {
            Journal::at(self.store.join("journal"))
        }

        fn history(&self) -> History {
            History::at(self.store.join("history"))
        }

        // Recover the project as at `now`.
        fn recover_at(&self, now: u128) -> bool {
            self.wait_at(now).is_some()
        }

        // As `recover_at`, and how long the prompt then waits.
        fn wait_at(&self, now: u128) -> Option<Wait> {
            recover(self.scope.layout(), &self.journal(), &self.history(), now)
        }

        // Recover the project a while after its prompt last ran, and return
        // the prompt as it is then kept.
        fn recovered(&self) -> RunView {
            self.recover_at(real_now() + LATER.as_nanos());
            self.history().find("1").unwrap()
        }

        fn app(&self) -> String {
            fs::read_to_string(self.folder.join("app.jsonl")).unwrap()
        }

        fn has(&self, path: &str) -> bool {
            self.folder.join(path).exists()
        }
    }

    fn put_back(view: &RunView, task: usize) -> bool {
        let error = view.tasks[task].error.as_deref().unwrap();
        error.ends_with("; its changes were put back")
    }

    #[test]
    fn a_task_the_server_stopped_under_is_put_back_and_its_prompt_undoes() {
        for stopped in [Stopped::after_the_grant(), Stopped::midway()] {
            // One picture from before the task, and one from while it ran.
            let began = stopped.journal().began("1.2").unwrap();
            for at in [began - 1, began] {
                taken::keep(stopped.project.path(), "app.jsonl", at);
            }
            let view = stopped.recovered();
            assert_eq!(
                taken::all(stopped.project.path(), "app.jsonl"),
                [began - 1],
                "the card goes back too"
            );
            // The area is gone, its line with it, and what the finished task
            // did stays.
            assert_eq!(stopped.app(), NAMED);
            assert!(!stopped.has("assets/areas"));
            assert_eq!(states(&view), [State::Skipped, State::Failed]);
            assert!(put_back(&view, 1), "{:?}", view.tasks[1].error);
            assert!(view.tasks[1].files.is_empty());
            assert!(stopped.journal().interrupted().is_empty());
            // Recovering again changes nothing, and the prompt undoes.
            assert_eq!(stopped.recovered(), view);
            stopped.journal().undo("1", &stopped.folder).unwrap();
            assert_eq!(stopped.app(), APP);
        }
    }

    #[test]
    fn tasks_stopped_at_once_are_each_put_back() {
        // Putting the later one back writes the application's file, which
        // must not make the earlier one's line in it look like someone's edit.
        let stopped = Stopped::granted(&["map", "cars"], true);
        // The prompt last ran just long enough ago that a file written from
        // here on is taken for one changed since.
        let journal = stopped.journal();
        journal.alive_at("1", real_now() - journal::SINCE_ALIVE_NS);
        std::thread::sleep(Duration::from_millis(50));
        let view = stopped.recovered();
        assert_eq!(stopped.app(), NAMED);
        assert!(!stopped.has("assets/areas"));
        assert_eq!(
            states(&view),
            [State::Skipped, State::Failed, State::Failed]
        );
        assert!(put_back(&view, 1) && put_back(&view, 2), "{:?}", view.tasks);
        stopped.journal().undo("1", &stopped.folder).unwrap();
        assert_eq!(stopped.app(), APP);
    }

    #[test]
    fn what_the_user_saved_while_a_task_ran_is_not_put_back_with_it() {
        let stopped = Stopped::midway();
        // Both in what the task holds: a file in its area, and the
        // application's file, which the task's area joined.
        fs::write(stopped.folder.join("assets/areas/map/notes.jsonl"), MINE).unwrap();
        let app = stopped.app() + MINE;
        fs::write(stopped.folder.join("app.jsonl"), app).unwrap();
        let view = stopped.recovered();
        assert!(put_back(&view, 1), "{:?}", view.tasks[1].error);
        // Only the task's own line left the application's file.
        assert_eq!(stopped.app(), format!("{NAMED}{MINE}"));
        assert!(
            !stopped.has("assets/areas/map/map.jsonl")
                && !stopped.has("assets/areas/map/kit.jsonl")
        );
        let notes = fs::read_to_string(stopped.folder.join("assets/areas/map/notes.jsonl"));
        assert_eq!(notes.unwrap(), MINE);
    }

    #[test]
    fn nothing_is_put_back_when_the_stop_cannot_be_timed() {
        let stopped = Stopped::midway();
        let with_area = stopped.app();
        let began = stopped.journal().began("1.2").unwrap();
        taken::keep(stopped.project.path(), "app.jsonl", began);
        stopped.journal().over("1");
        let view = stopped.recovered();
        let error = view.tasks[1].error.as_deref().unwrap();
        assert!(error.ends_with("; its changes stay, as when the server stopped is not known"));
        assert_eq!(taken::all(stopped.project.path(), "app.jsonl"), [began]);
        assert_eq!(stopped.app(), with_area);
        assert!(stopped.has("assets/areas/map/kit.jsonl"));
        assert!(stopped.journal().interrupted().is_empty());
        // None of it is the prompt's undo's either, which is refused for
        // the file the task left changed.
        let refused = UndoError::Changed(vec!["app.jsonl".into()]);
        assert_eq!(stopped.journal().undo("1", &stopped.folder), Err(refused));
        assert_eq!(stopped.app(), with_area);
        assert!(stopped.has("assets/areas/map/kit.jsonl"));
    }

    #[test]
    fn a_file_changed_after_the_server_stopped_is_never_put_back() {
        let stopped = Stopped::midway();
        // The user saves a file of the area well after the prompt last ran.
        let edited = stopped.folder.join("assets/areas/map/kit.jsonl");
        fs::write(&edited, MINE).unwrap();
        written_at(
            &edited,
            std::time::SystemTime::now() + Duration::from_secs(60),
        );
        let view = stopped.recovered();
        let error = view.tasks[1].error.as_deref().unwrap();
        assert!(
            error.ends_with(
                "; its changes stay, as these changed since: assets/areas/map/kit.jsonl"
            ),
            "{error}"
        );
        assert!(paths(&view.tasks[1].files).is_empty());
        // All of the task stays, and the prompt's undo takes none of it.
        let app = stopped.app();
        let refused = UndoError::Changed(vec!["app.jsonl".into()]);
        assert_eq!(stopped.journal().undo("1", &stopped.folder), Err(refused));
        assert_eq!(stopped.app(), app);
        assert!(stopped.has("assets/areas/map/map.jsonl"));
        assert_eq!(fs::read_to_string(&edited).unwrap(), MINE);
    }

    #[test]
    fn an_application_file_changed_after_the_stop_keeps_all_its_task_did() {
        let stopped = Stopped::midway();
        // The area's index includes the other file the agent wrote, and no
        // earlier task's record holds the application's file.
        let index = "[\"Include\",{\"path\":\"kit.jsonl\"}]\n";
        fs::write(stopped.folder.join("assets/areas/map/map.jsonl"), index).unwrap();
        fs::remove_file(stopped.store.join("journal/undo/1.json")).unwrap();
        let app = stopped.app() + MINE;
        fs::write(stopped.folder.join("app.jsonl"), &app).unwrap();
        let later = std::time::SystemTime::now() + Duration::from_secs(60);
        written_at(&stopped.folder.join("app.jsonl"), later);
        let view = stopped.recovered();
        let error = view.tasks[1].error.as_deref().unwrap();
        assert!(error.ends_with("these changed since: app.jsonl"), "{error}");
        assert!(view.tasks[1].files.is_empty());
        // Nothing of it is the undo's to take: the file still includes the
        // area, whose index still includes the rest.
        assert!(!view.undoable);
        assert_eq!(
            stopped.journal().undo("1", &stopped.folder),
            Err(UndoError::Unknown)
        );
        assert_eq!(stopped.app(), app);
        assert!(
            stopped.has("assets/areas/map/map.jsonl") && stopped.has("assets/areas/map/kit.jsonl")
        );
    }

    #[test]
    fn an_application_file_its_agent_wrote_keeps_all_its_task_did_too() {
        // A task with no area of its own, whose agent was let write the
        // application's file and a file it then included there.
        let stopped = Stopped::granted(&[], true);
        let journal = stopped.journal();
        let (files, folders) = journal.noted(&stopped.scope).unwrap();
        journal.alive("1");
        let open = Open {
            task: "1.2".into(),
            title: "kit".into(),
            since: 2,
            before: files,
            folders,
            claim: Claim::default(),
            wrote: Vec::new(),
            made: Vec::new(),
        };
        journal.open(&open).unwrap();
        let app = format!("{NAMED}[\"Include\",{{\"path\":\"kit.jsonl\"}}]\n{MINE}");
        for (path, text) in [("assets/kit.jsonl", "[]\n"), ("app.jsonl", app.as_str())] {
            journal.let_write("1.2", path);
            fs::write(stopped.folder.join(path), text).unwrap();
        }
        fs::remove_file(stopped.store.join("journal/undo/1.json")).unwrap();
        let later = std::time::SystemTime::now() + Duration::from_secs(60);
        written_at(&stopped.folder.join("app.jsonl"), later);
        stopped.recover_at(real_now() + LATER.as_nanos());
        assert_eq!(journal.undo("1", &stopped.folder), Err(UndoError::Unknown));
        assert_eq!(stopped.app(), app);
        assert!(stopped.has("assets/kit.jsonl"));
    }

    // What a task a server stopped under did.
    #[derive(Clone, Copy, Debug)]
    enum Did {
        // Had an area made for it, and its agent wrote the area's index.
        Area,
        // Its agent wrote the application's file.
        App,
        // Its agent wrote a file of its own.
        Plain,
    }

    impl Stopped {
        // A project whose first task is kept and whose next two, which did
        // `first` and then `second`, were running when the server stopped.
        fn pair(first: Did, second: Did) -> Self {
            let stopped = Self::granted(&[], true);
            let journal = stopped.journal();
            let claims = Claims::default();
            let folder = &stopped.folder;
            for (n, did) in [first, second].into_iter().enumerate() {
                let id = format!("1.{}", n + 2);
                let area = format!("map{n}");
                let made: Vec<String> = matches!(did, Did::Area)
                    .then(|| area.clone())
                    .into_iter()
                    .collect();
                let (files, folders) = journal.noted(&stopped.scope).unwrap();
                let mut open = Open {
                    task: id.clone(),
                    title: id.clone(),
                    since: n as u64 + 2,
                    before: files,
                    folders,
                    claim: Claim::default(),
                    wrote: Vec::new(),
                    made: made.clone(),
                };
                journal.open(&open).unwrap();
                let path = match did {
                    Did::Area => {
                        let ask = Ask {
                            new_areas: made,
                            ..Ask::default()
                        };
                        let granted = claims.grant(None, &id, &ask, &stopped.scope).unwrap();
                        open.claim = granted.claim;
                        open.wrote = granted.wrote;
                        journal.open(&open).unwrap();
                        index_of(&area)
                    }
                    Did::App => "app.jsonl".to_string(),
                    Did::Plain => format!("assets/plain{n}.jsonl"),
                };
                journal.let_write(&id, &path);
                let text = fs::read_to_string(folder.join(&path)).unwrap_or_default();
                fs::write(folder.join(&path), format!("{text}[\"by{n}\"]\n")).unwrap();
            }
            journal.alive("1");
            stopped
        }

        // Whether every file the application's file includes is there.
        fn loads(&self) -> bool {
            self.app().lines().all(|line| {
                let line: serde_json::Value = serde_json::from_str(line).unwrap();
                line[0] != "Include" || self.has(line[1]["path"].as_str().unwrap())
            })
        }
    }

    // However two tasks a server stopped under combine, the project loads
    // once they are put back, and the prompt's undo works or is refused for
    // the file the user changed alone.
    #[test]
    fn any_two_tasks_stopped_at_once_leave_a_project_that_loads_and_undoes() {
        let kinds = [Did::Area, Did::App, Did::Plain];
        for (first, second) in kinds.into_iter().flat_map(|a| kinds.map(|b| (a, b))) {
            for edited in [false, true] {
                let case = format!("{first:?} then {second:?}, edited: {edited}");
                let stopped = Stopped::pair(first, second);
                if edited {
                    let app = stopped.folder.join("app.jsonl");
                    fs::write(&app, stopped.app() + MINE).unwrap();
                    let later = std::time::SystemTime::now() + Duration::from_secs(60);
                    written_at(&app, later);
                }
                stopped.recover_at(real_now() + LATER.as_nanos());
                assert!(stopped.journal().interrupted().is_empty(), "{case}");
                assert!(stopped.loads(), "{case}: {}", stopped.app());
                if edited {
                    assert!(stopped.app().ends_with(MINE), "{case}");
                } else {
                    assert_eq!(stopped.app(), NAMED, "{case}");
                    assert!(!stopped.has("assets/areas"), "{case}");
                    assert!(
                        !stopped.has("assets/plain0.jsonl") && !stopped.has("assets/plain1.jsonl"),
                        "{case}"
                    );
                }
                let app = stopped.app();
                let undone = stopped.journal().undo("1", &stopped.folder);
                if edited {
                    let refused = UndoError::Changed(vec!["app.jsonl".into()]);
                    assert_eq!(undone, Err(refused), "{case}");
                    assert_eq!(stopped.app(), app, "{case}");
                } else {
                    assert!(undone.is_ok(), "{case}: {undone:?}");
                    assert_eq!(stopped.app(), APP, "{case}");
                }
                assert!(stopped.loads(), "{case}: {}", stopped.app());
            }
        }
    }

    // Recovery from the open record of a task that began with no area and
    // claimed a new one partway, as that claim leaves the record at each of
    // its steps: kept before the grant with the area to make, and after it
    // with what the task then holds.
    #[test]
    fn an_area_claimed_partway_through_a_task_is_put_back_with_it() {
        for stage in ["during the grant", "granted", "index written"] {
            let stopped = Stopped::granted(&[], true);
            let journal = stopped.journal();
            let (files, folders) = journal.noted(&stopped.scope).unwrap();
            let mut open = Open {
                task: "1.2".into(),
                title: "map".into(),
                since: 2,
                before: files,
                folders,
                claim: Claim::default(),
                wrote: Vec::new(),
                made: Vec::new(),
            };
            journal.open(&open).unwrap();
            open.made = vec!["map".into()];
            journal.open(&open).unwrap();
            let ask = Ask {
                new_areas: open.made.clone(),
                ..Ask::default()
            };
            let granted = Claims::default()
                .grant(None, "1.2", &ask, &stopped.scope)
                .unwrap();
            if stage != "during the grant" {
                open.claim = granted.claim;
                open.wrote = granted.wrote;
                journal.open(&open).unwrap();
            }
            if stage == "index written" {
                journal.let_write("1.2", "assets/areas/map/map.jsonl");
                fs::write(stopped.folder.join("assets/areas/map/map.jsonl"), "[]\n").unwrap();
            }
            journal.alive("1");
            assert_ne!(stopped.app(), NAMED, "{stage}");
            let joined = stopped.app();
            stopped.recover_at(real_now() + LATER.as_nanos());
            let undone = journal.undo("1", &stopped.folder);
            if stage == "during the grant" {
                // Whether the grant made the area is not known, so it stays.
                assert_eq!(stopped.app(), joined, "{stage}");
                assert!(stopped.has("assets/areas/map/map.jsonl"), "{stage}");
                let refused = UndoError::Changed(vec!["app.jsonl".into()]);
                assert_eq!(undone, Err(refused), "{stage}");
            } else {
                assert!(undone.is_ok(), "{stage}: {undone:?}");
                assert_eq!(stopped.app(), APP, "{stage}");
                assert!(!stopped.has("assets/areas"), "{stage}");
            }
        }
    }

    #[test]
    fn an_area_that_was_there_before_a_task_is_never_taken_away() {
        // The user's own area, which a task's record names as one to make:
        // a server that stopped while that claim was being refused left it so.
        let stopped = Stopped::granted(&[], true);
        let docks = "[\"dock\"]\n";
        let app = format!("{NAMED}[\"Include\",{{\"path\":\"assets/areas/docks/docks.jsonl\"}}]\n");
        stopped
            .project
            .write("assets/areas/docks/docks.jsonl", docks);
        fs::write(stopped.folder.join("app.jsonl"), &app).unwrap();
        let journal = stopped.journal();
        let (files, folders) = journal.noted(&stopped.scope).unwrap();
        journal
            .open(&Open {
                task: "1.2".into(),
                title: "docks".into(),
                since: 2,
                before: files,
                folders,
                claim: Claim::default(),
                wrote: Vec::new(),
                made: vec!["docks".into()],
            })
            .unwrap();
        // Its agent wrote a file of its own, so there is something to put
        // back.
        journal.let_write("1.2", "assets/plain.jsonl");
        fs::write(stopped.folder.join("assets/plain.jsonl"), "[]\n").unwrap();
        journal.alive("1");
        stopped.recover_at(real_now() + LATER.as_nanos());
        assert!(journal.interrupted().is_empty());
        assert!(!stopped.has("assets/plain.jsonl"));
        assert_eq!(stopped.app(), app);
        let index =
            fs::read_to_string(stopped.folder.join("assets/areas/docks/docks.jsonl")).unwrap();
        assert_eq!(index, docks);
    }

    #[test]
    fn a_project_that_cannot_be_read_is_tried_again_after_a_while() {
        use std::os::unix::fs::PermissionsExt;
        let stopped = Stopped::granted(&["map", "cars"], true);
        let joined = stopped.app();
        let locked = stopped.folder.join("assets/areas/map/kit.jsonl");
        fs::write(&locked, "[\"more\"]\n").unwrap();
        stopped
            .journal()
            .let_write("1.2", "assets/areas/map/kit.jsonl");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let now = real_now() + LATER.as_nanos();
        // Nothing is written, and both tasks wait.
        assert!(stopped.recover_at(now));
        assert_eq!(stopped.journal().opened("1").len(), 2);
        assert_eq!(stopped.app(), joined);
        // Readable again, but not read again at once.
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(stopped.recover_at(now + 1));
        assert_eq!(stopped.journal().opened("1").len(), 2);
        assert!(!stopped.recover_at(now + journal::PUT_OFF_NS));
        assert!(stopped.journal().interrupted().is_empty());
        assert_eq!(stopped.app(), NAMED);
        assert!(!stopped.has("assets/areas"));
        stopped.journal().undo("1", &stopped.folder).unwrap();
        assert_eq!(stopped.app(), APP);
    }

    #[test]
    fn a_project_that_stays_unreadable_is_left_as_it_is_and_holds_nothing_up() {
        use std::os::unix::fs::PermissionsExt;
        let stopped = Stopped::midway();
        let joined = stopped.app();
        let locked = stopped.folder.join("assets/areas/map/kit.jsonl");
        fs::write(&locked, "[\"more\"]\n").unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let now = real_now() + LATER.as_nanos();
        let tries = u128::from(PUT_OFF_TRIES);
        for n in 0..tries - 1 {
            assert!(stopped.recover_at(now + n * journal::PUT_OFF_NS), "{n}");
        }
        assert!(!stopped.recover_at(now + tries * journal::PUT_OFF_NS));
        assert!(stopped.journal().interrupted().is_empty());
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(stopped.app(), joined);
        let view = stopped.history().find("1").unwrap();
        let error = view.tasks[1].error.as_deref().unwrap();
        assert!(error.contains("the project could not be read"), "{error}");
    }

    // What the plan reads of `stopped`, as it is a while after it stopped.
    fn read(stopped: &Stopped, opens: &[Open]) -> Seen {
        let journal = stopped.journal();
        let after = journal.snapshot(&stopped.scope).unwrap();
        Seen {
            stamp: journal.last_alive("1"),
            app: Some("app.jsonl".into()),
            changed: BTreeSet::new(),
            let_written: opens
                .iter()
                .map(|open| journal.let_written(&open.task))
                .collect(),
            beside: opens
                .iter()
                .map(|open| journal.changed_beside(&open.task))
                .collect(),
            after,
        }
    }

    // Why each task stays, or `None` for one that is put back.
    fn stays(decisions: &[Decision]) -> Vec<Option<&str>> {
        decisions
            .iter()
            .map(|decision| match decision {
                Decision::PutBack(_) => None,
                Decision::Stay(why) => Some(why.as_str()),
            })
            .collect()
    }

    // A task is put back only when every condition is known to hold.
    #[test]
    fn the_plan_puts_a_task_back_only_when_nothing_is_in_doubt() {
        type Doubt = fn(&mut Seen, &mut Vec<Open>);
        let kit = "these changed since: assets/areas/map/kit.jsonl";
        let table: [(&str, Doubt, Option<&str>); 8] = [
            ("nothing", |_, _| (), None),
            (
                "no stamp",
                |seen, _| seen.stamp = None,
                Some("when the server stopped is not known"),
            ),
            (
                "no application",
                |seen, _| seen.app = None,
                Some("the application's file was not found"),
            ),
            (
                "a file of the task's changed since",
                |seen, _| {
                    seen.changed
                        .extend(["assets/areas/map/kit.jsonl".to_string()]);
                },
                Some(kit),
            ),
            (
                "the application's file changed since",
                |seen, _| seen.changed.extend(["app.jsonl".to_string()]),
                Some("these changed since: app.jsonl"),
            ),
            (
                "another file changed since",
                |seen, _| seen.changed.extend(["notes.jsonl".to_string()]),
                None,
            ),
            (
                "the grant did not say it made the area",
                |_, opens| opens[0].wrote.clear(),
                Some("whether the area map was made for it is not known"),
            ),
            (
                "the area was there before the task",
                |_, opens| {
                    let entry = opens[0].before.values().next().unwrap().clone();
                    opens[0].before.insert(index_of("map"), entry);
                },
                None,
            ),
        ];
        for (doubt, set, stay) in table {
            let stopped = Stopped::midway();
            let mut opens = stopped.journal().opened("1");
            let mut seen = read(&stopped, &opens);
            set(&mut seen, &mut opens);
            let decisions = decide(&opens, &seen, &stopped.scope);
            assert_eq!(stays(&decisions), [stay], "{doubt}");
            // An area that was there before the task is never one to take
            // away, and one made for it always is.
            if let Decision::PutBack(back) = &decisions[0] {
                let made = doubt != "the area was there before the task";
                assert_eq!(back.made == ["map"], made, "{doubt}");
            }
        }
    }

    // A task that stays holds its files for the tasks begun before it.
    #[test]
    fn the_plan_keeps_an_earlier_task_that_shares_a_file_with_one_that_stays() {
        // The later one's own file changed: the earlier shares nothing.
        let stopped = Stopped::pair(Did::Plain, Did::Plain);
        let opens = stopped.journal().opened("1");
        let mut seen = read(&stopped, &opens);
        seen.changed.insert("assets/plain1.jsonl".into());
        let decisions = decide(&opens, &seen, &stopped.scope);
        let changed = "these changed since: assets/plain1.jsonl";
        assert_eq!(stays(&decisions), [Some(changed), None]);
        // The later one also wrote the earlier one's file, so both stay.
        let stopped = Stopped::pair(Did::Plain, Did::Plain);
        stopped.journal().let_write("1.3", "assets/plain0.jsonl");
        fs::write(stopped.folder.join("assets/plain0.jsonl"), MINE).unwrap();
        let opens = stopped.journal().opened("1");
        let mut seen = read(&stopped, &opens);
        seen.changed.insert("assets/plain1.jsonl".into());
        let decisions = decide(&opens, &seen, &stopped.scope);
        let shared = "these changed since: assets/plain0.jsonl";
        assert_eq!(stays(&decisions), [Some(changed), Some(shared)]);
        // The earlier one's file changed, and it wrote the later one's too:
        // a task that stays holds its files against those begun after it.
        let stopped = Stopped::pair(Did::Plain, Did::Plain);
        stopped.journal().let_write("1.2", "assets/plain1.jsonl");
        let opens = stopped.journal().opened("1");
        let mut seen = read(&stopped, &opens);
        seen.changed.insert("assets/plain0.jsonl".into());
        let decisions = decide(&opens, &seen, &stopped.scope);
        assert_eq!(
            stays(&decisions),
            [
                Some("these changed since: assets/plain1.jsonl"),
                Some("these changed since: assets/plain0.jsonl")
            ]
        );
        // The later one's index changed: both hold the application's file.
        let stopped = Stopped::pair(Did::App, Did::Area);
        let opens = stopped.journal().opened("1");
        let mut seen = read(&stopped, &opens);
        seen.changed.insert(index_of("map1"));
        let decisions = decide(&opens, &seen, &stopped.scope);
        assert_eq!(
            stays(&decisions),
            [
                Some("these changed since: assets/areas/map1/map1.jsonl"),
                Some("these changed since: app.jsonl")
            ]
        );
    }

    // The project is read once: a read that fails puts the prompt off, and
    // one that works sees every file changed since, however much else in the
    // project comes and goes meanwhile, as an editor's temporary files do.
    #[test]
    fn a_file_changed_since_is_never_lost_to_other_files_coming_and_going() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        for _ in 0..20 {
            let stopped = Stopped::midway();
            let edited = stopped.folder.join("assets/areas/map/kit.jsonl");
            fs::write(&edited, MINE).unwrap();
            let later = std::time::SystemTime::now() + Duration::from_secs(60);
            written_at(&edited, later);
            let done = Arc::new(AtomicBool::new(false));
            let (over, temporary) = (Arc::clone(&done), stopped.folder.join("assets/notes.tmp"));
            let churn = std::thread::spawn(move || {
                while !over.load(Ordering::Relaxed) {
                    drop(fs::write(&temporary, "x"));
                    drop(fs::remove_file(&temporary));
                }
            });
            stopped.recover_at(real_now() + LATER.as_nanos());
            done.store(true, Ordering::Relaxed);
            churn.join().unwrap();
            assert_eq!(fs::read_to_string(&edited).unwrap(), MINE);
        }
    }

    #[test]
    fn an_area_made_since_the_task_began_is_never_taken_away() {
        let stopped = Stopped::granted(&[], true);
        let journal = stopped.journal();
        let (files, folders) = journal.noted(&stopped.scope).unwrap();
        // Made after the task began, by the user or a task that finished,
        // and named by a claim the server stopped under.
        let docks = "[\"dock\"]\n";
        let app = format!("{NAMED}[\"Include\",{{\"path\":\"assets/areas/docks/docks.jsonl\"}}]\n");
        stopped
            .project
            .write("assets/areas/docks/docks.jsonl", docks);
        fs::write(stopped.folder.join("app.jsonl"), &app).unwrap();
        journal
            .open(&Open {
                task: "1.2".into(),
                title: "docks".into(),
                since: 2,
                before: files,
                folders,
                claim: Claim::default(),
                wrote: Vec::new(),
                made: vec!["docks".into()],
            })
            .unwrap();
        journal.let_write("1.2", "assets/plain.jsonl");
        fs::write(stopped.folder.join("assets/plain.jsonl"), "[]\n").unwrap();
        journal.alive("1");
        stopped.recover_at(real_now() + LATER.as_nanos());
        assert_eq!(stopped.app(), app);
        let index =
            fs::read_to_string(stopped.folder.join("assets/areas/docks/docks.jsonl")).unwrap();
        assert_eq!(index, docks);
    }

    // The application's file is not found once the user renames it, leaves
    // its `AppConfig` half written or adds a second application: all the task
    // did stays then, and the prompt's undo takes none of it.
    #[test]
    fn a_task_stays_whole_when_the_application_is_not_found() {
        for case in ["renamed", "half written", "second application"] {
            for kept_earlier in [false, true] {
                let stopped = Stopped::midway();
                if !kept_earlier {
                    fs::remove_file(stopped.store.join("journal/undo/1.json")).unwrap();
                }
                let app = stopped.folder.join("app.jsonl");
                let mut main = app.clone();
                match case {
                    "renamed" => {
                        main = stopped.folder.join("main.jsonl");
                        fs::rename(&app, &main).unwrap();
                    }
                    "half written" => {
                        let cut = stopped.app().replace("\"circuit\"}]", "\"circuit\"}");
                        fs::write(&app, cut).unwrap();
                    }
                    _ => {
                        let other = "[\"AppConfig\",{\"name\":\"other\"}]\n";
                        stopped.project.write("other.jsonl", other);
                    }
                }
                let includes = || {
                    let text = fs::read_to_string(&main).unwrap();
                    text.contains("assets/areas/map/map.jsonl")
                        && stopped.has("assets/areas/map/map.jsonl")
                        && stopped.has("assets/areas/map/kit.jsonl")
                };
                let case = format!("{case}, an earlier task kept: {kept_earlier}");
                stopped.recover_at(real_now() + LATER.as_nanos());
                assert!(stopped.journal().interrupted().is_empty(), "{case}");
                assert!(includes(), "{case}");
                drop(stopped.journal().undo("1", &stopped.folder));
                assert!(includes(), "{case}");
            }
        }
    }

    #[test]
    fn a_file_put_in_place_after_the_stop_counts_as_changed_whatever_its_time() {
        let stopped = Stopped::midway();
        // The prompt last ran a minute ago, and every file came to be where
        // it is since, though each says it was written before that.
        let hour = Duration::from_secs(3600);
        stopped
            .journal()
            .alive_at("1", real_now() - Duration::from_secs(60).as_nanos());
        for path in [
            "app.jsonl",
            "assets/areas/map/map.jsonl",
            "assets/areas/map/kit.jsonl",
        ] {
            written_at(
                &stopped.folder.join(path),
                std::time::SystemTime::now() - hour,
            );
        }
        let with_area = stopped.app();
        let view = stopped.recovered();
        assert!(!put_back(&view, 1), "{:?}", view.tasks[1].error);
        assert_eq!(stopped.app(), with_area);
        assert!(stopped.has("assets/areas/map/kit.jsonl"));
    }

    #[test]
    fn a_prompt_that_ran_a_moment_ago_is_left_alone() {
        let stopped = Stopped::midway();
        let with_area = stopped.app();
        stopped.recover_at(real_now());
        assert_eq!(stopped.app(), with_area);
        assert_eq!(stopped.journal().interrupted(), ["1"]);
    }

    #[test]
    fn a_task_stopped_while_its_area_was_being_made_stays() {
        let stopped = Stopped::during_the_grant();
        let joined = stopped.app();
        let view = stopped.recovered();
        let error = view.tasks[1].error.as_deref().unwrap();
        assert!(
            error.ends_with("whether the area map was made for it is not known"),
            "{error}"
        );
        assert_eq!(stopped.app(), joined);
        assert!(stopped.has("assets/areas/map/map.jsonl"));
        assert!(stopped.journal().interrupted().is_empty());
    }

    impl Stopped {
        // As `pair`, but the second task ended before the server stopped:
        // what it changed was noted beside the first, still running.
        fn outlived(first: Did, second: Did) -> Self {
            Self::ended_second(Self::pair(first, second))
        }

        fn ended_second(stopped: Self) -> Self {
            let journal = stopped.journal();
            let ended = journal.opened("1").remove(0);
            assert_eq!(ended.task, "1.3");
            let after = journal.snapshot(&stopped.scope).unwrap();
            let (record, _) = Journal::task(
                &ended.before,
                &after,
                &ended.folders,
                |_| true,
                &stopped.scope,
            );
            journal.beside("1.2", record.paths());
            let running = journal.opened("1").remove(1);
            assert_eq!(running.task, "1.2");
            journal
                .keep("1", record.since(ended.since), &[&running.before])
                .unwrap();
            journal.shut("1.3");
            stopped
        }
    }

    // A task that ended while another ran changed files the other holds from
    // before: the other is not put back onto those.
    #[test]
    fn a_task_stays_when_one_that_ended_beside_it_changed_its_files() {
        let why = |stopped: &Stopped| {
            let view = stopped.recovered();
            view.tasks[1].error.clone().unwrap()
        };
        // An area made beside it joined the application's file, which its
        // agent then wrote: the area's line is not dropped.
        let stopped = Stopped::outlived(Did::App, Did::Area);
        let app = stopped.app();
        let error = why(&stopped);
        let shared = "another task changed these while it ran: app.jsonl";
        assert!(error.ends_with(shared), "{error}");
        assert_eq!(stopped.app(), app);
        assert!(stopped.loads());

        // An area beside it was taken away, lines and all, before its agent
        // wrote the application's file: the lines do not come back.
        let stopped = Stopped::pair(Did::Area, Did::App);
        let journal = stopped.journal();
        journal.beside("1.3", ["app.jsonl", "assets/areas/map0/map0.jsonl"]);
        journal.shut("1.2");
        area::unmake(
            stopped.scope.layout(),
            &stopped.folder.join("app.jsonl"),
            &["map0".to_string()],
            &["assets/areas".to_string()],
        )
        .unwrap();
        let app = stopped.app();
        stopped.recovered();
        assert_eq!(stopped.app(), app);
        assert!(stopped.loads());

        // Its agent wrote the index of an area made beside it: the index is
        // not taken away.
        let stopped = Stopped::pair(Did::Plain, Did::Area);
        stopped
            .journal()
            .let_write("1.2", "assets/areas/map1/map1.jsonl");
        fs::write(stopped.folder.join("assets/areas/map1/map1.jsonl"), MINE).unwrap();
        let stopped = Stopped::ended_second(stopped);
        let error = why(&stopped);
        assert!(error.contains("assets/areas/map1/map1.jsonl"), "{error}");
        assert!(stopped.has("assets/areas/map1/map1.jsonl"));
        assert!(stopped.loads());

        // Two areas made side by side share only the application's file,
        // which neither is put back onto: the one still running goes back.
        let stopped = Stopped::outlived(Did::Area, Did::Area);
        let view = stopped.recovered();
        assert!(put_back(&view, 1), "{:?}", view.tasks[1].error);
        assert!(!stopped.has("assets/areas/map0"));
        assert!(stopped.app().contains("assets/areas/map1/"));
        assert!(stopped.loads());
    }

    // Another task's agent may write the application's file over, spaced as
    // it likes: the area's line still comes out with the area.
    #[test]
    fn an_include_line_spaced_otherwise_still_comes_out_with_its_area() {
        let stopped = Stopped::midway();
        let spaced = stopped.app().replace("{\"path\":", "{ \"path\": ");
        assert_ne!(spaced, stopped.app());
        fs::write(stopped.folder.join("app.jsonl"), spaced).unwrap();
        stopped.journal().alive("1");
        let view = stopped.recovered();
        assert!(put_back(&view, 1), "{:?}", view.tasks[1].error);
        assert_eq!(stopped.app(), NAMED);
        assert!(!stopped.has("assets/areas"));

        // A line that names the area and cannot be read keeps the task.
        let stopped = Stopped::midway();
        let broken = stopped.app().replace("[\"Include\",", "[\"Include\"");
        fs::write(stopped.folder.join("app.jsonl"), &broken).unwrap();
        stopped.journal().alive("1");
        let view = stopped.recovered();
        let error = view.tasks[1].error.as_deref().unwrap();
        assert!(
            error.contains("still names assets/areas/map/map.jsonl"),
            "{error}"
        );
        assert_eq!(stopped.app(), broken);
        assert!(stopped.has("assets/areas/map/kit.jsonl"));
    }

    const THEIRS: &str = "[\"Theirs\",{}]\n";

    impl Stopped {
        // Someone adds a line to the application's file while the tasks
        // run, before the server stops.
        fn edited_while_running(self) -> Self {
            let app = self.app() + THEIRS;
            fs::write(self.folder.join("app.jsonl"), app).unwrap();
            self.journal().alive("1");
            self
        }
    }

    // A line someone added to the application's file while a task ran
    // cannot be told from the task's, and is never the prompt's to undo.
    #[test]
    fn a_line_added_to_the_applications_file_meanwhile_is_not_the_undos() {
        let refused = Err(UndoError::Changed(vec!["app.jsonl".to_string()]));
        // One task, and the record holds the file from an earlier one.
        let stopped = Stopped::midway().edited_while_running();
        stopped.recovered();
        assert_eq!(stopped.app(), format!("{NAMED}{THEIRS}"));
        assert_eq!(stopped.journal().undo("1", &stopped.folder), refused);
        assert_eq!(stopped.app(), format!("{NAMED}{THEIRS}"));

        // One task, and the record holds no such file.
        let stopped = Stopped::midway();
        fs::remove_file(stopped.store.join("journal/undo/1.json")).unwrap();
        let stopped = stopped.edited_while_running();
        stopped.recovered();
        assert_eq!(stopped.app(), format!("{NAMED}{THEIRS}"));
        let undone = stopped.journal().undo("1", &stopped.folder);
        assert_eq!(undone, Err(UndoError::Unknown));
        assert_eq!(stopped.app(), format!("{NAMED}{THEIRS}"));

        // One task finished, joined to the file, and one still running.
        let stopped = Stopped::outlived(Did::Area, Did::Area).edited_while_running();
        stopped.recovered();
        assert!(stopped.app().ends_with(THEIRS));
        assert!(!stopped.app().contains("assets/areas/map0/"));
        assert_eq!(stopped.journal().undo("1", &stopped.folder), refused);
        assert!(stopped.app().ends_with(THEIRS));
        assert!(stopped.loads());

        // With no such line, the finished task's part still undoes.
        let stopped = Stopped::outlived(Did::Area, Did::Area);
        stopped.recovered();
        stopped.journal().undo("1", &stopped.folder).unwrap();
        assert_eq!(stopped.app(), APP);
        assert!(!stopped.has("assets/areas"));
    }

    // Putting a task back onto a file someone changed before it began does
    // not make that change the prompt's to undo.
    #[test]
    fn a_file_changed_between_two_tasks_is_not_the_undos_once_put_back() {
        let stopped = Stopped::granted(&[], true);
        let journal = stopped.journal();
        let index = index_of("map");
        // A task that finished made the file, and the prompt's record has it.
        let (before, folders) = journal.noted(&stopped.scope).unwrap();
        fs::create_dir_all(stopped.folder.join("assets/areas/map")).unwrap();
        fs::write(stopped.folder.join(&index), "[]\n").unwrap();
        let after = journal.snapshot(&stopped.scope).unwrap();
        let (record, _) = Journal::task(&before, &after, &folders, |_| true, &stopped.scope);
        journal.keep("1", record.since(2), &[]).unwrap();
        // Someone changed it, and then a later task's agent wrote it.
        fs::write(stopped.folder.join(&index), MINE).unwrap();
        let (before, folders) = journal.noted(&stopped.scope).unwrap();
        let open = Open {
            task: "1.3".into(),
            title: "later".into(),
            since: 3,
            before,
            folders,
            claim: Claim::default(),
            wrote: Vec::new(),
            made: Vec::new(),
        };
        journal.open(&open).unwrap();
        journal.let_write("1.3", &index);
        fs::write(stopped.folder.join(&index), "[\"by\"]\n").unwrap();
        journal.alive("1");
        stopped.recover_at(real_now() + LATER.as_nanos());
        let read = || fs::read_to_string(stopped.folder.join(&index)).unwrap();
        assert_eq!(read(), MINE);
        let undone = journal.undo("1", &stopped.folder);
        assert_eq!(undone, Err(UndoError::Changed(vec![index.clone()])));
        assert_eq!(read(), MINE);
    }

    // A prompt put back whole leaves nothing to undo, and the application
    // started for it goes.
    #[test]
    fn a_prompt_put_back_whole_keeps_nothing_to_undo() {
        let stopped = Stopped::midway();
        fs::remove_file(stopped.store.join("journal/undo/1.json")).unwrap();
        let mut view = stopped.history().find("1").unwrap();
        view.app = Some("app.jsonl".into());
        view.new_app = Some(NAMED.into());
        view.rev += 1;
        stopped.journal().starting("1", &named_app()).unwrap();
        stopped
            .history()
            .save(&view, stopped.project.path())
            .unwrap();
        let view = stopped.recovered();
        assert!(!view.undoable);
        assert!(!stopped.journal().has("1"));
        assert!(!stopped.has("app.jsonl"));
        assert!(!stopped.has("assets/areas"));
    }

    // The application of the fixture, as started for its prompt.
    fn named_app() -> area::NewApp {
        area::NewApp {
            file: "app.jsonl".into(),
            text: NAMED.into(),
        }
    }

    // A server may stop at any step of starting an application, before any
    // task began: noted with no file yet, with half of it, or with all of it.
    // What someone else put there meanwhile stays.
    #[test]
    fn an_application_being_started_goes_however_far_it_got() {
        let half = &NAMED[..NAMED.len() / 2];
        let new = area::NewApp {
            file: "pong.jsonl".into(),
            text: NAMED.into(),
        };
        // What is in the file, whether it was written after the server
        // stopped, and whether it stays.
        for (found, since, stays) in [
            (None, false, false),
            (Some(""), false, false),
            (Some(half), false, false),
            (Some(NAMED), false, false),
            (Some(""), true, true),
            (Some(half), true, true),
            (Some(MINE), false, true),
        ] {
            let case = format!("{found:?}, since: {since}");
            let stopped = Stopped::granted(&[], true);
            fs::remove_file(stopped.store.join("journal/undo/1.json")).unwrap();
            let journal = stopped.journal();
            journal.alive("1");
            journal.starting("1", &new).unwrap();
            if let Some(text) = found {
                let file = stopped.folder.join("pong.jsonl");
                fs::write(&file, text).unwrap();
                if since {
                    let later = std::time::SystemTime::now() + Duration::from_secs(60);
                    written_at(&file, later);
                }
            }
            assert_eq!(stopped.wait_at(real_now()), Some(Wait::Moment), "{case}");
            let view = stopped.recovered();
            assert_eq!(view.state, State::Failed, "{case}");
            assert_eq!(stopped.has("pong.jsonl"), stays, "{case}");
            assert!(journal.interrupted().is_empty(), "{case}");
            assert_eq!(stopped.app(), NAMED, "{case}");
        }
    }

    // One whose task's work was kept is the Undo's to take away.
    #[test]
    fn an_application_stays_with_the_work_a_finished_task_did() {
        let stopped = Stopped::granted(&[], true);
        stopped.journal().alive("1");
        stopped.journal().starting("1", &named_app()).unwrap();
        let view = stopped.recovered();
        assert!(view.undoable && stopped.has("app.jsonl"));
        assert!(stopped.journal().interrupted().is_empty());
    }

    // Between the plan and the doing, someone may yet write an area's index.
    #[test]
    fn an_index_changed_after_the_plan_is_not_taken_away() {
        let stopped = Stopped::midway();
        let journal = stopped.journal();
        let joined = stopped.app();
        let mut opens = journal.opened("1");
        let seen = read(&stopped, &opens);
        let decision = decide(&opens, &seen, &stopped.scope).remove(0);
        assert!(matches!(decision, Decision::PutBack(_)));
        fs::write(stopped.folder.join("assets/areas/map/map.jsonl"), MINE).unwrap();
        let kept = Kept {
            at: stopped.scope.layout(),
            app: Some("app.jsonl"),
            journal: &journal,
            generated: &Generated::of(stopped.project.path()),
            prompt: "1",
            live: Vec::new(),
        };
        let open = opens.remove(0);
        let mut written = BTreeSet::new();
        let task = put_back_or_stay(&kept, &open, decision, &mut written);
        let error = task.error.unwrap();
        assert!(error.contains("assets/areas/map/map.jsonl"), "{error}");
        let index = fs::read_to_string(stopped.folder.join("assets/areas/map/map.jsonl")).unwrap();
        assert_eq!(index, MINE);
        assert_eq!(stopped.app(), joined);
        assert!(stopped.has("assets/areas/map/kit.jsonl"));
    }

    // The areas' lines come out of the application's file before anything
    // else goes, so the project still loads when they cannot.
    #[test]
    fn nothing_is_taken_away_when_the_applications_file_cannot_be_written() {
        use std::os::unix::fs::PermissionsExt;
        let stopped = Stopped::midway();
        let joined = stopped.app();
        let app = stopped.folder.join("app.jsonl");
        fs::set_permissions(&app, fs::Permissions::from_mode(0o444)).unwrap();
        stopped.journal().alive("1");
        let view = stopped.recovered();
        let error = view.tasks[1].error.as_deref().unwrap();
        assert!(error.contains("app.jsonl is read-only"), "{error}");
        assert_eq!(stopped.app(), joined);
        assert!(stopped.has("assets/areas/map/map.jsonl"));
        assert!(stopped.has("assets/areas/map/kit.jsonl"));
        assert!(stopped.loads());
    }

    // A clock set back since the prompt last ran would make it look running
    // for as long as the clock takes to catch up.
    #[test]
    fn a_stamp_from_ahead_of_now_holds_nothing_up() {
        let stopped = Stopped::midway();
        let joined = stopped.app();
        let hour = Duration::from_secs(3_600).as_nanos();
        assert_eq!(stopped.wait_at(real_now() - hour), None);
        let view = stopped.history().find("1").unwrap();
        let error = view.tasks[1].error.as_deref().unwrap();
        assert!(
            error.ends_with("when the server stopped is not known"),
            "{error}"
        );
        assert_eq!(stopped.app(), joined);

        // Nor does a time it was put off from that is yet to come.
        let stopped = Stopped::after_the_grant();
        let now = real_now() + LATER.as_nanos();
        stopped.journal().put_off_from("1", now + hour).unwrap();
        assert_eq!(stopped.wait_at(now), None);
        assert_eq!(stopped.app(), NAMED);
    }

    // With no count of the tries kept, as on a full disk, a project that
    // cannot be read would be read again for good.
    #[test]
    fn a_wait_that_cannot_be_counted_is_not_begun() {
        use std::os::unix::fs::PermissionsExt;
        let stopped = Stopped::midway();
        let joined = stopped.app();
        let locked = stopped.folder.join("assets/areas/map/kit.jsonl");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        // Nothing can be written where the count is kept.
        fs::create_dir_all(stopped.store.join("journal/open/1.later")).unwrap();
        assert_eq!(stopped.wait_at(real_now() + LATER.as_nanos()), None);
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(stopped.journal().opened("1").is_empty());
        assert_eq!(stopped.app(), joined);
        let view = stopped.history().find("1").unwrap();
        let error = view.tasks[1].error.as_deref().unwrap();
        assert!(error.contains("the project could not be read"), "{error}");
    }

    #[test]
    fn a_wait_says_how_long_it_is() {
        use std::os::unix::fs::PermissionsExt;
        let stopped = Stopped::midway();
        assert_eq!(stopped.wait_at(real_now()), Some(Wait::Moment));
        let locked = stopped.folder.join("assets/areas/map/kit.jsonl");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let now = real_now() + LATER.as_nanos();
        assert_eq!(stopped.wait_at(now), Some(Wait::Minute));
        assert_eq!(stopped.wait_at(now + 1), Some(Wait::Minute));
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o644)).unwrap();
    }

    // A task that stays may hold the application its prompt started.
    #[test]
    fn an_application_started_for_the_prompt_stays_with_a_task_that_does() {
        for timed in [true, false] {
            let stopped = Stopped::pair(Did::Plain, Did::Plain);
            fs::remove_file(stopped.store.join("journal/undo/1.json")).unwrap();
            let mut view = stopped.history().find("1").unwrap();
            view.app = Some("app.jsonl".into());
            view.new_app = Some(NAMED.into());
            view.rev += 1;
            stopped.journal().starting("1", &named_app()).unwrap();
            stopped
                .history()
                .save(&view, stopped.project.path())
                .unwrap();
            if !timed {
                fs::remove_file(stopped.store.join("journal/open/1.alive")).unwrap();
            }
            stopped.recover_at(real_now() + LATER.as_nanos());
            // Put back, nothing of the prompt is left, and the application
            // goes; staying, it does not.
            assert_eq!(stopped.has("app.jsonl"), !timed, "timed: {timed}");
            assert_eq!(stopped.has("assets/plain0.jsonl"), !timed, "timed: {timed}");
        }
    }

    #[test]
    fn a_task_whose_prompt_was_never_kept_is_put_back_all_the_same() {
        let stopped = Stopped::after_the_grant();
        fs::remove_dir_all(stopped.store.join("history")).unwrap();
        stopped.recover_at(real_now() + LATER.as_nanos());
        assert_eq!(stopped.app(), NAMED);
        assert!(!stopped.has("assets/areas"));
        assert!(stopped.journal().interrupted().is_empty());
    }
}
