//! Every write to the project a prompt makes, its agents' and the server's own,
//! and every file an agent deletes or moves, made here, those to one file one at
//! a time. Each is noted for the prompt's
//! undo before the file changes, and refused when it cannot be. The file is
//! compared just before with what the agent last saw of it, so a write over what
//! it has not seen is refused, and with what the prompt last left there, so a
//! change something else made is never undone with the prompt's.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use concinnity_host::store::atomic::rename_new;

use super::files::replaced;
use super::journal::{Journal, Record, Touched, Wrote, hash_file, hash_of, parents, place};
use super::lines::{Authored, Lines};
use super::lock;
use super::scope::{FOLDS_CASE, Scope, same};

// Why an agent that has ended, or is ending, writes nothing.
const ENDED: &str = "the task has ended";

/// A change an agent asks to make to one file.
#[derive(Clone, Debug)]
pub(in crate::api) enum Change {
    /// The whole file, as this.
    Whole(String),
    /// `new` in place of `old`: in the one place it is, or in each with `all`.
    Part { old: String, new: String, all: bool },
    /// No file: it is deleted.
    Delete,
    /// The file moved to this, in full, where no file is.
    Move(PathBuf),
}

/// A change made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::api) struct Written {
    /// The file, as the project names it: where a moved one is now.
    pub(super) path: String,
    /// How many places it replaced, none for a whole file.
    pub(super) replaced: usize,
}

// What one change about to be made to one file is noted as: the file, what it
// holds, what it is to hold, both by their hash and `None` for no file, and
// the folders made for it.
struct Noting<'a> {
    path: &'a str,
    was: Option<&'a String>,
    left: Option<&'a str>,
    made: Vec<String>,
}

/// Another running task: its number, and the files it wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Other {
    pub(super) id: String,
    pub(super) files: BTreeSet<String>,
}

/// Whose what a check of the project finds is, as things now stand.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Standing {
    /// The tasks running beside the one checked, one whose agent is still
    /// ending among them.
    pub(super) others: Vec<Other>,
    /// Each file a task wrote that is there, with who wrote each line.
    pub(super) authored: BTreeMap<String, Authored>,
    /// The task that made each file that was not there before.
    pub(super) made: BTreeMap<String, String>,
}

/// The writes of one prompt, made on whichever thread asks. Those to one file
/// are made one after another, each from its compare to its end, so of two
/// agents that read the same text only the first writes over it. Those to
/// different files share only the note of each, which is one file on the disk.
pub(super) struct Writes {
    journal: Journal,
    // The prompt's number, and the project's folder.
    run: String,
    root: PathBuf,
    state: Mutex<State>,
    // Told each time a write ends.
    ended: Condvar,
}

struct State {
    // What the prompt's agents may write.
    scope: Scope,
    record: Record,
    // What each agent, by its number, last saw in each file, by its hash.
    seen: BTreeMap<(u32, String), String>,
    // The same for the files it read but was not shown as text, such as a
    // picture or one too large: enough to delete or move one, never to write.
    glimpsed: BTreeMap<(u32, String), String>,
    // How many it has made.
    made: usize,
    // The task of each agent that may write, by the agent's number.
    agents: BTreeMap<u32, String>,
    // What each task that began wrote, by its number.
    tasks: BTreeMap<String, Began>,
    // Who wrote each line of each file a task wrote.
    lines: BTreeMap<String, Lines>,
    // The task that made each file that was not there.
    makers: BTreeMap<String, String>,
    // The writes going on: each one's agent, none for the server's own, and
    // its file.
    going: Vec<(Option<u32>, String)>,
}

// A task that began: the files it wrote, and whether it is over.
#[derive(Default)]
struct Began {
    files: BTreeSet<String>,
    over: bool,
}

// A write going on, until it is dropped.
struct Going<'a> {
    writes: &'a Writes,
    path: String,
}

impl Drop for Going<'_> {
    fn drop(&mut self) {
        self.writes.state().going.retain(|(_, at)| *at != self.path);
        self.writes.ended.notify_all();
    }
}

impl Writes {
    /// The writes of prompt `run`, whose agents may write within `scope`, noted
    /// in `journal`.
    pub(super) fn new(journal: Journal, run: &str, scope: Scope) -> Self {
        Self {
            journal,
            run: run.to_string(),
            root: scope.layout().root().to_path_buf(),
            state: Mutex::new(State {
                scope,
                record: Record::default(),
                seen: BTreeMap::new(),
                glimpsed: BTreeMap::new(),
                made: 0,
                agents: BTreeMap::new(),
                tasks: BTreeMap::new(),
                lines: BTreeMap::new(),
                makers: BTreeMap::new(),
                going: Vec::new(),
            }),
            ended: Condvar::new(),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    pub(super) fn journal(&self) -> &Journal {
        &self.journal
    }

    /// How many it has made.
    pub(super) fn made(&self) -> usize {
        self.state().made
    }

    /// Task `task` begins.
    pub(super) fn begin(&self, task: &str) {
        self.state()
            .tasks
            .insert(task.to_string(), Began::default());
    }

    /// Task `task` is over, and its agent gone.
    pub(super) fn over(&self, task: &str) {
        if let Some(task) = self.state().tasks.get_mut(task) {
            task.over = true;
        }
    }

    /// Agent `agent` may write, for `task`.
    pub(super) fn admit(&self, agent: u32, task: &str) {
        self.state().agents.insert(agent, task.to_string());
    }

    /// Agent `agent` writes nothing from here on: this returns once a write of
    /// its going on has ended.
    pub(super) fn dismiss(&self, agent: u32) {
        let mut state = self.state();
        state.agents.remove(&agent);
        while state.going.iter().any(|(by, _)| *by == Some(agent)) {
            state = self.wait(state);
        }
    }

    // Give `state` up until a write ends.
    fn wait<'a>(&self, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.ended
            .wait(state)
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The files task `task` changed.
    pub(super) fn wrote(&self, task: &str) -> Vec<Wrote> {
        let record = self.state().record.clone();
        record.wrote(&self.root, task)
    }

    /// The files task `task` wrote, changed or not.
    pub(super) fn files_of(&self, task: &str) -> BTreeSet<String> {
        let state = self.state();
        state
            .tasks
            .get(task)
            .map_or_else(BTreeSet::new, |task| task.files.clone())
    }

    /// Whether the file at `path` holds what one of its tasks last wrote there,
    /// so no one else has changed it since.
    pub(super) fn holds_own(&self, path: &str) -> bool {
        let state = self.state();
        state
            .record
            .of(path)
            .is_some_and(|touched| touched.holds_last(&self.root))
    }

    /// The files its tasks wrote, changed or not.
    pub(super) fn files(&self) -> BTreeSet<String> {
        let state = self.state();
        let files = state.tasks.values().flat_map(|task| &task.files);
        files.cloned().collect()
    }

    /// The files the running tasks have written so far.
    pub(super) fn changing(&self) -> BTreeSet<String> {
        let state = self.state();
        let running = state.tasks.values().filter(|task| !task.over);
        running.flat_map(|task| task.files.clone()).collect()
    }

    /// Whose what a check for `task` finds is.
    pub(super) fn standing(&self, task: &str) -> Standing {
        let files: Vec<String> = self.state().lines.keys().cloned().collect();
        let mut authored = BTreeMap::new();
        for path in files {
            // With no write to it going on, so its text and its lines agree.
            let _going = self.go(None, &path);
            let Ok(Some(bytes)) = held(&self.root.join(&path)) else {
                continue;
            };
            let Some(lines) = self.state().lines.get(&path).cloned() else {
                continue;
            };
            let text = String::from_utf8_lossy(&bytes).into_owned();
            authored.insert(path, Authored { text, lines });
        }
        let state = self.state();
        let running = |(id, began): &(&String, &Began)| *id != task && !began.over;
        let others = state.tasks.iter().filter(running);
        Standing {
            others: others
                .map(|(id, began)| Other {
                    id: id.clone(),
                    files: began.files.clone(),
                })
                .collect(),
            authored,
            made: state.makers.clone(),
        }
    }

    /// Whether the prompt wrote no file but the one at `path`.
    pub(super) fn only(&self, path: &str) -> bool {
        self.state().record.only(path)
    }

    /// Agent `agent` read the file at `path`, which held what hashes to `hash`.
    pub(super) fn saw(&self, agent: u32, path: &str, hash: String) {
        self.state().seen.insert((agent, path.to_string()), hash);
    }

    /// Agent `agent` read the file at `path`, which held what hashes to `hash`,
    /// but was not shown it as text.
    pub(super) fn glimpsed(&self, agent: u32, path: &str, hash: String) {
        self.state()
            .glimpsed
            .insert((agent, path.to_string()), hash);
    }

    /// Make `change` to the file at `full` for agent `agent`, now one of its
    /// task's, as the file moved to is.
    ///
    /// # Errors
    ///
    /// Why it was not made: the agent may not write it or has not read what it
    /// holds, the text to replace is not there, a move would replace a file, or
    /// the file cannot be read, noted, written or removed.
    pub(super) fn change(
        &self,
        agent: u32,
        full: &Path,
        change: Change,
    ) -> Result<Written, String> {
        let whole = |path| Written { path, replaced: 0 };
        match change {
            Change::Whole(text) => self.edit(agent, full, |_, _| Ok((text, 0))),
            Change::Part { old, new, all } => self.edit(agent, full, |path, now| {
                let now = now.ok_or_else(|| format!("{path} is not there"))?;
                replaced(now, &old, &new, all).map_err(|e| format!("{path}: {e}"))
            }),
            Change::Delete => self.remove(agent, full).map(whole),
            Change::Move(to) => self.rename(agent, full, &to).map(whole),
        }
    }

    // Write what `text` makes of the file at `full`, its path in the project
    // and what it holds, for agent `agent`: the text, and how many places it
    // replaced.
    fn edit(
        &self,
        agent: u32,
        full: &Path,
        text: impl FnOnce(&str, Option<Vec<u8>>) -> Result<(String, usize), String>,
    ) -> Result<Written, String> {
        let path = self.state().scope.writable(&full.to_string_lossy())?;
        let _going = self.go(Some(agent), &path).ok_or(ENDED)?;
        let task = self.state().agents.get(&agent).cloned().ok_or(ENDED)?;
        let now = held(&self.root.join(&path)).map_err(|e| format!("{path}: {e}"))?;
        let hash = now.as_deref().map(hash_of);
        let empty = now.as_deref().map(<[u8]>::is_empty);
        self.has_seen(agent, &path, empty, hash.as_ref(), false)?;
        let was = now
            .as_deref()
            .map(|bytes| String::from_utf8_lossy(bytes).into_owned());
        let (text, replaced) = text(&path, now)?;
        self.put(&task, &path, hash.as_ref(), text.as_bytes())
            .map_err(|e| format!("{path}: {e}"))?;
        self.author(&task, &path, was.as_deref(), &text);
        self.saw(agent, &path, hash_of(text.as_bytes()));
        Ok(Written { path, replaced })
    }

    // Begin a write to the file at `path`, once none to it is going on, for
    // `agent` or the server itself. None when that agent may not write any more.
    fn go(&self, agent: Option<u32>, path: &str) -> Option<Going<'_>> {
        let mut state = self.state();
        loop {
            if agent.is_some_and(|agent| !state.agents.contains_key(&agent)) {
                return None;
            }
            if !state.going.iter().any(|(_, going)| same(going, path)) {
                state.going.push((agent, path.to_string()));
                return Some(Going {
                    writes: self,
                    path: path.to_string(),
                });
            }
            state = self.wait(state);
        }
    }

    // Refuse a change to the file at `path`, which holds `now` with the hash
    // `hash`, that is not as agent `agent` last read or wrote it. There is
    // nothing to lose where there is no file, nor in an empty one it never read.
    fn has_seen(
        &self,
        agent: u32,
        path: &str,
        empty: Option<bool>,
        hash: Option<&String>,
        glimpse: bool,
    ) -> Result<(), String> {
        let state = self.state();
        let key = (agent, path.to_string());
        let glimpsed = state.glimpsed.get(&key).filter(|_| glimpse);
        let why = match state.seen.get(&key) {
            _ if empty.is_none() => return Ok(()),
            None if glimpsed.is_none() && empty == Some(true) => return Ok(()),
            seen if seen == hash || (glimpsed.is_some() && glimpsed == hash) => return Ok(()),
            None if glimpsed.is_none() => "is there already and you have not read it; read it",
            _ => "has changed since you last read or wrote it; read it again",
        };
        Err(format!("{path} {why} before you change it"))
    }

    /// Make the file at `path`, where none may be, holding `text`, for `task`.
    ///
    /// # Errors
    ///
    /// When something is there, a link included, or it cannot be noted or
    /// written.
    pub(super) fn make(&self, task: &str, path: &str, text: &str) -> io::Result<()> {
        let _going = self.go(None, path);
        if self.root.join(path).symlink_metadata().is_ok() {
            return Err(io::ErrorKind::AlreadyExists.into());
        }
        self.put(task, path, None, text.as_bytes())?;
        self.author(task, path, None, text);
        Ok(())
    }

    // Delete the file at `full` for agent `agent`, now one of its task's.
    // Returns it as the project names it.
    fn remove(&self, agent: u32, full: &Path) -> Result<String, String> {
        let path = self.state().scope.writable(&full.to_string_lossy())?;
        let _going = self.go(Some(agent), &path).ok_or(ENDED)?;
        let task = self.state().agents.get(&agent).cloned().ok_or(ENDED)?;
        let file = self.root.join(&path);
        let hash = self.read_before_change(agent, &path)?;
        let noting = Noting {
            path: &path,
            was: Some(&hash),
            left: None,
            made: Vec::new(),
        };
        let at = |e: io::Error| format!("{path}: {e}");
        let before = self
            .keep_before(&path, &file, Some(&hash))
            .and_then(|()| self.note(&task, vec![noting]))
            .map_err(|e| at(for_undo(&e)))?
            .pop()
            .flatten();
        let first = self.count(&task, &path);
        let removed = holds(&file, Some(&hash)).and_then(|()| fs::remove_file(&file));
        if let Err(e) = removed {
            self.unwritten(&path, before, &[]);
            self.uncount(&task, &path, first);
            return Err(at(e));
        }
        let mut state = self.state();
        state.lines.remove(&path);
        state.makers.remove(&path);
        state.seen.remove(&(agent, path.clone()));
        state.glimpsed.remove(&(agent, path.clone()));
        state.made += 1;
        Ok(path)
    }

    // Move the file at `from` to `to`, both in full, for agent `agent`, so both
    // are now its task's. A file at `to` is never replaced. Returns where it is
    // now, as the project names it.
    fn rename(&self, agent: u32, from: &Path, to: &Path) -> Result<String, String> {
        let (from, to) = {
            let state = self.state();
            let scope = &state.scope;
            let from = scope.writable(&from.to_string_lossy())?;
            (from, scope.writable(&to.to_string_lossy())?)
        };
        if same(&from, &to) {
            return Err(format!("{from} is where it is to go already"));
        }
        // The two in the order every move takes them, so no two moves wait on
        // each other.
        let key = |path: &String| {
            if FOLDS_CASE {
                path.to_ascii_lowercase()
            } else {
                path.clone()
            }
        };
        let (one, two) = if key(&from) < key(&to) {
            (&from, &to)
        } else {
            (&to, &from)
        };
        let _one = self.go(Some(agent), one).ok_or(ENDED)?;
        let _two = self.go(Some(agent), two).ok_or(ENDED)?;
        let task = self.state().agents.get(&agent).cloned().ok_or(ENDED)?;
        let (old, new) = (self.root.join(&from), self.root.join(&to));
        let hash = self.read_before_change(agent, &from)?;
        let taken = || -> Result<(), String> {
            match new.symlink_metadata() {
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(format!("{to}: {e}")),
                Ok(_) => Err(format!(
                    "{to} is there already, and a move never replaces a file; delete it first or \
                     move to another name"
                )),
            }
        };
        taken()?;
        let made: Vec<String> = parents(&to)
            .take_while(|folder| !self.root.join(folder).exists())
            .map(str::to_string)
            .collect();
        let changes = vec![
            Noting {
                path: &from,
                was: Some(&hash),
                left: None,
                made: Vec::new(),
            },
            Noting {
                path: &to,
                was: None,
                left: Some(&hash),
                made: made.clone(),
            },
        ];
        let before = self
            .keep_before(&from, &old, Some(&hash))
            .and_then(|()| self.note(&task, changes))
            .map_err(|e| format!("{from}: {}", for_undo(&e)))?;
        let counted = [self.count(&task, &from), self.count(&task, &to)];
        let moved = new
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| holds(&old, Some(&hash)))
            .and_then(|()| rename_new(&old, &new));
        if let Err(e) = moved {
            for ((path, before), first) in [&from, &to].into_iter().zip(before).zip(counted) {
                let made: &[String] = if *path == to { &made } else { &[] };
                self.unwritten(path, before, made);
                self.uncount(&task, path, first);
            }
            return Err(match e.kind() {
                io::ErrorKind::AlreadyExists => taken().err().unwrap_or_else(|| e.to_string()),
                _ => format!("{from}: {e}"),
            });
        }
        let mut state = self.state();
        if let Some(lines) = state.lines.remove(&from) {
            state.lines.insert(to.clone(), lines);
        }
        state.makers.remove(&from);
        state.makers.insert(to.clone(), task);
        let key = (agent, from.clone());
        let (seen, glimpsed) = (state.seen.remove(&key), state.glimpsed.remove(&key));
        if seen.as_ref() == Some(&hash) {
            state.seen.insert((agent, to.clone()), hash);
        } else if glimpsed.is_some() {
            state.glimpsed.insert((agent, to.clone()), hash);
        }
        state.made += 1;
        Ok(to)
    }

    // The hash of what the file at `path` holds, which agent `agent` is about
    // to delete or move: refused when there is none, or it is not as the agent
    // last read it.
    fn read_before_change(&self, agent: u32, path: &str) -> Result<String, String> {
        let file = self.root.join(path);
        if !file.is_file() {
            return Err(format!("{path} is not a file"));
        }
        let at = |e: io::Error| format!("{path}: {e}");
        let empty = fs::metadata(&file).map_err(at)?.len() == 0;
        let hash = hash_file(&file).map_err(at)?;
        self.has_seen(agent, path, Some(empty), Some(&hash), true)?;
        Ok(hash)
    }

    // The file at `path` is not `task`'s after all, when the change that made
    // it so, `first`, never landed.
    fn uncount(&self, task: &str, path: &str, first: bool) {
        if first && let Some(began) = self.state().tasks.get_mut(task) {
            began.files.remove(path);
        }
    }

    // Task `task` left `now` in the file at `path`, which held `was`, and no
    // other write to it is going on. The prompt's own, made before any task
    // began, is no task's.
    fn author(&self, task: &str, path: &str, was: Option<&str>, now: &str) {
        let mut state = self.state();
        if was == Some(now) || !state.tasks.contains_key(task) {
            return;
        }
        if was.is_none() {
            state.makers.insert(path.to_string(), task.to_string());
        }
        let lines = state.lines.entry(path.to_string()).or_default();
        lines.change(task, was.unwrap_or_default(), now);
    }

    // Put `bytes` in the file at `path`, which holds what hashes to `was` and no
    // other write is going on to, for `task`: what it held is kept if the prompt
    // never wrote it, then what it is about to hold is noted, then it is written.
    fn put(&self, task: &str, path: &str, was: Option<&String>, bytes: &[u8]) -> io::Result<()> {
        let hash = hash_of(bytes);
        let file = self.root.join(path);
        let unchanged = |file: &Path| holds(file, was);
        if was == Some(&hash) {
            self.count(task, path);
            return Ok(());
        }
        let made: Vec<String> = parents(path)
            .take_while(|folder| !self.root.join(folder).exists())
            .map(str::to_string)
            .collect();
        let noting = Noting {
            path,
            was,
            left: Some(&hash),
            made: made.clone(),
        };
        let before = self
            .keep_before(path, &file, was)
            .and_then(|()| self.note(task, vec![noting]))
            .map_err(|e| for_undo(&e))?
            .pop()
            .flatten();
        // Its task's before it is in place, so no check finds it no one's.
        let first = self.count(task, path);
        place(&file, bytes, unchanged).inspect_err(|_| {
            self.unwritten(path, before, &made);
            self.uncount(task, path, first);
        })?;
        self.state().made += 1;
        Ok(())
    }

    // The file at `path` is one `task` wrote: whether it was not before. The
    // prompt's own, made before any task began, is no task's.
    fn count(&self, task: &str, path: &str) -> bool {
        let mut state = self.state();
        let began = state.tasks.get_mut(task);
        began.is_some_and(|began| began.files.insert(path.to_string()))
    }

    // Note on the disk, at once, that `task` is about to make each change of
    // `changes`: what was noted of each file before.
    fn note(&self, task: &str, changes: Vec<Noting<'_>>) -> io::Result<Vec<Option<Touched>>> {
        let mut state = self.state();
        let mut record = state.record.clone();
        let mut before = Vec::with_capacity(changes.len());
        for change in changes {
            let first = record.of(change.path).cloned();
            record.note(task, change.path, change.was, change.left, change.made);
            if first.is_none() {
                record.keep_mode(change.path, mode_of(&self.root.join(change.path)));
            }
            before.push(first);
        }
        self.journal.save(&self.run, &record)?;
        state.record = record;
        Ok(before)
    }

    // The last write to the file at `path` never landed: what is noted of it is
    // as `before`, and the folders `made` for it go.
    fn unwritten(&self, path: &str, before: Option<Touched>, made: &[String]) {
        for folder in made {
            drop(fs::remove_dir(self.root.join(folder)));
        }
        let mut state = self.state();
        state.record.restore(path, before);
        let kept = if state.record.is_empty() {
            self.journal.drop_run(&self.run)
        } else {
            self.journal.save(&self.run, &state.record)
        };
        if let Err(e) = kept {
            tracing::warn!("a write that failed is still noted for an undo: {e}");
        }
    }

    // Keep what the file at `file` holds, `was` by its hash, unless the prompt
    // has written it.
    fn keep_before(&self, path: &str, file: &Path, was: Option<&String>) -> io::Result<()> {
        if was.is_none() || self.state().record.of(path).is_some() {
            return Ok(());
        }
        let bytes = fs::read(file)?;
        if Some(&hash_of(&bytes)) != was {
            return Err(io::Error::other("it has just changed; read it again"));
        }
        self.journal.keep(&bytes)
    }
}

// Why a change could not be noted for an undo, in words that say so.
// The Unix permissions of the file at `file`, where it is there and the
// system has them.
fn mode_of(file: &Path) -> Option<u32> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::metadata(file)
            .ok()
            .map(|meta| meta.permissions().mode())
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        None
    }
}

fn for_undo(e: &io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("it could not be kept for an undo: {e}"))
}

// Refuse a change to the file at `file` once it no longer holds what hashes to
// `was`, `None` for no file: something else has just changed it.
fn holds(file: &Path, was: Option<&String>) -> io::Result<()> {
    if held(file)?.as_deref().map(hash_of).as_ref() == was {
        Ok(())
    } else {
        Err(io::Error::other("it has just changed; read it again"))
    }
}

// What the file at `file` holds, `None` when it is not there.
fn held(file: &Path) -> io::Result<Option<Vec<u8>>> {
    match fs::read(file) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use concinnity_testing::TempTree;

    use super::super::journal::UndoError;
    use super::super::scope::tests::scope;
    use super::*;

    /// The writes of prompt 1 in the project at `root`, whose journal is in a
    /// hidden folder there. Agents 1 to 3 may write, for its task 1.
    pub(in crate::api::agent) fn writes(root: &Path) -> Writes {
        let writes = Writes::new(Journal::at(root.join(".journal")), "1", scope(root));
        writes.begin("1.1");
        for agent in 1..=3 {
            writes.admit(agent, "1.1");
        }
        writes
    }

    impl Writes {
        /// Put what `change` makes of the text of the file at `path` there, for
        /// `task`, as an agent that has just read it does.
        pub(in crate::api::agent) fn rewrite(
            &self,
            task: &str,
            path: &str,
            change: impl FnOnce(String) -> String,
        ) -> Result<(), String> {
            const AGENT: u32 = 90;
            let full = self.root.join(path);
            let text = fs::read_to_string(&full).unwrap();
            self.admit(AGENT, task);
            self.saw(AGENT, path, hash_of(text.as_bytes()));
            self.change(AGENT, &full, Change::Whole(change(text)))
                .map(drop)
        }
    }

    const FILE: &str = "assets/a.jsonl";

    fn whole(text: &str) -> Change {
        Change::Whole(text.to_string())
    }

    fn part(old: &str, new: &str) -> Change {
        Change::Part {
            old: old.to_string(),
            new: new.to_string(),
            all: false,
        }
    }

    fn text(tree: &TempTree, path: &str) -> String {
        fs::read_to_string(tree.join(path)).unwrap()
    }

    // Agent 1 reads the file at `FILE` in `tree`.
    fn read(writes: &Writes, tree: &TempTree) {
        writes.saw(1, FILE, hash_of(text(tree, FILE).as_bytes()));
    }

    #[test]
    fn a_file_is_changed_only_as_the_agent_last_saw_it() {
        let tree = TempTree::new();
        tree.write(FILE, "one\n");
        let writes = writes(tree.path());
        let write = |writes: &Writes, agent: u32, text: &str| {
            writes.change(agent, &tree.join(FILE), whole(text))
        };
        let unread = write(&writes, 1, "two\n").unwrap_err();
        assert!(unread.contains("have not read it"), "{unread}");
        read(&writes, &tree);
        write(&writes, 1, "two\n").unwrap();
        // What it wrote it has seen, and another agent has not.
        write(&writes, 1, "three\n").unwrap();
        write(&writes, 2, "four\n").unwrap_err();
        tree.write(FILE, "by hand\n");
        let stale = write(&writes, 1, "five\n").unwrap_err();
        assert!(stale.contains("read it again"), "{stale}");
        assert_eq!(text(&tree, FILE), "by hand\n");
        // An edit is held to the same, even where its text is still there.
        let edit = |writes: &Writes, agent, old: &str, new: &str| {
            writes.change(agent, &tree.join(FILE), part(old, new))
        };
        let stale = edit(&writes, 1, "by", "from").unwrap_err();
        assert!(stale.contains("read it again"), "{stale}");
        let unread = edit(&writes, 3, "by", "from").unwrap_err();
        assert!(unread.contains("have not read it"), "{unread}");
        assert_eq!(text(&tree, FILE), "by hand\n");
        read(&writes, &tree);
        edit(&writes, 1, "by", "from").unwrap();
        assert_eq!(text(&tree, FILE), "from hand\n");
        write(&writes, 1, "five\n").unwrap();
        // The undo would still lose what was written by hand.
        let refused = writes.journal().undo("1", tree.path());
        assert_eq!(refused, Err(UndoError::Changed(vec![FILE.into()])));
        assert_eq!(text(&tree, FILE), "five\n");
    }

    #[test]
    fn a_delete_or_a_move_needs_the_file_read_as_it_is_and_undoes_exactly() {
        let tree = TempTree::new();
        tree.write(FILE, "one\n");
        tree.write(".env", "KEY=1\n");
        let writes = writes(tree.path());
        let delete =
            |writes: &Writes, path: &str| writes.change(1, &tree.join(path), Change::Delete);
        let unread = delete(&writes, FILE).unwrap_err();
        assert!(unread.contains("have not read it"), "{unread}");
        let to = tree.join("src/new/a.jsonl");
        let unread = writes.change(1, &tree.join(FILE), Change::Move(to.clone()));
        assert!(unread.unwrap_err().contains("have not read it"));
        read(&writes, &tree);
        tree.write(FILE, "by hand\n");
        let stale = writes.change(1, &tree.join(FILE), Change::Move(to.clone()));
        assert!(stale.unwrap_err().contains("read it again"));
        let stale = delete(&writes, FILE).unwrap_err();
        assert!(stale.contains("read it again"), "{stale}");
        assert_eq!(text(&tree, FILE), "by hand\n");
        read(&writes, &tree);
        writes
            .change(1, &tree.join(FILE), Change::Move(to.clone()))
            .unwrap();
        assert!(!tree.join(FILE).exists());
        assert_eq!(fs::read_to_string(&to).unwrap(), "by hand\n");
        // What it moved it has seen where it is now.
        delete(&writes, "src/new/a.jsonl").unwrap();
        writes.saw(1, ".env", hash_of(b"KEY=1\n"));
        delete(&writes, ".env").unwrap();
        assert!(!to.exists() && !tree.join(".env").exists());
        writes.journal().undo("1", tree.path()).unwrap();
        assert_eq!(text(&tree, FILE), "by hand\n");
        assert_eq!(text(&tree, ".env"), "KEY=1\n");
        assert!(!tree.join("src").exists(), "the folders it made go");
    }

    #[cfg(unix)]
    #[test]
    fn a_file_deleted_or_moved_comes_back_runnable_as_it_was() {
        use std::os::unix::fs::PermissionsExt as _;

        let tree = TempTree::new();
        tree.write("run.sh", "echo one\n");
        tree.write("go.sh", "echo two\n");
        let mode = |path: &str| fs::metadata(tree.join(path)).unwrap().permissions().mode() & 0o777;
        for path in ["run.sh", "go.sh"] {
            fs::set_permissions(tree.join(path), fs::Permissions::from_mode(0o750)).unwrap();
        }
        let writes = writes(tree.path());
        writes.saw(1, "run.sh", hash_of(b"echo one\n"));
        writes.saw(1, "go.sh", hash_of(b"echo two\n"));
        writes
            .change(1, &tree.join("run.sh"), Change::Delete)
            .unwrap();
        let to = Change::Move(tree.join("bin/go.sh"));
        writes.change(1, &tree.join("go.sh"), to).unwrap();
        writes.journal().undo("1", tree.path()).unwrap();
        assert_eq!((mode("run.sh"), mode("go.sh")), (0o750, 0o750));
    }

    #[test]
    fn a_move_never_replaces_a_file_and_nothing_goes_into_the_history() {
        let tree = TempTree::new();
        tree.write(FILE, "one\n");
        tree.write("assets/b.jsonl", "two\n");
        tree.write(".git/config", "x\n");
        let writes = writes(tree.path());
        read(&writes, &tree);
        let moved = |to: &str| writes.change(1, &tree.join(FILE), Change::Move(tree.join(to)));
        let taken = moved("assets/b.jsonl").unwrap_err();
        assert!(taken.contains("is there already"), "{taken}");
        let same = moved(FILE).unwrap_err();
        assert!(same.contains("already"), "{same}");
        let history = moved(".git/a.jsonl").unwrap_err();
        assert!(history.contains(".git"), "{history}");
        writes.saw(1, ".git/config", hash_of(b"x\n"));
        let history = writes.change(1, &tree.join(".git/config"), Change::Delete);
        assert!(history.unwrap_err().contains(".git"));
        assert_eq!(text(&tree, FILE), "one\n");
        assert_eq!(text(&tree, "assets/b.jsonl"), "two\n");
        assert_eq!(text(&tree, ".git/config"), "x\n");
        assert!(!tree.join(".git/a.jsonl").exists());
    }

    #[test]
    fn an_empty_file_needs_no_read_and_a_missing_one_cannot_be_edited() {
        let tree = TempTree::new();
        tree.write(FILE, "");
        let writes = writes(tree.path());
        writes.change(1, &tree.join(FILE), whole("one\n")).unwrap();
        let missing = writes.change(1, &tree.join("assets/b.jsonl"), part("a", "b"));
        assert_eq!(missing, Err("assets/b.jsonl is not there".to_string()));
    }

    #[test]
    fn a_write_that_cannot_be_noted_is_not_made() {
        let tree = TempTree::new();
        tree.write(FILE, "one\n");
        // A file is where the journal's folder goes.
        tree.write(".journal", "");
        let writes = writes(tree.path());
        read(&writes, &tree);
        let refused = writes
            .change(1, &tree.join(FILE), whole("two\n"))
            .unwrap_err();
        assert!(
            refused.contains("could not be kept for an undo"),
            "{refused}"
        );
        let new = tree.join("assets/new/b.jsonl");
        let refused = writes.change(1, &new, whole("")).unwrap_err();
        assert!(refused.contains("undo"), "{refused}");
        assert!(writes.files_of("1.1").is_empty());
        assert_eq!(text(&tree, FILE), "one\n");
        assert!(!tree.join("assets/new").exists());
        assert!(writes.wrote("1.1").is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn a_write_that_fails_is_not_the_prompts_and_one_made_keeps_the_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let tree = TempTree::new();
        tree.write(FILE, "one\n");
        let mode = |mode: u32| {
            fs::set_permissions(tree.join(FILE), fs::Permissions::from_mode(mode)).unwrap();
        };
        mode(0o440);
        let writes = writes(tree.path());
        read(&writes, &tree);
        writes
            .change(1, &tree.join(FILE), whole("two\n"))
            .unwrap_err();
        assert_eq!(text(&tree, FILE), "one\n");
        assert!(!writes.journal().has("1"));
        mode(0o640);
        writes.change(1, &tree.join(FILE), whole("two\n")).unwrap();
        let kept = fs::metadata(tree.join(FILE)).unwrap().permissions().mode();
        assert_eq!(kept & 0o777, 0o640);
        writes.journal().undo("1", tree.path()).unwrap();
        assert_eq!(text(&tree, FILE), "one\n");
        let left = fs::read_dir(tree.join("assets")).unwrap().count();
        assert_eq!(left, 1, "nothing is left beside it");
    }

    // Whether `made` says nothing for a while.
    fn waits<T>(made: &mpsc::Receiver<T>) -> bool {
        made.recv_timeout(Duration::from_millis(100)).is_err()
    }

    #[test]
    fn a_write_waits_for_the_one_going_on_to_its_file_and_for_no_other() {
        let tree = TempTree::new();
        let writes = writes(tree.path());
        std::thread::scope(|scope| {
            let going = writes.go(None, FILE).unwrap();
            let (sender, made) = mpsc::channel();
            let writes = &writes;
            let file = tree.join(FILE);
            scope.spawn(move || sender.send(writes.change(1, &file, whole("one\n"))));
            writes
                .change(2, &tree.join("assets/b.jsonl"), whole("two\n"))
                .unwrap();
            assert!(waits(&made));
            drop(going);
            made.recv().unwrap().unwrap();
        });
        assert_eq!(text(&tree, FILE), "one\n");
    }

    #[test]
    fn an_agent_sent_away_ends_the_write_it_began_and_makes_no_other() {
        let tree = TempTree::new();
        let writes = writes(tree.path());
        std::thread::scope(|scope| {
            let going = writes.go(Some(1), FILE).unwrap();
            let (sender, gone) = mpsc::channel();
            let writes = &writes;
            scope.spawn(move || {
                writes.dismiss(1);
                sender.send(()).unwrap();
            });
            assert!(waits(&gone));
            drop(going);
            gone.recv().unwrap();
        });
        let late = writes.change(1, &tree.join(FILE), whole("one\n"));
        assert_eq!(late, Err(ENDED.to_string()));
        assert!(!tree.join(FILE).exists());
        writes.change(2, &tree.join(FILE), whole("two\n")).unwrap();
    }

    // Three agents each add lines of their own to one file as fast as they can,
    // each reading it again when a write is refused.
    #[test]
    fn agents_that_write_one_file_at_once_lose_nothing() {
        const LINES: usize = 40;
        let tree = TempTree::new();
        tree.write(FILE, "");
        let writes = writes(tree.path());
        std::thread::scope(|scope| {
            for agent in 1..=3 {
                let (writes, tree) = (&writes, &tree);
                scope.spawn(move || {
                    for n in 0..LINES {
                        loop {
                            let had = text(tree, FILE);
                            writes.saw(agent, FILE, hash_of(had.as_bytes()));
                            let line = whole(&format!("{had}{agent} {n}\n"));
                            match writes.change(agent, &tree.join(FILE), line) {
                                Ok(_) => break,
                                Err(why) => assert!(why.contains("read it again"), "{why}"),
                            }
                        }
                    }
                });
            }
        });
        let left = text(&tree, FILE);
        let mut lines: Vec<&str> = left.lines().collect();
        lines.sort_unstable();
        let mut all: Vec<String> = (1..=3)
            .flat_map(|agent| (0..LINES).map(move |n| format!("{agent} {n}")))
            .collect();
        all.sort_unstable();
        assert_eq!(lines, all);
        writes.journal().undo("1", tree.path()).unwrap();
        assert_eq!(text(&tree, FILE), "");
    }

    // Each line is whose it is, a write that leaves the file as it was is no
    // change, and a file made is its maker's.
    #[test]
    fn who_wrote_what_is_told_by_line() {
        let tree = TempTree::new();
        tree.write(FILE, "user\n");
        let writes = writes(tree.path());
        for task in ["1.1", "1.2", "1.3"] {
            writes.begin(task);
        }
        let tasks = ["1.1", "1.2"];
        for (agent, task) in (1..).zip(tasks) {
            writes.admit(agent, task);
        }
        let write = |agent: u32, file: &str, text: &str| {
            let had = fs::read(tree.join(file)).unwrap_or_default();
            writes.saw(agent, file, hash_of(&had));
            writes.change(agent, &tree.join(file), whole(text)).unwrap();
        };
        write(1, FILE, "user\none\n");
        write(2, FILE, "two\nuser\none\n");
        write(1, FILE, "two\nuser\none\n");
        write(1, "assets/made.jsonl", "a\n");
        write(2, "assets/made.jsonl", "a\nb\n");
        let standing = writes.standing("1.3");
        let file = &standing.authored[FILE];
        let authors = [1, 2, 3].map(|line| file.wrote(line));
        assert_eq!(authors, [Some("1.2"), None, Some("1.1")]);
        assert_eq!(file.last(), Some("1.2"));
        let made = BTreeMap::from([("assets/made.jsonl".to_string(), "1.1".to_string())]);
        assert_eq!(standing.made, made);
        let others: Vec<&str> = standing.others.iter().map(|o| o.id.as_str()).collect();
        assert_eq!(others, tasks);
        assert_eq!(writes.changing().len(), 2);
        // A task that is over runs beside no other, and what it wrote is still
        // its.
        for task in tasks {
            writes.over(task);
        }
        assert!(writes.changing().is_empty());
        let after = writes.standing("1.3");
        assert!(after.others.is_empty());
        assert_eq!(after.authored, standing.authored);
    }

    // What another write noted meanwhile stays noted.
    #[cfg(unix)]
    #[test]
    fn a_write_that_fails_takes_back_its_own_note_alone() {
        use std::os::unix::fs::PermissionsExt;
        let tree = TempTree::new();
        tree.write(FILE, "one\n");
        fs::set_permissions(tree.join(FILE), fs::Permissions::from_mode(0o440)).unwrap();
        let writes = writes(tree.path());
        let other = "assets/b.jsonl";
        writes.change(2, &tree.join(other), whole("two\n")).unwrap();
        read(&writes, &tree);
        writes
            .change(1, &tree.join(FILE), whole("three\n"))
            .unwrap_err();
        let files = writes.files_of("1.1");
        assert_eq!(files, BTreeSet::from([other.to_string()]));
        assert_eq!(writes.journal().undo("1", tree.path()).unwrap(), [other]);
    }
}
