//! Undo for a project that need not be a git repository: before and after each
//! run the project's files are noted by their contents' hash. Only the files
//! the run's agent may write have their contents kept, once each by that hash,
//! so a project's models and textures are never copied. A run's record is the
//! files of those it changed, which an undo puts back where nothing has changed
//! them since. Any other change is seen and reported but cannot be put back.
//!
//! What the tools write and hidden entries are not noted: the cook and a
//! running application change them, and `.git` is the user's.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::area::NewApp;
use super::claim::Claim;
use super::run::{Change, FileChange};
use super::scope::Scope;
use crate::api::feed::now;
use crate::authoring::slashed;

// How many runs can be undone.
const KEEP_RUNS: usize = 20;

// Files the agent may write that are larger than this are noted but not kept,
// so they cannot be put back.
const MAX_KEPT: u64 = 16 << 20;

const BLOBS: &str = "blobs";
const RECORDS: &str = "undo";
const MANIFEST: &str = "manifest.json";
const OPEN: &str = "open";
// The file, among a run's open tasks, that says when its prompt last ran.
const ALIVE: &str = "alive";
// The file, among a run's open tasks, of the application started for its
// prompt.
const APP: &str = "app";
// The file, among a run's open tasks, that says when putting them back was
// last put off.
const LATER: &str = "later";
// The file, beside an open task's, of what its agent was let write.
const LET: &str = "let";
// The file, beside an open task's, of what the prompt's other tasks changed
// as they ended while it ran.
const BESIDE: &str = "beside";
// The file, beside an open task's, that says when it began.
const BEGAN: &str = "began";
// The folder of files, one a run, of what something else changed during it.
const STRAYED: &str = "strayed";

// A file changed this long after its prompt last said it ran was changed by
// someone else: the prompt says so every second.
pub(super) const SINCE_ALIVE_NS: u128 = 3_000_000_000;

/// A prompt that said it ran less than this long ago may be running yet, in a
/// server that is slow to answer, so nothing of it is put back meanwhile.
pub(super) const MAYBE_ALIVE_NS: u128 = 5_000_000_000;

/// A time this far past now is not one to go by: the clock was set back since
/// it was noted, and waiting for it could take any time.
pub(super) const AHEAD_NS: u128 = 5_000_000_000;

/// How long putting a run's open tasks back is put off once the project could
/// not be read for it, so a project that stays unreadable is not read again
/// on every call.
pub(super) const PUT_OFF_NS: u128 = 60_000_000_000;

/// How many times a project is read for a run's open tasks before they are
/// left as they are, so one that stays unreadable holds no later prompt up.
pub(super) const PUT_OFF_TRIES: u32 = 3;

// A file changed this close to a snapshot may have changed again within its
// time's resolution, so the next snapshot reads it again: two seconds covers
// the coarsest file times.
const SETTLED_NS: u128 = 2_000_000_000;

/// One file as a snapshot notes it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Entry {
    hash: String,
    size: u64,
    modified: u128,
    // Whether its contents are kept.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    kept: bool,
}

/// A project's files by their `/`-separated paths in it.
pub(super) type Snapshot = BTreeMap<String, Entry>;

/// The last snapshot, and when it began, in nanoseconds since the epoch.
#[derive(Default, Serialize, Deserialize)]
struct Manifest {
    taken: u128,
    files: Snapshot,
}

/// What a run did to one file: its entry before and after, `None` where the
/// file was not there.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Touched {
    path: String,
    before: Option<Entry>,
    after: Option<Entry>,
    // The folders an added file's run made to hold it, deepest first, which an
    // undo takes away once they are empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    made: Vec<String>,
    // When its before was noted, counted within its run: tasks that ran at
    // once end in any order, and the earliest before is the one to put back.
    #[serde(default, skip_serializing_if = "is_zero")]
    since: u64,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde passes a reference"
)]
fn is_zero(n: &u64) -> bool {
    *n == 0
}

impl Touched {
    fn change(&self) -> Change {
        match (&self.before, &self.after) {
            (None, _) => Change::Added,
            (_, None) => Change::Removed,
            _ => Change::Changed,
        }
    }
}

/// The files that changed during a run.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Recorded {
    /// Those its agent wrote, which an undo puts back.
    pub(super) agent: Vec<FileChange>,
    /// Those something else changed.
    pub(super) others: Vec<FileChange>,
}

/// What one task changed in the files its agent may write, which its run's
/// record takes or which is put back.
#[derive(Clone, Debug, Default)]
pub(super) struct TaskRecord(Vec<Touched>);

impl Entry {
    /// The hash of its contents.
    pub(super) fn hash(&self) -> &str {
        &self.hash
    }
}

impl TaskRecord {
    /// Whether the task changed nothing.
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Take what it holds of the file at `path` out of it, as a record of its
    /// own.
    pub(super) fn take(&mut self, path: &str) -> Self {
        let (taken, rest) = std::mem::take(&mut self.0)
            .into_iter()
            .partition(|t| t.path == path);
        self.0 = rest;
        Self(taken)
    }

    /// Add what `other` holds back to it.
    pub(super) fn join(&mut self, other: Self) {
        self.0.extend(other.0);
    }

    /// The files it holds.
    pub(super) fn paths(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(|t| t.path.as_str())
    }

    /// What became of each file: its path, whether the task made it, and the
    /// hash of what it left there, `None` when it left no file.
    pub(super) fn outcomes(&self) -> impl Iterator<Item = (&str, bool, Option<&str>)> {
        self.0.iter().map(|t| {
            let left = t.after.as_ref().map(|entry| entry.hash.as_str());
            (t.path.as_str(), t.before.is_none(), left)
        })
    }

    /// This record, its befores noted at `since`, counted within its run.
    pub(super) fn since(mut self, since: u64) -> Self {
        for t in &mut self.0 {
            t.since = since;
        }
        self
    }
}

/// A task that has begun and is not over, kept before the first write made
/// for it, so a server that stops meanwhile can still put it back: the project
/// before it, and what is its to write.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Open {
    /// The task's id, which begins with its run's.
    pub(super) task: String,
    pub(super) title: String,
    /// When `before` was noted, counted within its run.
    pub(super) since: u64,
    pub(super) before: Snapshot,
    /// The project's folders before it.
    pub(super) folders: BTreeSet<String>,
    /// What it holds, none until its claim is granted.
    pub(super) claim: Claim,
    /// The files the server wrote for it.
    pub(super) wrote: Vec<String>,
    /// The areas made for it.
    pub(super) made: Vec<String>,
}

/// Why a run could not be undone.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum UndoError {
    /// Nothing of it is kept.
    Unknown,
    /// These files changed during or since it, or were too large to keep.
    Changed(Vec<String>),
    Io(String),
}

impl std::fmt::Display for UndoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unknown => f.write_str("this run can no longer be undone"),
            Self::Changed(paths) => write!(
                f,
                "these files changed during or after the run, so it was not undone: {}",
                paths.join(", ")
            ),
            Self::Io(e) => f.write_str(e),
        }
    }
}

/// One project's journal, kept in `dir`.
pub(super) struct Journal {
    dir: PathBuf,
}

impl Journal {
    pub(super) fn at(dir: PathBuf) -> Self {
        Self { dir }
    }

    /// The project of `scope` as [`Journal::noted`] notes it, but for its
    /// folders.
    pub(super) fn snapshot(&self, scope: &Scope) -> io::Result<Snapshot> {
        Ok(self.noted(scope)?.0)
    }

    /// Note every file in the assets folder of the project of `scope` and each
    /// of its applications' own, keeping the contents of each new one `scope`
    /// lets the agent write. The rest of the project's folder, which may be a
    /// whole repository, is not looked at. A file whose size and time are as
    /// last noted, and whose time was well before that snapshot, is not read
    /// again. The manifest is written only when something in it changed.
    /// Returns the files, and the folders by their `/`-separated paths.
    pub(super) fn noted(&self, scope: &Scope) -> io::Result<(Snapshot, BTreeSet<String>)> {
        let taken = nanos(SystemTime::now());
        let last: Manifest = read_json(&self.dir.join(MANIFEST)).unwrap_or_default();
        let settled = last.taken.saturating_sub(SETTLED_NS);
        let mut snapshot = Snapshot::new();
        let (files, folders) = files(scope)?;
        for (path, file) in files {
            let meta = fs::metadata(&file)?;
            let modified = meta.modified().map_or(0, nanos);
            let size = meta.len();
            let keep = scope.allows(&path) && size <= MAX_KEPT;
            let entry = match last.files.get(&path) {
                Some(entry)
                    if entry.size == size
                        && entry.modified == modified
                        && modified < settled
                        && entry.kept == keep
                        && (!keep || self.blob(&entry.hash).exists()) =>
                {
                    entry.clone()
                }
                _ => self.note(&file, size, modified, keep)?,
            };
            snapshot.insert(path, entry);
        }
        if snapshot != last.files {
            let manifest = Manifest {
                taken,
                files: snapshot,
            };
            write_json(&self.dir.join(MANIFEST), &manifest)?;
            return Ok((manifest.files, folders));
        }
        Ok((snapshot, folders))
    }

    /// Keep what run `run` changed between `before` and `after` in the files
    /// `by_agent` says its agent wrote and `scope` lets it write, and let the
    /// oldest runs go past the last few. Only those can be undone; the rest
    /// changed during the run outside what the agent may write, or by someone
    /// else, such as the user, and are only reported. `folders` are the
    /// project's folders before the run, which an undo leaves, empty or not.
    #[cfg(test)]
    pub(super) fn record(
        &self,
        run: &str,
        before: &Snapshot,
        after: &Snapshot,
        folders: &BTreeSet<String>,
        by_agent: impl Fn(&str) -> bool,
        scope: &Scope,
    ) -> io::Result<Recorded> {
        let (task, recorded) = Self::task(before, after, folders, by_agent, scope);
        self.keep(run, task, &[])?;
        Ok(recorded)
    }

    /// What one task of a run changed between `before` and `after`, as
    /// [`Journal::record`] tells it apart, kept nowhere yet: the run's record
    /// takes it, or it is put back.
    pub(super) fn task(
        before: &Snapshot,
        after: &Snapshot,
        folders: &BTreeSet<String>,
        by_agent: impl Fn(&str) -> bool,
        scope: &Scope,
    ) -> (TaskRecord, Recorded) {
        let (mut agent, others): (Vec<Touched>, Vec<Touched>) = touched(before, after)
            .into_iter()
            .partition(|t| by_agent(&t.path));
        for t in agent.iter_mut().filter(|t| t.before.is_none()) {
            t.made = parents(&t.path)
                .take_while(|folder| !folders.contains(*folder))
                .map(str::to_string)
                .collect();
        }
        let changes = |touched: &[Touched]| {
            touched
                .iter()
                .map(|t| FileChange {
                    path: t.path.clone(),
                    change: t.change(),
                })
                .collect()
        };
        let recorded = Recorded {
            agent: changes(&agent),
            others: changes(&others),
        };
        let undoable = agent
            .into_iter()
            .filter(|t| scope.allows(&t.path))
            .collect();
        (TaskRecord(undoable), recorded)
    }

    /// Add `task` to run `run`'s record: each file keeps its earliest before
    /// and takes the task's after. Once no task is running, as `live`, the
    /// snapshots of those still running, is empty, a file back as it was is
    /// left out; until then it stays, so a task that began after the before
    /// and ends later finds the earliest before to add to. Then let the oldest
    /// runs go past the last few, keeping the contents `live` may yet put back.
    pub(super) fn keep(&self, run: &str, task: TaskRecord, live: &[&Snapshot]) -> io::Result<()> {
        if task.0.is_empty() && !live.is_empty() {
            return Ok(());
        }
        let path = self.record_path(run);
        let mut kept: Vec<Touched> = read_json(&path).unwrap_or_default();
        for t in task.0 {
            match kept.iter_mut().find(|k| k.path == t.path) {
                // A task that began before the one kept, and ended after it.
                Some(k) if t.since < k.since => {
                    k.before = t.before;
                    k.made = t.made;
                    k.since = t.since;
                    k.after = t.after;
                }
                Some(k) => k.after = t.after,
                None => kept.push(t),
            }
        }
        let settled = live.is_empty();
        kept.retain(|t| match (&t.before, &t.after) {
            (Some(b), Some(a)) => !settled || b.hash != a.hash,
            // A file made and taken away again, whose folders an undo still
            // takes away once they are empty.
            (None, None) => !t.made.is_empty(),
            _ => true,
        });
        if kept.is_empty() {
            drop(fs::remove_file(&path));
            if settled {
                drop(fs::remove_file(self.strayed_path(run)));
            }
            return Ok(());
        }
        write_json(&path, &kept)?;
        self.prune(live)
    }

    /// `task` with each file's after noted as it is under `root` now, as a
    /// change made for the task, such as taking its lines out of a file
    /// others wrote too, ends where the file is now. Of the folders a file's
    /// task made, those gone already are left out.
    ///
    /// # Errors
    ///
    /// When a file cannot be read.
    pub(super) fn noted_now(&self, mut task: TaskRecord, root: &Path) -> io::Result<TaskRecord> {
        for t in &mut task.0 {
            let file = root.join(&t.path);
            t.after = match fs::metadata(&file) {
                Ok(meta) => {
                    Some(self.note(&file, meta.len(), meta.modified().map_or(0, nanos), false)?)
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(e),
            };
            t.made.retain(|folder| root.join(folder).is_dir());
        }
        Ok(task)
    }

    /// Put back the files `task` changed under `root`, unless any of them
    /// changed since. Returns the paths put back.
    pub(super) fn put_back(
        &self,
        task: &TaskRecord,
        root: &Path,
    ) -> Result<Vec<String>, UndoError> {
        self.restore(&task.0, &BTreeSet::new(), root)
    }

    /// Put back the files run `run` changed under `root`, unless any of them
    /// changed since. Returns the paths put back.
    pub(super) fn undo(&self, run: &str, root: &Path) -> Result<Vec<String>, UndoError> {
        let record = self.record_path(run);
        let touched: Vec<Touched> = read_json(&record).ok_or(UndoError::Unknown)?;
        let strayed = self.strayed(run);
        let restored = self.restore(&touched, &strayed, root)?;
        fs::remove_file(record).map_err(|e| UndoError::Io(e.to_string()))?;
        drop(fs::remove_file(self.strayed_path(run)));
        Ok(restored)
    }

    /// Note that something other than run `run` changed the project's file at
    /// `path` while it ran, where the run wrote it too: its undo would lose
    /// that change, so it is refused as for a file changed since.
    pub(super) fn stray(&self, run: &str, path: &str) {
        if let Err(e) = add_lines(&self.strayed_path(run), [path]) {
            tracing::warn!("a file changed during a prompt could not be noted: {e}");
        }
    }

    // The files something else changed while run `run` ran.
    fn strayed(&self, run: &str) -> BTreeSet<String> {
        lines_of(&self.strayed_path(run))
    }

    // Put back each of `touched` under `root`, all or none: none when any
    // changed since, is one of `strayed`, or was too large to keep.
    fn restore(
        &self,
        touched: &[Touched],
        strayed: &BTreeSet<String>,
        root: &Path,
    ) -> Result<Vec<String>, UndoError> {
        let changed = changed(touched, strayed, root).map_err(|e| UndoError::Io(e.to_string()))?;
        if !changed.is_empty() {
            return Err(UndoError::Changed(changed));
        }
        let io = |e: io::Error| UndoError::Io(e.to_string());
        for t in touched {
            let file = root.join(&t.path);
            if let Some(entry) = &t.before {
                if let Some(parent) = file.parent() {
                    fs::create_dir_all(parent).map_err(io)?;
                }
                fs::copy(self.blob(&entry.hash), &file).map_err(io)?;
            } else {
                match fs::remove_file(&file) {
                    Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(io(e)),
                    _ => {}
                }
            }
        }
        // The folders the files' runs made, deepest first, as one task may
        // have made a folder that another's files went in. One that still
        // holds something stays.
        let mut made: Vec<&String> = touched.iter().flat_map(|t| &t.made).collect();
        made.sort_by_key(|folder| std::cmp::Reverse(folder.matches('/').count()));
        made.dedup();
        for folder in made {
            drop(fs::remove_dir(root.join(folder)));
        }
        Ok(touched.iter().map(|t| t.path.clone()).collect())
    }

    /// Keep `open`, in place of an older copy of it, until its task is over.
    /// The first copy says when the task began.
    ///
    /// # Errors
    ///
    /// When it cannot be written.
    pub(super) fn open(&self, open: &Open) -> io::Result<()> {
        if self.began(&open.task).is_none() {
            write_json(&self.began_path(&open.task), &now())?;
        }
        write_json(&self.open_path(&open.task), open)
    }

    /// When open task `task` began, in milliseconds since the Unix epoch.
    pub(super) fn began(&self, task: &str) -> Option<u64> {
        read_json(&self.began_path(task))
    }

    /// Task `task` is over: what it changed is kept or put back.
    pub(super) fn shut(&self, task: &str) {
        drop(fs::remove_file(self.open_path(task)));
        drop(fs::remove_file(self.let_path(task)));
        drop(fs::remove_file(self.beside_path(task)));
        drop(fs::remove_file(self.began_path(task)));
    }

    /// Note that the agent of open task `task` was let write the project's
    /// file at `path`, beside its open record, which is too large to write
    /// again for each file.
    pub(super) fn let_write(&self, task: &str, path: &str) {
        if let Err(e) = add_lines(&self.let_path(task), [path]) {
            tracing::warn!("a file a task was let write could not be noted: {e}");
        }
    }

    /// The project's files the agent of open task `task` was let write.
    pub(super) fn let_written(&self, task: &str) -> BTreeSet<String> {
        lines_of(&self.let_path(task))
    }

    /// Note, beside open task `task`, that another task of its prompt
    /// changed the project's files at `paths` as it ended: what `task` holds
    /// of them from before is no longer what they should go back to.
    pub(super) fn beside<'a>(&self, task: &str, paths: impl IntoIterator<Item = &'a str>) {
        if let Err(e) = add_lines(&self.beside_path(task), paths) {
            tracing::warn!("what changed beside a task could not be noted: {e}");
        }
    }

    /// The project's files other tasks changed as they ended while open task
    /// `task` ran.
    pub(super) fn changed_beside(&self, task: &str) -> BTreeSet<String> {
        lines_of(&self.beside_path(task))
    }

    /// Whether run `run`'s record holds the file at `path` as it is under
    /// `root` now, so nothing but the run has changed it. Not so when the
    /// record holds no such file, or it cannot be read.
    pub(super) fn kept_as_now(&self, run: &str, path: &str, root: &Path) -> bool {
        let kept: Vec<Touched> = read_json(&self.record_path(run)).unwrap_or_default();
        kept.iter().find(|t| t.path == path).is_some_and(|t| {
            let after = t.after.as_ref().map(|entry| entry.hash.clone());
            current(&root.join(path)).is_ok_and(|now| now == after)
        })
    }

    /// Whether each file of `task` is under `root` as the task left it, so
    /// putting it back would be refused for none.
    ///
    /// # Errors
    ///
    /// With the files that changed since, or when one cannot be read.
    pub(super) fn unchanged(task: &TaskRecord, root: &Path) -> Result<(), UndoError> {
        let changed =
            changed(&task.0, &BTreeSet::new(), root).map_err(|e| UndoError::Io(e.to_string()))?;
        if changed.is_empty() {
            Ok(())
        } else {
            Err(UndoError::Changed(changed))
        }
    }

    /// Note that run `run`'s prompt runs now.
    pub(super) fn alive(&self, run: &str) {
        let path = self.alive_path(run);
        if let Err(e) = write_json(&path, &nanos(SystemTime::now())) {
            tracing::warn!("when the prompt last ran could not be noted: {e}");
        }
    }

    /// Note that `app` is about to be started for run `run`'s prompt, before
    /// its file is made, so a server that stops from here on finds it.
    ///
    /// # Errors
    ///
    /// When it cannot be written.
    pub(super) fn starting(&self, run: &str, app: &NewApp) -> io::Result<()> {
        write_json(&self.app_path(run), app)
    }

    /// The application started for run `run`'s prompt, while that is not
    /// over: one about to be started may have no file, or half of it.
    pub(super) fn started(&self, run: &str) -> Option<NewApp> {
        read_json(&self.app_path(run))
    }

    /// Run `run`'s prompt is over, so nothing of it is open.
    pub(super) fn over(&self, run: &str) {
        drop(fs::remove_file(self.app_path(run)));
        drop(fs::remove_file(self.alive_path(run)));
        drop(fs::remove_file(self.later_path(run)));
    }

    /// Put off putting run `run`'s open tasks back, from `now`, once more.
    ///
    /// # Errors
    ///
    /// When that cannot be kept, so how often it was put off is not known.
    pub(super) fn put_off_from(&self, run: &str, now: u128) -> io::Result<()> {
        let times = self.put_offs(run) + 1;
        write_json(&self.later_path(run), &(now, times))
    }

    /// Whether putting run `run`'s open tasks back is still put off at `now`.
    /// A time it was put off from that is yet to come, as after the clock was
    /// set back, puts nothing off.
    pub(super) fn put_off(&self, run: &str, now: u128) -> bool {
        read_json::<(u128, u32)>(&self.later_path(run))
            .is_some_and(|(from, _)| from <= now && now < from + PUT_OFF_NS)
    }

    /// How many times putting run `run`'s open tasks back was put off.
    pub(super) fn put_offs(&self, run: &str) -> u32 {
        read_json::<(u128, u32)>(&self.later_path(run)).map_or(0, |(_, times)| times)
    }

    /// The runs with a task still open, or whose prompt an application was
    /// started for, which no prompt running now accounts for when the server
    /// stopped under them.
    pub(super) fn interrupted(&self) -> Vec<String> {
        let mut runs: Vec<String> = list(&self.dir.join(OPEN))
            .unwrap_or_default()
            .iter()
            .filter_map(|path| match path.extension()?.to_str()? {
                "json" => {
                    let open = read_json::<Open>(path)?;
                    Some(open.task.split_once('.')?.0.to_string())
                }
                APP => Some(path.file_stem()?.to_str()?.to_string()),
                _ => None,
            })
            .collect();
        runs.sort();
        runs.dedup();
        runs
    }

    /// Whether every record of a prompt's changes and of an open task reads.
    pub(super) fn reads(&self) -> bool {
        self.unread().is_none()
    }

    /// The first record of a prompt's changes or of an open task that does
    /// not read, or the folder of them that cannot be listed. It may name
    /// contents a prompt still needs, so nothing is let go while it is there.
    pub(super) fn unread(&self) -> Option<PathBuf> {
        let json = |path: &PathBuf| path.extension().is_some_and(|ext| ext == "json");
        let records = self.dir.join(RECORDS);
        let Ok(found) = list(&records) else {
            return Some(records);
        };
        let record = found
            .into_iter()
            .filter(json)
            .find(|path| read_json::<Vec<Touched>>(path).is_none());
        if record.is_some() {
            return record;
        }
        let open = self.dir.join(OPEN);
        let Ok(found) = list(&open) else {
            return Some(open);
        };
        found
            .into_iter()
            .filter(json)
            .find(|path| read_json::<Open>(path).is_none())
    }

    /// The open tasks of run `run`, the last begun first: each is put back
    /// onto what the one before it left.
    pub(super) fn opened(&self, run: &str) -> Vec<Open> {
        let mut open: Vec<Open> = list(&self.dir.join(OPEN))
            .unwrap_or_default()
            .iter()
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .filter_map(|path| read_json::<Open>(path))
            .filter(|open| open.task.split_once('.').is_some_and(|(of, _)| of == run))
            .collect();
        open.sort_by_key(|open| std::cmp::Reverse(open.since));
        open
    }

    /// When run `run`'s prompt last noted that it ran, or `None` when that
    /// cannot be read.
    pub(super) fn last_alive(&self, run: &str) -> Option<u128> {
        read_json(&self.alive_path(run))
    }

    /// Note that run `run`'s prompt last ran at `at`.
    #[cfg(test)]
    #[cfg(unix)]
    pub(super) fn alive_at(&self, run: &str, at: u128) {
        write_json(&self.alive_path(run), &at).unwrap();
    }

    /// Those of the files at `paths` under `root` that changed, or came to
    /// be where they are, after a prompt that last ran at `alive` could have
    /// written them: someone else's doing.
    pub(super) fn later<'a>(
        alive: u128,
        paths: impl Iterator<Item = &'a str>,
        root: &Path,
    ) -> Vec<String> {
        paths
            .filter(|path| {
                fs::metadata(root.join(path))
                    .is_ok_and(|meta| stamped(&meta) > alive + SINCE_ALIVE_NS)
            })
            .map(str::to_string)
            .collect()
    }

    /// The files run `run` changed under `root` that changed again since, or
    /// were too large to keep, so its undo would be refused: none when it can
    /// be undone, or when nothing of it is kept.
    pub(super) fn stale(&self, run: &str, root: &Path) -> Vec<String> {
        read_json::<Vec<Touched>>(&self.record_path(run))
            .and_then(|touched| changed(&touched, &self.strayed(run), root).ok())
            .unwrap_or_default()
    }

    /// Whether run `run` can still be undone.
    pub(super) fn has(&self, run: &str) -> bool {
        self.record_path(run).exists()
    }

    /// The runs that can still be undone.
    pub(super) fn undoable(&self) -> Vec<String> {
        list(&self.dir.join(RECORDS))
            .unwrap_or_default()
            .iter()
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .filter_map(|path| Some(path.file_stem()?.to_str()?.to_string()))
            .collect()
    }

    /// Let go of what an undo of each of `runs` would put back, and of the
    /// contents only they needed. No prompt may be running in the project.
    ///
    /// # Errors
    ///
    /// When a record or contents cannot be removed.
    pub(super) fn forget<'a>(&self, runs: impl IntoIterator<Item = &'a str>) -> io::Result<()> {
        self.whole()?;
        for run in runs {
            // The record first, as an undo does: while it is there, so is the
            // note of what else changed its files, which refuses that undo.
            match fs::remove_file(self.record_path(run)) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
            drop(fs::remove_file(self.strayed_path(run)));
        }
        self.prune(&[])
    }

    // Fail when a folder of the journal's is a link, which nothing here made:
    // what it leads to is someone else's, and is neither listed nor removed.
    fn whole(&self) -> io::Result<()> {
        for name in [RECORDS, BLOBS, OPEN, STRAYED] {
            let path = self.dir.join(name);
            if path.symlink_metadata().is_ok_and(|found| !found.is_dir()) {
                return Err(io::Error::other(format!(
                    "{} is not a folder",
                    path.display()
                )));
            }
        }
        Ok(())
    }

    // Hash the file at `file`, keeping its contents when `kept`.
    fn note(&self, file: &Path, size: u64, modified: u128, kept: bool) -> io::Result<Entry> {
        let hash = hash_file(file)?;
        let blob = self.blob(&hash);
        if kept && !blob.exists() {
            fs::create_dir_all(self.dir.join(BLOBS))?;
            let partial = blob.with_extension("partial");
            fs::copy(file, &partial)?;
            fs::rename(&partial, &blob)?;
        }
        Ok(Entry {
            hash,
            size,
            modified,
            kept,
        })
    }

    // Keep the newest runs, and the contents only they, the last snapshot and
    // the `live` ones still need.
    fn prune(&self, live: &[&Snapshot]) -> io::Result<()> {
        self.prune_past(KEEP_RUNS, live)
    }

    // `prune`, keeping the newest `keep` runs. Nothing goes while a record
    // does not read.
    fn prune_past(&self, keep: usize, live: &[&Snapshot]) -> io::Result<()> {
        if !self.reads() {
            return Ok(());
        }
        let mut runs: Vec<PathBuf> = list(&self.dir.join(RECORDS))?;
        runs.sort_by_key(|path| run_number(path));
        let excess = runs.len().saturating_sub(keep);
        for old in runs.drain(..excess) {
            let strayed = self.strayed_path(&run_number(&old).to_string());
            // The record first, as in `forget`.
            fs::remove_file(old)?;
            drop(fs::remove_file(strayed));
        }
        let mut needed: BTreeSet<String> = BTreeSet::new();
        for run in &runs {
            let touched: Vec<Touched> = read_json(run).unwrap_or_default();
            needed.extend(touched.into_iter().filter_map(|t| Some(t.before?.hash)));
        }
        let manifest: Manifest = read_json(&self.dir.join(MANIFEST)).unwrap_or_default();
        needed.extend(
            manifest
                .files
                .into_values()
                .filter(|entry| entry.kept)
                .map(|entry| entry.hash),
        );
        needed.extend(
            live.iter()
                .flat_map(|snapshot| snapshot.values())
                .map(|entry| entry.hash.clone()),
        );
        // What a task left open by a server that stopped may yet put back.
        for open in list(&self.dir.join(OPEN))? {
            if let Some(open) = read_json::<Open>(&open) {
                needed.extend(open.before.into_values().map(|entry| entry.hash));
            }
        }
        for blob in list(&self.dir.join(BLOBS))? {
            let name = blob.file_name().map(|n| n.to_string_lossy().into_owned());
            if name.is_none_or(|name| !needed.contains(&name)) {
                fs::remove_file(blob)?;
            }
        }
        Ok(())
    }

    fn blob(&self, hash: &str) -> PathBuf {
        self.dir.join(BLOBS).join(hash)
    }

    fn record_path(&self, run: &str) -> PathBuf {
        self.dir.join(RECORDS).join(format!("{run}.json"))
    }

    fn open_path(&self, task: &str) -> PathBuf {
        self.dir.join(OPEN).join(format!("{task}.json"))
    }

    fn let_path(&self, task: &str) -> PathBuf {
        self.dir.join(OPEN).join(format!("{task}.{LET}"))
    }

    fn beside_path(&self, task: &str) -> PathBuf {
        self.dir.join(OPEN).join(format!("{task}.{BESIDE}"))
    }

    fn began_path(&self, task: &str) -> PathBuf {
        self.dir.join(OPEN).join(format!("{task}.{BEGAN}"))
    }

    fn strayed_path(&self, run: &str) -> PathBuf {
        self.dir.join(STRAYED).join(run)
    }

    fn later_path(&self, run: &str) -> PathBuf {
        self.dir.join(OPEN).join(format!("{run}.{LATER}"))
    }

    fn alive_path(&self, run: &str) -> PathBuf {
        self.dir.join(OPEN).join(format!("{run}.{ALIVE}"))
    }

    fn app_path(&self, run: &str) -> PathBuf {
        self.dir.join(OPEN).join(format!("{run}.{APP}"))
    }
}

// Files by their path in the project, each with its path in full.
type Named = Vec<(String, PathBuf)>;

// Every file of the project of `scope` the journal notes, and every folder by
// its path in the project.
fn files(scope: &Scope) -> io::Result<(Named, BTreeSet<String>)> {
    let layout = scope.layout();
    let mut files = scope.top_files();
    let (root, assets) = (layout.root(), layout.assets());
    let mut folders: BTreeSet<String> = std::iter::once(assets)
        .chain(parents(assets))
        .filter(|folder| root.join(folder).is_dir())
        .map(str::to_string)
        .collect();
    match walk(root, &layout.assets_dir(), &mut files, &mut folders) {
        // A new project has no assets folder until something is put in it.
        Err(e) if e.kind() == io::ErrorKind::NotFound && !layout.assets_dir().exists() => {}
        walked => walked?,
    }
    Ok((files, folders))
}

/// The folders above the project's file at `path`, deepest first.
pub(super) fn parents(path: &str) -> impl Iterator<Item = &str> {
    path.char_indices()
        .rev()
        .filter(|&(_, c)| c == '/')
        .map(move |(at, _)| &path[..at])
}

// Add each of `lines` to the file at `path`, one a line.
fn add_lines<'a>(path: &Path, lines: impl IntoIterator<Item = &'a str>) -> io::Result<()> {
    let text: String = lines
        .into_iter()
        .map(|line| serde_json::to_string(line).unwrap_or_default() + "\n")
        .collect();
    if text.is_empty() {
        return Ok(());
    }
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    fs::File::options()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| io::Write::write_all(&mut file, text.as_bytes()))
}

// The lines kept in the file at `path` by `add_lines`, or none.
fn lines_of(path: &Path) -> BTreeSet<String> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

// Those of `touched` that are not under `root` as their run left them, that
// are among `strayed`, or whose contents before it were too large to keep.
fn changed(
    touched: &[Touched],
    strayed: &BTreeSet<String>,
    root: &Path,
) -> io::Result<Vec<String>> {
    let mut changed = Vec::new();
    for t in touched {
        let now = current(&root.join(&t.path))?;
        let after = t.after.as_ref().map(|entry| entry.hash.as_str());
        let unkept = t.before.as_ref().is_some_and(|entry| !entry.kept);
        if now.as_deref() != after || unkept || strayed.contains(&t.path) {
            changed.push(t.path.clone());
        }
    }
    Ok(changed)
}

// The files `before` and `after` disagree on.
fn touched(before: &Snapshot, after: &Snapshot) -> Vec<Touched> {
    let paths: BTreeSet<&String> = before.keys().chain(after.keys()).collect();
    paths
        .into_iter()
        .filter_map(|path| {
            let (b, a) = (before.get(path), after.get(path));
            let same = match (b, a) {
                (Some(b), Some(a)) => b.hash == a.hash,
                (None, None) => true,
                _ => false,
            };
            (!same).then(|| Touched {
                path: path.clone(),
                before: b.cloned(),
                after: a.cloned(),
                made: Vec::new(),
                since: 0,
            })
        })
        .collect()
}

/// What is in the folder `dir` of a project's assets folder, in name order,
/// but for hidden entries.
///
/// # Errors
///
/// When the folder cannot be read.
pub(super) fn authored(dir: &Path) -> io::Result<Vec<fs::DirEntry>> {
    let mut entries: Vec<fs::DirEntry> = fs::read_dir(dir)?.collect::<io::Result<_>>()?;
    entries.retain(|entry| !entry.file_name().to_string_lossy().starts_with('.'));
    entries.sort_by_key(fs::DirEntry::file_name);
    Ok(entries)
}

// Every file under `dir` the journal notes, with its path in `root`.
fn walk(
    root: &Path,
    dir: &Path,
    files: &mut Vec<(String, PathBuf)>,
    folders: &mut BTreeSet<String>,
) -> io::Result<()> {
    for entry in authored(dir)? {
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_dir() {
            if let Ok(inside) = path.strip_prefix(root) {
                folders.insert(slashed(inside));
            }
            walk(root, &path, files, folders)?;
        } else if kind.is_file()
            && let Ok(inside) = path.strip_prefix(root)
        {
            files.push((slashed(inside), path));
        }
    }
    Ok(())
}

// The hash of the file at `file` now, `None` when it is not there.
fn current(file: &Path) -> io::Result<Option<String>> {
    match hash_file(file) {
        Ok(hash) => Ok(Some(hash)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// The hash of the file at `file` now, `None` when it is not there or cannot
/// be read.
pub(super) fn hash_now(file: &Path) -> Option<String> {
    current(file).ok().flatten()
}

/// The hash the journal notes the contents of the file at `file` by.
pub(in crate::api) fn hash_file(file: &Path) -> io::Result<String> {
    let mut input = fs::File::open(file)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = input.read(&mut buffer)?;
        if read == 0 {
            return Ok(hex(&hasher.finalize()));
        }
        hasher.update(&buffer[..read]);
    }
}

/// `bytes` as lowercase hex.
pub(in crate::api) fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push(char::from(DIGITS[usize::from(byte >> 4)]));
        text.push(char::from(DIGITS[usize::from(byte & 0xf)]));
    }
    text
}

// A run's number, from its record's name; runs are numbered as they start.
fn run_number(path: &Path) -> u64 {
    path.file_stem()
        .and_then(|stem| stem.to_str()?.parse().ok())
        .unwrap_or(0)
}

// The files in `dir`, none when it is not there.
fn list(dir: &Path) -> io::Result<Vec<PathBuf>> {
    match fs::read_dir(dir) {
        Ok(entries) => entries.map(|entry| Ok(entry?.path())).collect(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e),
    }
}

// When the file `meta` describes last changed or came to be where it is: the
// later of when its contents were written and when the file itself changed,
// as a file moved or copied in keeps the time of its contents.
fn stamped(meta: &fs::Metadata) -> u128 {
    let modified = meta.modified().map_or(0, nanos);
    #[cfg(unix)]
    let placed = {
        use std::os::unix::fs::MetadataExt;
        let nanos = i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec());
        u128::try_from(nanos).unwrap_or(0)
    };
    #[cfg(not(unix))]
    let placed = meta.created().map_or(0, nanos);
    modified.max(placed)
}

// `time` in nanoseconds since the epoch, or 0 before it.
pub(super) fn nanos(time: SystemTime) -> u128 {
    time.duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos())
}

/// The value in the JSON file at `path`, `None` when it is missing or unreadable.
pub(super) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// Write `value` as JSON to `path`, whole or not at all.
pub(super) fn write_json<T: Serialize>(path: &Path, value: &T) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_vec(value).map_err(io::Error::other)?;
    let partial = path.with_extension("partial");
    fs::write(&partial, text)?;
    fs::rename(partial, path)
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::agent::scope::tests::scope;

    struct Fixture {
        project: TempTree,
        store: TempTree,
    }

    impl Fixture {
        fn new() -> Self {
            let project = TempTree::new();
            project.write("app.jsonl", "[\"AppConfig\",{}]\n");
            project.write("assets/models/crate.glb", "glb");
            project.write("assets/scenes/old.jsonl", "[\"PointLight\",{}]\n");
            Self {
                project,
                store: TempTree::new(),
            }
        }

        fn journal(&self) -> Journal {
            Journal::at(self.store.path().to_path_buf())
        }

        fn root(&self) -> &Path {
            self.project.path()
        }

        fn read(&self, path: &str) -> Option<String> {
            fs::read_to_string(self.project.join(path)).ok()
        }

        // A run that edits the app, adds a scene and removes another.
        fn run(&self, id: &str) -> Vec<FileChange> {
            let journal = self.journal();
            let before = journal.snapshot(&scope(self.root())).unwrap();
            self.project
                .write("app.jsonl", "[\"AppConfig\",{\"name\":\"x\"}]\n");
            self.project.write("assets/scenes/hall.jsonl", "[]\n");
            fs::remove_file(self.project.join("assets/scenes/old.jsonl")).unwrap();
            let after = journal.snapshot(&scope(self.root())).unwrap();
            journal
                .record(
                    id,
                    &before,
                    &after,
                    &BTreeSet::new(),
                    |_| true,
                    &scope(self.root()),
                )
                .unwrap()
                .agent
        }
    }

    #[test]
    fn a_run_records_each_file_it_added_changed_or_removed() {
        let fixture = Fixture::new();
        let mut files = fixture.run("1");
        files.sort_by(|a, b| a.path.cmp(&b.path));
        let changes: Vec<(&str, Change)> =
            files.iter().map(|f| (f.path.as_str(), f.change)).collect();
        assert_eq!(
            changes,
            [
                ("app.jsonl", Change::Changed),
                ("assets/scenes/hall.jsonl", Change::Added),
                ("assets/scenes/old.jsonl", Change::Removed),
            ]
        );
    }

    #[test]
    fn undo_puts_back_what_the_run_changed() {
        let fixture = Fixture::new();
        fixture.run("1");
        let journal = fixture.journal();
        assert!(journal.has("1"));
        let mut restored = journal.undo("1", fixture.root()).unwrap();
        restored.sort();
        assert_eq!(
            restored,
            [
                "app.jsonl",
                "assets/scenes/hall.jsonl",
                "assets/scenes/old.jsonl"
            ]
        );
        assert_eq!(fixture.read("app.jsonl").unwrap(), "[\"AppConfig\",{}]\n");
        assert_eq!(
            fixture.read("assets/scenes/old.jsonl").unwrap(),
            "[\"PointLight\",{}]\n"
        );
        assert!(fixture.read("assets/scenes/hall.jsonl").is_none());
        assert!(!journal.has("1"), "a run is undone once");
        assert_eq!(journal.undo("1", fixture.root()), Err(UndoError::Unknown));
    }

    #[test]
    fn undo_of_a_new_area_takes_its_folder_and_its_include() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        let scope = scope(fixture.root());
        let before = journal.snapshot(&scope).unwrap();
        fixture
            .project
            .write("assets/areas/market/market.jsonl", "");
        fixture.project.write(
            "app.jsonl",
            "[\"AppConfig\",{}]\n[\"Include\",{\"path\":\"assets/areas/market/market.jsonl\"}]\n",
        );
        let after = journal.snapshot(&scope).unwrap();
        journal
            .record("1", &before, &after, &BTreeSet::new(), |_| true, &scope)
            .unwrap();
        journal.undo("1", fixture.root()).unwrap();
        assert_eq!(fixture.read("app.jsonl").unwrap(), "[\"AppConfig\",{}]\n");
        assert!(!fixture.project.join("assets/areas").exists());
        assert!(fixture.project.join("assets/scenes").exists());
    }

    #[test]
    fn undo_leaves_a_folder_that_was_there_before_even_empty() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        let scope = scope(fixture.root());
        fs::create_dir_all(fixture.project.join("assets/areas/empty")).unwrap();
        let before = journal.snapshot(&scope).unwrap();
        let (_, existed) = files(&scope).unwrap();
        assert!(existed.contains("assets/areas/empty"), "{existed:?}");
        fixture.project.write("assets/areas/empty/new/a.jsonl", "");
        let after = journal.snapshot(&scope).unwrap();
        journal
            .record("1", &before, &after, &existed, |_| true, &scope)
            .unwrap();
        journal.undo("1", fixture.root()).unwrap();
        assert!(!fixture.project.join("assets/areas/empty/new").exists());
        assert!(fixture.project.join("assets/areas/empty").is_dir());
    }

    // A change the run then wrote over shows in no file as it is now.
    #[test]
    fn undo_refuses_a_file_something_else_changed_during_the_run() {
        let fixture = Fixture::new();
        fixture.run("1");
        let journal = fixture.journal();
        journal.stray("1", "assets/models/crate.glb");
        // A file the run did not change is not its undo's to refuse for.
        assert!(journal.stale("1", fixture.root()).is_empty());
        journal.stray("1", "app.jsonl");
        assert_eq!(journal.stale("1", fixture.root()), ["app.jsonl"]);
        assert_eq!(
            journal.undo("1", fixture.root()),
            Err(UndoError::Changed(vec!["app.jsonl".into()]))
        );
        assert_eq!(
            fixture.read("app.jsonl").unwrap(),
            "[\"AppConfig\",{\"name\":\"x\"}]\n"
        );
    }

    #[test]
    fn undo_refuses_when_a_file_changed_since_and_changes_nothing() {
        let fixture = Fixture::new();
        fixture.run("1");
        assert!(fixture.journal().stale("1", fixture.root()).is_empty());
        fixture
            .project
            .write("assets/scenes/hall.jsonl", "[\"PointLight\",{}]\n");
        // Said before an undo is asked for, so none is offered.
        assert_eq!(
            fixture.journal().stale("1", fixture.root()),
            ["assets/scenes/hall.jsonl"]
        );
        let refused = fixture.journal().undo("1", fixture.root()).unwrap_err();
        assert_eq!(
            refused,
            UndoError::Changed(vec!["assets/scenes/hall.jsonl".into()])
        );
        assert!(refused.to_string().contains("assets/scenes/hall.jsonl"));
        assert_eq!(
            fixture.read("app.jsonl").unwrap(),
            "[\"AppConfig\",{\"name\":\"x\"}]\n"
        );
    }

    #[test]
    fn hidden_files_are_not_noted() {
        let fixture = Fixture::new();
        fixture.project.write(".git/HEAD", "ref");
        fixture.project.write("assets/scenes/.swap", "s");
        let snapshot = fixture.journal().snapshot(&scope(fixture.root())).unwrap();
        let paths: Vec<&str> = snapshot.keys().map(String::as_str).collect();
        assert_eq!(
            paths,
            [
                "app.jsonl",
                "assets/models/crate.glb",
                "assets/scenes/old.jsonl"
            ]
        );
    }

    #[test]
    fn a_run_that_changed_nothing_keeps_no_record() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        let before = journal.snapshot(&scope(fixture.root())).unwrap();
        let after = journal.snapshot(&scope(fixture.root())).unwrap();
        let recorded = journal
            .record(
                "1",
                &before,
                &after,
                &BTreeSet::new(),
                |_| true,
                &scope(fixture.root()),
            )
            .unwrap();
        assert_eq!(recorded, Recorded::default());
        assert!(!journal.has("1"));
    }

    #[test]
    fn only_the_newest_runs_are_kept_with_the_contents_they_need() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        for run in 1..=KEEP_RUNS + 2 {
            let before = journal.snapshot(&scope(fixture.root())).unwrap();
            fixture
                .project
                .write("app.jsonl", format!("[\"AppConfig\",{{\"n\":{run}}}]\n"));
            let after = journal.snapshot(&scope(fixture.root())).unwrap();
            journal
                .record(
                    &run.to_string(),
                    &before,
                    &after,
                    &BTreeSet::new(),
                    |_| true,
                    &scope(fixture.root()),
                )
                .unwrap();
        }
        assert!(!journal.has("1") && !journal.has("2"));
        assert!(journal.has("3") && journal.has(&(KEEP_RUNS + 2).to_string()));
        let blobs = list(&fixture.store.join(BLOBS)).unwrap().len();
        // One before for each run kept, plus the scene and the latest app; the
        // model is not the agent's to write, so it is never copied.
        assert_eq!(blobs, KEEP_RUNS + 2);
    }

    #[test]
    fn an_edit_within_the_file_times_resolution_is_still_seen() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        let file = fixture.project.join("app.jsonl");
        let stamp = fs::metadata(&file).unwrap().modified().unwrap();
        let before = journal.snapshot(&scope(fixture.root())).unwrap();
        // The same size and the same time, as two quick saves can leave it.
        fixture.project.write("app.jsonl", "[\"AppConfig\",[]]\n");
        fs::File::options()
            .write(true)
            .open(&file)
            .unwrap()
            .set_modified(stamp)
            .unwrap();
        let after = journal.snapshot(&scope(fixture.root())).unwrap();
        assert_ne!(before["app.jsonl"].hash, after["app.jsonl"].hash);
    }

    #[test]
    fn tasks_that_overlap_and_end_out_of_order_undo_to_the_earliest_before() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        let scope = scope(fixture.root());
        let first = journal.snapshot(&scope).unwrap();
        fixture
            .project
            .write("app.jsonl", "[\"AppConfig\",{\"a\":1}]\n");
        let second = journal.snapshot(&scope).unwrap();
        fixture
            .project
            .write("app.jsonl", "[\"AppConfig\",{\"a\":2}]\n");
        let after = journal.snapshot(&scope).unwrap();
        let folders = BTreeSet::new();
        let record = |before: &Snapshot, since: u64| {
            Journal::task(before, &after, &folders, |_| true, &scope)
                .0
                .since(since)
        };
        // The task that began second ends first, which leaves what the first
        // began with.
        journal.keep("1", record(&second, 2), &[&first]).unwrap();
        journal.keep("1", record(&first, 1), &[]).unwrap();
        journal.undo("1", fixture.root()).unwrap();
        assert_eq!(fixture.read("app.jsonl").unwrap(), "[\"AppConfig\",{}]\n");
    }

    #[test]
    fn a_change_the_agent_did_not_write_is_reported_and_never_undone() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        let before = journal.snapshot(&scope(fixture.root())).unwrap();
        fixture.project.write("assets/scenes/hall.jsonl", "[]\n");
        fixture
            .project
            .write("app.jsonl", "[\"AppConfig\",{\"by\":\"user\"}]\n");
        let after = journal.snapshot(&scope(fixture.root())).unwrap();
        let recorded = journal
            .record(
                "1",
                &before,
                &after,
                &BTreeSet::new(),
                |path| path == "assets/scenes/hall.jsonl",
                &scope(fixture.root()),
            )
            .unwrap();
        let paths = |files: &[FileChange]| -> Vec<String> {
            files.iter().map(|f| f.path.clone()).collect()
        };
        assert_eq!(paths(&recorded.agent), ["assets/scenes/hall.jsonl"]);
        assert_eq!(paths(&recorded.others), ["app.jsonl"]);
        assert_eq!(
            journal.undo("1", fixture.root()),
            Ok(vec!["assets/scenes/hall.jsonl".to_string()])
        );
        assert!(fixture.read("app.jsonl").unwrap().contains("user"));
    }

    #[test]
    fn a_file_the_agent_may_not_write_is_not_copied_and_its_change_is_not_undone() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        let scope = scope(fixture.root());
        let before = journal.snapshot(&scope).unwrap();
        assert!(before["app.jsonl"].kept && !before["assets/models/crate.glb"].kept);
        let blob = |entry: &Entry| fixture.store.join(BLOBS).join(&entry.hash);
        assert!(blob(&before["app.jsonl"]).exists());
        assert!(!blob(&before["assets/models/crate.glb"]).exists());
        fixture
            .project
            .write("app.jsonl", "[\"AppConfig\",{\"name\":\"x\"}]\n");
        fixture.project.write("assets/models/crate.glb", "new glb");
        fixture.project.write("assets/notes.txt", "by the user");
        let after = journal.snapshot(&scope).unwrap();
        let recorded = journal
            .record(
                "1",
                &before,
                &after,
                &BTreeSet::new(),
                |path| path != "assets/notes.txt",
                &scope,
            )
            .unwrap();
        let paths = |files: &[FileChange]| -> Vec<String> {
            files.iter().map(|f| f.path.clone()).collect()
        };
        assert_eq!(
            paths(&recorded.agent),
            ["app.jsonl", "assets/models/crate.glb"]
        );
        assert_eq!(paths(&recorded.others), ["assets/notes.txt"]);
        assert_eq!(
            journal.undo("1", fixture.root()),
            Ok(vec!["app.jsonl".to_string()])
        );
        assert_eq!(fixture.read("app.jsonl").unwrap(), "[\"AppConfig\",{}]\n");
        assert_eq!(fixture.read("assets/models/crate.glb").unwrap(), "new glb");
    }

    #[test]
    fn a_snapshot_that_finds_nothing_new_leaves_the_manifest_as_it_was() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        let manifest = fixture.store.join(MANIFEST);
        journal.snapshot(&scope(fixture.root())).unwrap();
        let first = fs::read(&manifest).unwrap();
        journal.snapshot(&scope(fixture.root())).unwrap();
        assert_eq!(fs::read(&manifest).unwrap(), first);
        fixture.project.write("assets/scenes/hall.jsonl", "[]\n");
        journal.snapshot(&scope(fixture.root())).unwrap();
        assert_ne!(fs::read(&manifest).unwrap(), first);
    }

    // While a run's record is there its undo must still be refused over
    // what else changed its files, so the note outlives a record that could
    // not be removed.
    #[test]
    fn a_record_that_cannot_be_removed_keeps_its_note_of_other_changes() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        fixture.run("1");
        journal.stray("1", "app.jsonl");
        // A folder where the record was is not removed as a file.
        let record = journal.record_path("1");
        let kept = fs::read(&record).unwrap();
        fs::remove_file(&record).unwrap();
        fs::create_dir(&record).unwrap();
        assert!(journal.forget(["1"]).is_err());
        // Pruning lets nothing go while a record does not read.
        journal.prune_past(0, &[]).unwrap();
        assert_eq!(journal.strayed("1").len(), 1);

        fs::remove_dir(&record).unwrap();
        fs::write(&record, kept).unwrap();
        journal.forget(["1"]).unwrap();
        assert!(!journal.has("1"));
        assert!(journal.strayed("1").is_empty());
    }

    // Forgetting nothing still lets go of the copies no record needs, which
    // a clear that was cut short leaves.
    #[test]
    fn forgetting_lets_go_of_copies_nothing_needs() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        fixture.run("1");
        let blobs = || list(&fixture.store.join(BLOBS)).unwrap().len();
        let with_record = blobs();
        fs::remove_file(journal.record_path("1")).unwrap();
        assert_eq!(blobs(), with_record);
        journal.forget([]).unwrap();
        assert!(blobs() < with_record);
    }

    // A record cut off as it was written may name contents a prompt needs.
    #[test]
    fn nothing_is_let_go_while_a_record_does_not_read() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        fixture.run("1");
        let blobs = || list(&fixture.store.join(BLOBS)).unwrap().len();
        let kept = blobs();
        for cut in [
            journal.record_path("2"),
            fixture.store.join(OPEN).join("9.1.json"),
        ] {
            fs::create_dir_all(cut.parent().unwrap()).unwrap();
            fs::write(&cut, "[{").unwrap();
            assert_eq!(journal.unread().as_ref(), Some(&cut));
            journal.prune_past(0, &[]).unwrap();
            assert!(journal.has("1"), "{}", cut.display());
            assert_eq!(blobs(), kept);
            fs::remove_file(&cut).unwrap();
        }
        assert!(journal.reads());
        // A folder of records that is no folder cannot be listed.
        let open = fixture.store.join(OPEN);
        fs::remove_dir_all(&open).unwrap();
        fs::write(&open, "").unwrap();
        assert_eq!(journal.unread(), Some(open));
    }

    #[cfg(unix)]
    #[test]
    fn nothing_is_forgotten_through_a_linked_folder() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        fixture.run("1");
        let elsewhere = TempTree::new();
        elsewhere.write("theirs", "kept");
        for name in [BLOBS, RECORDS, OPEN, STRAYED] {
            let folder = fixture.store.join(name);
            fs::create_dir_all(&folder).unwrap();
            let aside = fixture.store.join("aside");
            fs::rename(&folder, &aside).unwrap();
            std::os::unix::fs::symlink(elsewhere.path(), &folder).unwrap();
            assert!(journal.forget(["1"]).is_err(), "{name}");
            fs::remove_file(&folder).unwrap();
            fs::rename(&aside, &folder).unwrap();
        }
        assert!(elsewhere.join("theirs").is_file());
        assert!(journal.has("1"));
    }

    #[test]
    fn hex_is_two_lowercase_digits_a_byte() {
        assert_eq!(hex(&[0x00, 0xab, 0x7f]), "00ab7f");
    }
}
