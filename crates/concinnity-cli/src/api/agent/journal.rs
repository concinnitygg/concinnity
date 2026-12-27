//! Undo for a project that need not be a git repository. Just before a prompt
//! first writes to a file, or deletes or moves it, what the file holds is kept,
//! and before each change what is about to be in it, or that nothing is, is
//! noted, both on the disk before the file changes. So a server killed at any
//! point leaves each file holding something its record knows, and a prompt it
//! cut short is undone as any other is.
//!
//! An undo is all or nothing: it is refused, naming the files, when any holds
//! something the prompt neither found nor left there, or was changed by
//! something else between two of the prompt's writes.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, Read, Write as _};
use std::path::{Path, PathBuf};

use concinnity_host::store::atomic::{create_afresh, replace_durable};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::run::{Change, FileChange};

// How many runs can be undone.
const KEEP_RUNS: usize = 20;

const BLOBS: &str = "blobs";
const RECORDS: &str = "records";

/// What one prompt wrote, a file each.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct Record(Vec<Touched>);

/// A file a prompt wrote, by its path in the project. Contents are named by
/// their hash, and `None` is no file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Touched {
    path: String,
    // What it held before the prompt first wrote it, which is kept.
    before: Option<String>,
    // Each contents the prompt left in it or was about to, the latest last:
    // `None` where it took the file away.
    left: Vec<Option<String>>,
    // Whether something else changed it between two of the prompt's writes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    edited: bool,
    // The folders made for it, deepest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    made: Vec<String>,
    // Its Unix permissions before the prompt first wrote it, so a file the
    // prompt took away comes back as it was, runnable or not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mode: Option<u32>,
    // The tasks that wrote it.
    by: Vec<By>,
}

// What one task did to a file: what it held before the task first wrote it, and
// what the task last left in it, `None` for no file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct By {
    task: String,
    was: Option<String>,
    left: Option<String>,
}

impl Touched {
    // Whether `now`, what the file holds, is something the prompt found or left
    // there.
    fn knows(&self, now: Option<&String>) -> bool {
        self.before.as_ref() == now || self.left.iter().any(|left| left.as_ref() == now)
    }

    /// Whether the file under `root` holds what the prompt last left there.
    pub(super) fn holds_last(&self, root: &Path) -> bool {
        current(&root.join(&self.path)).is_ok_and(|now| self.left.last() == Some(&now))
    }

    // Whether undoing the prompt would lose what something else wrote.
    fn changed(&self, root: &Path) -> io::Result<bool> {
        Ok(self.edited || !self.knows(current(&root.join(&self.path))?.as_ref()))
    }

    // Put `before` back in the file under `root`, or take the file away when
    // there was none, unless something else has just changed it.
    fn put_back(&self, root: &Path, before: Option<&[u8]>) -> Result<(), UndoError> {
        let file = root.join(&self.path);
        let mut changed = false;
        let mut last = |_: &Path| {
            changed = self.changed(root)?;
            if changed {
                return Err(io::Error::other("it has just changed"));
            }
            Ok(())
        };
        let done = match before {
            Some(before) => {
                let placed = place(&file, before, &mut last);
                // Windows keeps no such permissions.
                #[cfg(unix)]
                let placed = placed.and_then(|()| set_mode(&file, self.mode));
                placed
            }
            None => last(&file).and_then(|()| gone(fs::remove_file(&file))),
        };
        done.map_err(|e| {
            if changed {
                UndoError::Stopped(self.path.clone())
            } else {
                UndoError::Io(e.to_string())
            }
        })
    }
}

/// A file one task changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Wrote {
    pub(super) path: String,
    /// Whether there was none before the task.
    pub(super) made: bool,
    /// What the task left in it, by its hash, `None` when it took it away.
    pub(super) hash: Option<String>,
}

impl From<Wrote> for FileChange {
    fn from(wrote: Wrote) -> Self {
        let change = match (wrote.made, &wrote.hash) {
            (true, _) => Change::Added,
            (false, None) => Change::Removed,
            (false, Some(_)) => Change::Changed,
        };
        Self {
            path: wrote.path,
            change,
        }
    }
}

impl Record {
    /// Note that `task` is about to change the file at `path` from `was` to
    /// `left`, making the folders `made` for it, deepest first. Contents are
    /// named by their hash, and `None` is no file.
    pub(super) fn note(
        &mut self,
        task: &str,
        path: &str,
        was: Option<&String>,
        left: Option<&str>,
        made: Vec<String>,
    ) {
        let left = left.map(str::to_string);
        let at = self.0.iter().position(|t| t.path == path);
        let at = at.unwrap_or_else(|| {
            self.0.push(Touched {
                path: path.to_string(),
                before: was.cloned(),
                left: Vec::new(),
                edited: false,
                made: Vec::new(),
                mode: None,
                by: Vec::new(),
            });
            self.0.len() - 1
        });
        let touched = &mut self.0[at];
        touched.edited |= !touched.knows(was);
        touched.left.retain(|kept| *kept != left);
        touched.left.push(left.clone());
        touched.made.extend(made);
        if let Some(by) = touched.by.iter_mut().find(|by| by.task == task) {
            by.left = left;
        } else {
            touched.by.push(By {
                task: task.to_string(),
                was: was.cloned(),
                left,
            });
        }
    }

    /// Note the permissions the file at `path` had before the prompt first
    /// wrote it, `mode`, when it was there then and none are noted yet.
    pub(super) fn keep_mode(&mut self, path: &str, mode: Option<u32>) {
        if let Some(touched) = self.0.iter_mut().find(|t| t.path == path)
            && touched.before.is_some()
            && touched.mode.is_none()
        {
            touched.mode = mode;
        }
    }

    /// What it notes of the file at `path`.
    pub(super) fn of(&self, path: &str) -> Option<&Touched> {
        self.0.iter().find(|touched| touched.path == path)
    }

    /// Note of the file at `path` what `before` does, and nothing when it is
    /// none.
    pub(super) fn restore(&mut self, path: &str, before: Option<Touched>) {
        let at = self.0.iter().position(|touched| touched.path == path);
        match (at, before) {
            (Some(at), Some(before)) => self.0[at] = before,
            (Some(at), None) => drop(self.0.remove(at)),
            (None, before) => self.0.extend(before),
        }
    }

    /// The files of the project at `root` that `task` changed: not one that
    /// holds what it did before the task, as when a write never landed.
    pub(super) fn wrote(&self, root: &Path, task: &str) -> Vec<Wrote> {
        let mut wrote = Vec::new();
        for touched in &self.0 {
            let Some(by) = touched.by.iter().find(|by| by.task == task) else {
                continue;
            };
            let now = current(&root.join(&touched.path)).ok().flatten();
            if by.left != by.was && now != by.was {
                // Of a change that never landed, what the file still holds.
                let hash = if touched.left.contains(&now) {
                    now
                } else {
                    by.left.clone()
                };
                wrote.push(Wrote {
                    path: touched.path.clone(),
                    made: by.was.is_none(),
                    hash,
                });
            }
        }
        wrote
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether the file at `path` is the only one it names.
    pub(super) fn only(&self, path: &str) -> bool {
        self.0.iter().all(|touched| touched.path == path)
    }

    // The contents an undo needs.
    fn needs(&self) -> impl Iterator<Item = &String> {
        self.0.iter().filter_map(|touched| touched.before.as_ref())
    }
}

/// Why a run could not be undone.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum UndoError {
    /// Nothing of it is kept.
    Unknown,
    /// Something else changed these files during or since it.
    Changed(Vec<String>),
    /// Something else changed this file while it was undone, which stopped
    /// there: the files before it are back.
    Stopped(String),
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
            Self::Stopped(path) => write!(
                f,
                "{path} changed while the run was being undone, so the undo stopped there, \
                 with the files before it put back"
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

    /// What run `run` wrote, none when nothing of it is kept.
    pub(super) fn record(&self, run: &str) -> Option<Record> {
        read_json(&self.record_path(run))
    }

    /// Keep `record` as what run `run` wrote, on the disk once this returns.
    ///
    /// # Errors
    ///
    /// When it cannot be written.
    pub(super) fn save(&self, run: &str, record: &Record) -> io::Result<()> {
        let text = serde_json::to_vec(record).map_err(io::Error::other)?;
        replace_durable(&self.record_path(run), &text)
    }

    /// Keep `bytes`, on the disk once this returns, by their hash.
    ///
    /// # Errors
    ///
    /// When they cannot be written.
    pub(super) fn keep(&self, bytes: &[u8]) -> io::Result<()> {
        let blob = self.blob(&hash_of(bytes));
        if blob.exists() {
            return Ok(());
        }
        replace_durable(&blob, bytes)
    }

    /// Put back the files run `run` wrote under `root`, all or none: none when
    /// something else changed any of them. Each is looked at again just before
    /// it is put back, and one changed meanwhile stops the undo there. Returns
    /// the paths put back. One cut short part way can be asked for again.
    pub(super) fn undo(&self, run: &str, root: &Path) -> Result<Vec<String>, UndoError> {
        let io = |e: io::Error| UndoError::Io(e.to_string());
        let Record(touched) = self.record(run).ok_or(UndoError::Unknown)?;
        let changed = changed(&touched, root).map_err(io)?;
        if !changed.is_empty() {
            return Err(UndoError::Changed(changed));
        }
        // Each is read before any is put back, so one that is gone stops it.
        let mut kept = Vec::with_capacity(touched.len());
        for t in &touched {
            let before = t.before.as_ref().map(|hash| fs::read(self.blob(hash)));
            kept.push(before.transpose().map_err(io)?);
        }
        for (t, before) in touched.iter().zip(kept) {
            t.put_back(root, before.as_deref())?;
        }
        // Deepest first, as one task may have made a folder that another's
        // files went in. One that still holds something stays.
        let mut made: Vec<&String> = touched.iter().flat_map(|t| &t.made).collect();
        made.sort_by_key(|folder| std::cmp::Reverse(folder.matches('/').count()));
        for folder in made {
            drop(fs::remove_dir(root.join(folder)));
        }
        self.drop_run(run).map_err(io)?;
        Ok(touched.into_iter().map(|t| t.path).collect())
    }

    /// Let go of what an undo of run `run` would put back.
    ///
    /// # Errors
    ///
    /// When its record cannot be removed.
    pub(super) fn drop_run(&self, run: &str) -> io::Result<()> {
        gone(fs::remove_file(self.record_path(run)))
    }

    /// Clear up beside the files of run `run` under `root` after a server that
    /// stopped while it wrote one: what it had not moved into place yet. The
    /// files themselves are left as they are.
    pub(super) fn clear_partial(&self, run: &str, root: &Path) {
        for touched in self.record(run).unwrap_or_default().0 {
            drop(fs::remove_file(partial_of(&root.join(touched.path))));
        }
    }

    /// Whether every record of a prompt's changes reads.
    pub(super) fn reads(&self) -> bool {
        self.unread().is_none()
    }

    /// The first record of a prompt's changes that does not read, or the folder
    /// of them that cannot be listed. It may name contents a prompt still
    /// needs, so nothing is let go while it is there.
    pub(super) fn unread(&self) -> Option<PathBuf> {
        let records = self.dir.join(RECORDS);
        let Ok(found) = self.records() else {
            return Some(records);
        };
        found
            .into_iter()
            .find(|path| read_json::<Record>(path).is_none())
    }

    /// The files run `run` wrote under `root` that something else changed, so
    /// its undo would be refused: none when it can be undone, or when nothing
    /// of it is kept.
    pub(super) fn stale(&self, run: &str, root: &Path) -> Vec<String> {
        self.record(run)
            .and_then(|record| changed(&record.0, root).ok())
            .unwrap_or_default()
    }

    /// Whether run `run` can still be undone.
    pub(super) fn has(&self, run: &str) -> bool {
        self.record_path(run).exists()
    }

    /// The runs that can still be undone.
    pub(super) fn undoable(&self) -> Vec<String> {
        self.records()
            .unwrap_or_default()
            .iter()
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
            self.drop_run(run)?;
        }
        self.prune()
    }

    /// Keep the newest runs, and the contents only they still need. Nothing
    /// goes while a record does not read. No prompt may be writing in the
    /// project.
    ///
    /// # Errors
    ///
    /// When a record or contents cannot be removed.
    pub(super) fn prune(&self) -> io::Result<()> {
        self.prune_past(KEEP_RUNS)
    }

    // `prune`, keeping the newest `keep` runs.
    fn prune_past(&self, keep: usize) -> io::Result<()> {
        if !self.reads() {
            return Ok(());
        }
        self.whole()?;
        let mut runs = self.records()?;
        runs.sort_by_key(|path| run_number(path));
        let excess = runs.len().saturating_sub(keep);
        for old in runs.drain(..excess) {
            fs::remove_file(old)?;
        }
        let mut needed: BTreeSet<String> = BTreeSet::new();
        for run in &runs {
            let record: Record = read_json(run).unwrap_or_default();
            needed.extend(record.needs().cloned());
        }
        for blob in list(&self.dir.join(BLOBS))? {
            let name = blob.file_name().map(|n| n.to_string_lossy().into_owned());
            if name.is_none_or(|name| !needed.contains(&name)) {
                fs::remove_file(blob)?;
            }
        }
        Ok(())
    }

    // Fail when a folder of the journal's is a link, which nothing here made:
    // what it leads to is someone else's, and is neither listed nor removed.
    fn whole(&self) -> io::Result<()> {
        for name in [RECORDS, BLOBS] {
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

    // The file of each run's record.
    fn records(&self) -> io::Result<Vec<PathBuf>> {
        let mut found = list(&self.dir.join(RECORDS))?;
        found.retain(|path| path.extension().is_some_and(|ext| ext == "json"));
        Ok(found)
    }

    fn blob(&self, hash: &str) -> PathBuf {
        self.dir.join(BLOBS).join(hash)
    }

    fn record_path(&self, run: &str) -> PathBuf {
        self.dir.join(RECORDS).join(format!("{run}.json"))
    }
}

// The files of `touched` under `root` that something else changed.
fn changed(touched: &[Touched], root: &Path) -> io::Result<Vec<String>> {
    let mut paths = Vec::new();
    for t in touched {
        if t.changed(root)? {
            paths.push(t.path.clone());
        }
    }
    Ok(paths)
}

// `removed`, where a file that was not there is as good as gone.
fn gone(removed: io::Result<()>) -> io::Result<()> {
    match removed {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Put `bytes` in the project's file at `file`, making the folders it needs: the
/// whole file is written beside it, under a hidden name, and moved over it with
/// its permissions, so it is never seen, or left, half written. `last` is asked
/// just before the move, and stops it when it fails.
///
/// # Errors
///
/// When `last` fails, or the file cannot be written, as one that is read-only
/// cannot.
pub(super) fn place(
    file: &Path,
    bytes: &[u8],
    last: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<()> {
    if let Some(parent) = file.parent() {
        fs::create_dir_all(parent)?;
    }
    let permissions = match fs::metadata(file) {
        Ok(meta) => {
            // A move would write over a file that cannot be written.
            File::options().append(true).open(file)?;
            Some(meta.permissions())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e),
    };
    let partial = partial_of(file);
    let written = create_afresh(&partial, File::options().write(true)).and_then(|mut out| {
        out.write_all(bytes)?;
        if let Some(permissions) = permissions {
            out.set_permissions(permissions)?;
        }
        out.sync_all()
    });
    written
        .and_then(|()| last(file))
        .and_then(|()| fs::rename(&partial, file))
        .inspect_err(|_| drop(fs::remove_file(&partial)))
}

// Give the file at `file` the Unix permissions `mode`, when there are some.
#[cfg(unix)]
fn set_mode(file: &Path, mode: Option<u32>) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    match mode {
        Some(mode) => fs::set_permissions(file, fs::Permissions::from_mode(mode)),
        None => Ok(()),
    }
}

/// The end of the name of a file a write has not yet moved into place.
pub(super) const PARTIAL: &str = ".cn-partial";

// Where the file at `file` is written before it is moved into place.
fn partial_of(file: &Path) -> PathBuf {
    let name = file.file_name().unwrap_or_default().to_string_lossy();
    file.with_file_name(format!(".{name}{PARTIAL}"))
}

/// The folders above the project's file at `path`, deepest first.
pub(super) fn parents(path: &str) -> impl Iterator<Item = &str> {
    path.char_indices()
        .rev()
        .filter(|&(_, c)| c == '/')
        .map(move |(at, _)| &path[..at])
}

// The hash of the file at `file` now, `None` when it is not there.
fn current(file: &Path) -> io::Result<Option<String>> {
    match hash_file(file) {
        Ok(hash) => Ok(Some(hash)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// The hash `bytes` are kept by.
pub(super) fn hash_of(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// The hash the journal notes the contents of the file at `file` by.
pub(in crate::api) fn hash_file(file: &Path) -> io::Result<String> {
    let mut input = File::open(file)?;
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

    use super::super::scope::tests::scope;
    use super::super::writes::{Change, Writes};
    use super::*;

    const APP: &str = "app.jsonl";
    const NEW: &str = "assets/areas/market/market.jsonl";

    struct Fixture {
        project: TempTree,
        store: TempTree,
    }

    impl Fixture {
        fn new() -> Self {
            let project = TempTree::new();
            project.write(APP, "app\n");
            Self {
                project,
                store: TempTree::new(),
            }
        }

        fn root(&self) -> &Path {
            self.project.path()
        }

        fn journal(&self) -> Journal {
            Journal::at(self.store.path().to_path_buf())
        }

        fn writes(&self, run: &str) -> Writes {
            Writes::new(self.journal(), run, scope(self.root()))
        }

        // Run `run` has task `RUN.1` add to the application's file.
        fn adds(&self, run: &str) {
            let task = format!("{run}.1");
            let writes = self.writes(run);
            writes.rewrite(&task, APP, |text| text + run).unwrap();
        }

        fn app(&self) -> String {
            fs::read_to_string(self.project.join(APP)).unwrap()
        }

        fn blobs(&self) -> usize {
            list(&self.store.join(BLOBS)).unwrap().len()
        }
    }

    fn changed_files(paths: &[&str]) -> Result<Vec<String>, UndoError> {
        Err(UndoError::Changed(
            paths.iter().map(ToString::to_string).collect(),
        ))
    }

    #[test]
    fn an_undo_puts_back_every_file_and_folder_all_tasks_wrote() {
        let fixture = Fixture::new();
        let writes = fixture.writes("1");
        writes.make("1.1", NEW, "").unwrap();
        writes.rewrite("1.1", APP, |text| text + "one\n").unwrap();
        writes.rewrite("1.2", APP, |text| text + "two\n").unwrap();
        let paths = |task: &str| -> Vec<(String, bool)> {
            let wrote = writes.wrote(task).into_iter();
            wrote.map(|wrote| (wrote.path, wrote.made)).collect()
        };
        assert_eq!(paths("1.1"), [(NEW.into(), true), (APP.into(), false)]);
        assert_eq!(paths("1.2"), [(APP.into(), false)]);
        // Read back from the disk, as after a restart.
        let journal = fixture.journal();
        assert_eq!(journal.undoable(), ["1"]);
        assert!(journal.stale("1", fixture.root()).is_empty());
        assert_eq!(journal.undo("1", fixture.root()).unwrap(), [NEW, APP]);
        assert_eq!(fixture.app(), "app\n");
        assert!(!fixture.project.join("assets").exists());
        assert_eq!(journal.undo("1", fixture.root()), Err(UndoError::Unknown));
    }

    // What the record knows before each write is what a kill at any point of it
    // leaves.
    #[test]
    fn a_write_that_never_landed_is_undone_all_the_same() {
        let fixture = Fixture::new();
        let journal = fixture.journal();
        let hash = |text: &str| hash_of(text.as_bytes());
        journal.keep(b"app\n").unwrap();
        let mut record = Record::default();
        record.note(
            "1.1",
            APP,
            Some(&hash("app\n")),
            Some(&hash("one\n")),
            Vec::new(),
        );
        record.note("1.1", NEW, None, Some(&hash("new\n")), Vec::new());
        journal.save("1", &record).unwrap();
        fixture
            .project
            .write("assets/areas/market/.market.jsonl.cn-partial", "ne");
        assert!(record.wrote(fixture.root(), "1.1").is_empty());
        assert!(journal.stale("1", fixture.root()).is_empty());
        // The first landed, and a second one did not.
        fixture.project.write(APP, "one\n");
        record.note(
            "1.1",
            APP,
            Some(&hash("one\n")),
            Some(&hash("two\n")),
            Vec::new(),
        );
        journal.save("1", &record).unwrap();
        let wrote = record.wrote(fixture.root(), "1.1");
        assert_eq!(wrote.len(), 1);
        assert_eq!(wrote[0].hash, Some(hash("one\n")), "what the file holds");
        journal.clear_partial("1", fixture.root());
        let left = fs::read_dir(fixture.project.join("assets/areas/market"));
        assert_eq!(left.unwrap().count(), 0);
        journal.undo("1", fixture.root()).unwrap();
        assert_eq!(fixture.app(), "app\n");
    }

    #[test]
    fn an_undo_is_refused_whole_when_something_else_changed_a_file() {
        let fixture = Fixture::new();
        let writes = fixture.writes("1");
        writes.make("1.1", NEW, "new\n").unwrap();
        writes.rewrite("1.1", APP, |text| text + "one\n").unwrap();
        let undo = || fixture.journal().undo("1", fixture.root());
        // Since the prompt last wrote it.
        fixture.project.write(NEW, "by hand\n");
        assert_eq!(undo(), changed_files(&[NEW]));
        assert_eq!(fixture.app(), "app\none\n");
        fs::remove_file(fixture.project.join(APP)).unwrap();
        assert_eq!(undo(), changed_files(&[NEW, APP]));
        // Between two of its writes, which the file no longer shows.
        fixture.project.write(NEW, "new\n");
        fixture.project.write(APP, "by hand\n");
        writes.rewrite("1.2", APP, |_| "two\n".to_string()).unwrap();
        assert_eq!(undo(), changed_files(&[APP]));
        assert_eq!(fixture.journal().stale("1", fixture.root()), [APP]);
    }

    // As one saved once the undo has looked at every file.
    #[test]
    fn a_file_changed_while_it_is_undone_is_neither_replaced_nor_removed() {
        let fixture = Fixture::new();
        let writes = fixture.writes("1");
        writes.make("1.1", NEW, "new\n").unwrap();
        writes.rewrite("1.1", APP, |text| text + "one\n").unwrap();
        let Record(touched) = fixture.journal().record("1").unwrap();
        for path in [NEW, APP] {
            fixture.project.write(path, "by hand\n");
        }
        let undo = [(&touched[0], None), (&touched[1], Some(&b"app\n"[..]))];
        for (t, before) in undo {
            let stopped = Err(UndoError::Stopped(t.path.clone()));
            assert_eq!(t.put_back(fixture.root(), before), stopped);
            let held = fs::read_to_string(fixture.project.join(&t.path)).unwrap();
            assert_eq!(held, "by hand\n");
        }
        let left = fs::read_dir(fixture.root()).unwrap().count();
        assert_eq!(left, 2, "nothing is left beside them");
    }

    #[test]
    fn an_undo_whose_kept_contents_are_gone_changes_nothing() {
        let fixture = Fixture::new();
        let writes = fixture.writes("1");
        writes.make("1.1", NEW, "new\n").unwrap();
        writes.rewrite("1.1", APP, |text| text + "one\n").unwrap();
        fs::remove_dir_all(fixture.store.join(BLOBS)).unwrap();
        let undone = fixture.journal().undo("1", fixture.root());
        assert!(matches!(undone, Err(UndoError::Io(_))), "{undone:?}");
        assert!(fixture.project.join(NEW).exists());
        assert!(fixture.journal().has("1"));
    }

    #[test]
    fn the_newest_runs_and_only_their_contents_are_kept() {
        let fixture = Fixture::new();
        for run in ["8", "9", "10"] {
            fixture.adds(run);
        }
        let journal = fixture.journal();
        assert_eq!(fixture.blobs(), 3);
        journal.prune_past(2).unwrap();
        assert!(!journal.has("8") && journal.has("9") && journal.has("10"));
        assert_eq!(fixture.blobs(), 2);
        journal.forget(["9"]).unwrap();
        assert_eq!(fixture.blobs(), 1);
        // Nothing goes while a record does not read.
        fixture.store.write("records/11.json", "{");
        journal.forget(["10"]).unwrap();
        assert_eq!(fixture.blobs(), 1);
        assert_eq!(
            journal.unread(),
            Some(fixture.store.join("records/11.json"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_folder_of_the_journal_is_never_cleared() {
        let fixture = Fixture::new();
        fixture.adds("1");
        let elsewhere = TempTree::new();
        elsewhere.write("mine", "");
        let blobs = fixture.store.join(BLOBS);
        fs::remove_dir_all(&blobs).unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), &blobs).unwrap();
        assert!(fixture.journal().forget(["1"]).is_err());
        assert!(fixture.journal().prune().is_err());
        assert!(elsewhere.join("mine").exists());
    }

    #[test]
    fn an_agents_change_is_undone_by_the_bytes_that_were_there() {
        let fixture = Fixture::new();
        let bytes = b"\xef\xbb\xbfapp\r\nno end";
        fs::write(fixture.project.join(APP), bytes).unwrap();
        let writes = fixture.writes("1");
        writes.saw(1, APP, hash_of(bytes));
        let change = Change::Whole("mine\n".to_string());
        writes.admit(1, "1.1");
        let app = fixture.project.join(APP);
        writes.change(1, &app, change).unwrap();
        fixture.journal().undo("1", fixture.root()).unwrap();
        assert_eq!(fs::read(fixture.project.join(APP)).unwrap(), bytes);
    }
}
