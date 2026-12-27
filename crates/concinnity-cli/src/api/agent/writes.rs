//! Every write to the project a prompt makes, its agents' and the server's own,
//! made here one at a time. Each is noted for the prompt's undo before the file
//! changes, and refused when it cannot be. The file is compared just before with
//! what the agent last saw of it, so a write over what it has not seen is
//! refused, and with what the prompt last left there, so a change something
//! else made is never undone with the prompt's.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use super::files::replaced;
use super::journal::{Journal, Record, Wrote, hash_of, parents, place};

/// A change an agent asks to make to one file.
#[derive(Clone, Debug)]
pub(in crate::api) enum Change {
    /// The whole file, as this.
    Whole(String),
    /// `new` in place of `old`: in the one place it is, or in each with `all`.
    Part { old: String, new: String, all: bool },
}

/// A change made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::api) struct Written {
    /// The file, as the project names it.
    pub(super) path: String,
    /// How many places it replaced, none for a whole file.
    pub(super) replaced: usize,
}

/// The writes of one prompt.
pub(super) struct Writes {
    journal: Journal,
    // The prompt's number, and the project's folder.
    run: String,
    root: PathBuf,
    record: Record,
    // What each agent, by its number, last saw in each file, by its hash.
    seen: BTreeMap<(u32, String), String>,
    // How many it has made.
    made: usize,
}

impl Writes {
    /// The writes of prompt `run` in the project at `root`, noted in `journal`.
    pub(super) fn new(journal: Journal, run: &str, root: &Path) -> Self {
        Self {
            journal,
            run: run.to_string(),
            root: root.to_path_buf(),
            record: Record::default(),
            seen: BTreeMap::new(),
            made: 0,
        }
    }

    pub(super) fn journal(&self) -> &Journal {
        &self.journal
    }

    /// How many it has made.
    pub(super) fn made(&self) -> usize {
        self.made
    }

    /// The files task `task` changed.
    pub(super) fn wrote(&self, task: &str) -> Vec<Wrote> {
        self.record.wrote(&self.root, task)
    }

    /// Whether the prompt wrote no file but the one at `path`.
    pub(super) fn only(&self, path: &str) -> bool {
        self.record.only(path)
    }

    /// Agent `agent` read the file at `path`, which held what hashes to `hash`.
    pub(super) fn saw(&mut self, agent: u32, path: &str, hash: String) {
        self.seen.insert((agent, path.to_string()), hash);
    }

    /// Make `change` to the file at `path` for agent `agent` of task `task`.
    ///
    /// # Errors
    ///
    /// Why it was not made: the agent has not read what the file holds, the
    /// text to replace is not there, or the file cannot be read, noted or
    /// written.
    pub(super) fn change(
        &mut self,
        agent: u32,
        task: &str,
        path: &str,
        change: Change,
    ) -> Result<Written, String> {
        let now = held(&self.root.join(path)).map_err(|e| format!("{path}: {e}"))?;
        let hash = now.as_deref().map(hash_of);
        self.has_seen(agent, path, now.as_deref(), hash.as_ref())?;
        let (text, replaced) = match change {
            Change::Whole(text) => (text, 0),
            Change::Part { old, new, all } => {
                let now = now.ok_or_else(|| format!("{path} is not there"))?;
                replaced(now, &old, &new, all).map_err(|e| format!("{path}: {e}"))?
            }
        };
        self.put(task, path, hash.as_ref(), text.as_bytes())
            .map_err(|e| format!("{path}: {e}"))?;
        self.saw(agent, path, hash_of(text.as_bytes()));
        Ok(Written {
            path: path.to_string(),
            replaced,
        })
    }

    // Refuse a change to the file at `path`, which holds `now` with the hash
    // `hash`, that is not as agent `agent` last read or wrote it. There is
    // nothing to lose where there is no file, nor in an empty one it never read,
    // such as a new area's index.
    fn has_seen(
        &self,
        agent: u32,
        path: &str,
        now: Option<&[u8]>,
        hash: Option<&String>,
    ) -> Result<(), String> {
        let why = match self.seen.get(&(agent, path.to_string())) {
            _ if now.is_none() => return Ok(()),
            None if now.is_some_and(<[u8]>::is_empty) => return Ok(()),
            seen if seen == hash => return Ok(()),
            Some(_) => "has changed since you last read or wrote it; read it again",
            None => "is there already and you have not read it; read it",
        };
        Err(format!("{path} {why} before you change it"))
    }

    /// Make the file at `path`, where none may be, holding `text`, for `task`.
    ///
    /// # Errors
    ///
    /// When something is there, a link included, or it cannot be noted or
    /// written.
    pub(super) fn make(&mut self, task: &str, path: &str, text: &str) -> io::Result<()> {
        if self.root.join(path).symlink_metadata().is_ok() {
            return Err(io::ErrorKind::AlreadyExists.into());
        }
        self.put(task, path, None, text.as_bytes())
    }

    /// Write the text file at `path` as `change` makes its text, for `task`.
    ///
    /// # Errors
    ///
    /// When it is not a text file, or cannot be noted or written.
    pub(super) fn rewrite(
        &mut self,
        task: &str,
        path: &str,
        change: impl FnOnce(String) -> String,
    ) -> io::Result<()> {
        let text = fs::read_to_string(self.root.join(path))?;
        let hash = hash_of(text.as_bytes());
        self.put(task, path, Some(&hash), change(text).as_bytes())
    }

    // Put `bytes` in the file at `path`, which holds what hashes to `was`, for
    // `task`: what it held is kept if the prompt never wrote it, then what it
    // is about to hold is noted, then it is written.
    fn put(
        &mut self,
        task: &str,
        path: &str,
        was: Option<&String>,
        bytes: &[u8],
    ) -> io::Result<()> {
        let hash = hash_of(bytes);
        if was == Some(&hash) {
            return Ok(());
        }
        let file = self.root.join(path);
        let unchanged = |file: &Path| match held(file)?.as_deref().map(hash_of) {
            now if now.as_ref() == was => Ok(()),
            _ => Err(io::Error::other("it has just changed; read it again")),
        };
        let mut record = self.record.clone();
        let made: Vec<String> = parents(path)
            .take_while(|folder| !self.root.join(folder).exists())
            .map(str::to_string)
            .collect();
        record.note(task, path, was, &hash, made.clone());
        let noted = self
            .keep_before(path, &file, was)
            .and_then(|()| self.journal.save(&self.run, &record));
        noted.map_err(|e| {
            io::Error::new(e.kind(), format!("it could not be kept for an undo: {e}"))
        })?;
        let before = std::mem::replace(&mut self.record, record);
        place(&file, bytes, unchanged).inspect_err(|_| self.unwritten(before, &made))?;
        self.made += 1;
        Ok(())
    }

    // The last write never landed: what the prompt wrote is as in `before`, and
    // the folders `made` for it go.
    fn unwritten(&mut self, before: Record, made: &[String]) {
        for folder in made {
            drop(fs::remove_dir(self.root.join(folder)));
        }
        let kept = if before.is_empty() {
            self.journal.drop_run(&self.run)
        } else {
            self.journal.save(&self.run, &before)
        };
        self.record = before;
        if let Err(e) = kept {
            tracing::warn!("a write that failed is still noted for an undo: {e}");
        }
    }

    // Keep what the file at `file` holds, `was` by its hash, unless the prompt
    // has written it.
    fn keep_before(&self, path: &str, file: &Path, was: Option<&String>) -> io::Result<()> {
        if was.is_none() || self.record.names(path) {
            return Ok(());
        }
        let bytes = fs::read(file)?;
        if Some(&hash_of(&bytes)) != was {
            return Err(io::Error::other("it has just changed; read it again"));
        }
        self.journal.keep(&bytes)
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
    use concinnity_testing::TempTree;

    use super::super::journal::UndoError;
    use super::*;

    /// The writes of prompt 1 in the project at `root`, whose journal is in a
    /// hidden folder there.
    pub(in crate::api::agent) fn writes(root: &Path) -> Writes {
        Writes::new(Journal::at(root.join(".journal")), "1", root)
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
    fn read(writes: &mut Writes, tree: &TempTree) {
        writes.saw(1, FILE, hash_of(text(tree, FILE).as_bytes()));
    }

    #[test]
    fn a_file_is_changed_only_as_the_agent_last_saw_it() {
        let tree = TempTree::new();
        tree.write(FILE, "one\n");
        let mut writes = writes(tree.path());
        let write = |writes: &mut Writes, agent: u32, text: &str| {
            writes.change(agent, "1.1", FILE, whole(text))
        };
        let unread = write(&mut writes, 1, "two\n").unwrap_err();
        assert!(unread.contains("have not read it"), "{unread}");
        read(&mut writes, &tree);
        write(&mut writes, 1, "two\n").unwrap();
        // What it wrote it has seen, and another agent has not.
        write(&mut writes, 1, "three\n").unwrap();
        write(&mut writes, 2, "four\n").unwrap_err();
        tree.write(FILE, "by hand\n");
        let stale = write(&mut writes, 1, "five\n").unwrap_err();
        assert!(stale.contains("read it again"), "{stale}");
        assert_eq!(text(&tree, FILE), "by hand\n");
        // An edit is held to the same, even where its text is still there.
        let edit = |writes: &mut Writes, agent, old: &str, new: &str| {
            writes.change(agent, "1.1", FILE, part(old, new))
        };
        let stale = edit(&mut writes, 1, "by", "from").unwrap_err();
        assert!(stale.contains("read it again"), "{stale}");
        let unread = edit(&mut writes, 3, "by", "from").unwrap_err();
        assert!(unread.contains("have not read it"), "{unread}");
        assert_eq!(text(&tree, FILE), "by hand\n");
        read(&mut writes, &tree);
        edit(&mut writes, 1, "by", "from").unwrap();
        assert_eq!(text(&tree, FILE), "from hand\n");
        write(&mut writes, 1, "five\n").unwrap();
        // The undo would still lose what was written by hand.
        let refused = writes.journal().undo("1", tree.path());
        assert_eq!(refused, Err(UndoError::Changed(vec![FILE.into()])));
        assert_eq!(text(&tree, FILE), "five\n");
    }

    #[test]
    fn an_empty_file_needs_no_read_and_a_missing_one_cannot_be_edited() {
        let tree = TempTree::new();
        tree.write(FILE, "");
        let mut writes = writes(tree.path());
        writes.change(1, "1.1", FILE, whole("one\n")).unwrap();
        let missing = writes.change(1, "1.1", "assets/b.jsonl", part("a", "b"));
        assert_eq!(missing, Err("assets/b.jsonl is not there".to_string()));
    }

    #[test]
    fn a_write_that_cannot_be_noted_is_not_made() {
        let tree = TempTree::new();
        tree.write(FILE, "one\n");
        // A file is where the journal's folder goes.
        tree.write(".journal", "");
        let mut writes = writes(tree.path());
        read(&mut writes, &tree);
        let refused = writes.change(1, "1.1", FILE, whole("two\n")).unwrap_err();
        assert!(
            refused.contains("could not be kept for an undo"),
            "{refused}"
        );
        let refused = writes.make("1.1", "assets/new/b.jsonl", "").unwrap_err();
        assert!(refused.to_string().contains("undo"), "{refused}");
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
        let mut writes = writes(tree.path());
        read(&mut writes, &tree);
        writes.change(1, "1.1", FILE, whole("two\n")).unwrap_err();
        assert_eq!(text(&tree, FILE), "one\n");
        assert!(!writes.journal().has("1"));
        mode(0o640);
        writes.change(1, "1.1", FILE, whole("two\n")).unwrap();
        let kept = fs::metadata(tree.join(FILE)).unwrap().permissions().mode();
        assert_eq!(kept & 0o777, 0o640);
        writes.journal().undo("1", tree.path()).unwrap();
        assert_eq!(text(&tree, FILE), "one\n");
        let left = fs::read_dir(tree.join("assets")).unwrap().count();
        assert_eq!(left, 1, "nothing is left beside it");
    }
}
