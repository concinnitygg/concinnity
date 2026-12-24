//! What a running prompt last left in the files it wrote, so a change
//! something else makes to one of them meanwhile, such as the user saving it,
//! is seen: the prompt's undo would lose that change, so it is refused.
//!
//! A file is looked at just before an agent writes it, once its write is
//! done, and whenever a task begins or ends. A change made in the moment
//! between an agent's write and the word that it is done is taken for the
//! agent's.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use super::journal::hash_now;

/// The files a prompt wrote, each as it last left it.
pub(super) struct Left {
    // The project's folder.
    root: PathBuf,
    // Each file's hash as the prompt last left it, `None` for no file.
    files: BTreeMap<String, Option<String>>,
    // The files an agent was let write whose write is not known to be done:
    // the task, and the request the write was let under. What is in one is
    // not known meanwhile.
    writing: BTreeMap<String, (String, String)>,
}

impl Left {
    pub(super) fn of(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            files: BTreeMap::new(),
            writing: BTreeMap::new(),
        }
    }

    /// Task `task`'s agent is let write the file at `path` under `request`:
    /// whether something else changed the file since the prompt left it, or,
    /// where the prompt has not written it yet, since the task began with it
    /// as `began`, `None` for no file.
    pub(super) fn let_write(
        &mut self,
        path: &str,
        task: &str,
        request: &str,
        began: Option<&str>,
    ) -> bool {
        let writing = (task.to_string(), request.to_string());
        if self.writing.insert(path.to_string(), writing).is_some() {
            return false;
        }
        let now = hash_now(&self.root.join(path));
        let left = self.files.get(path).map_or(began, Option::as_deref);
        left != now.as_deref()
    }

    /// The write task `task`'s agent was let make under `request` is done.
    pub(super) fn done(&mut self, task: &str, request: &str) {
        let path = self
            .writing
            .iter()
            .find(|(_, (t, r))| t == task && r == request)
            .map(|(path, _)| path.clone());
        if let Some(path) = path {
            self.written(&path);
        }
    }

    /// The write an agent was let make to the file at `path` is done.
    pub(super) fn written(&mut self, path: &str) {
        if self.writing.remove(path).is_some() {
            self.now(path);
        }
    }

    /// Task `task` is over: a write of its agent's not known to be done is
    /// taken as done.
    pub(super) fn over(&mut self, task: &str) {
        let open: Vec<String> = self
            .writing
            .iter()
            .filter(|(_, (t, _))| t == task)
            .map(|(path, _)| path.clone())
            .collect();
        for path in open {
            self.written(&path);
        }
    }

    /// The files something else changed since the prompt left them, each
    /// taken as it is now, so it is told once.
    pub(super) fn strayed(&mut self) -> Vec<String> {
        let mut strayed = Vec::new();
        for (path, left) in &mut self.files {
            if self.writing.contains_key(path) {
                continue;
            }
            let now = hash_now(&self.root.join(path));
            if *left != now {
                *left = now;
                strayed.push(path.clone());
            }
        }
        strayed
    }

    /// The server wrote for the prompt, the files at `more` among others:
    /// each file is left as it is now.
    pub(super) fn settle<'a>(&mut self, more: impl IntoIterator<Item = &'a str>) {
        for path in more {
            self.files.entry(path.to_string()).or_default();
        }
        drop(self.strayed());
    }

    // Leave the file at `path` as it is now.
    fn now(&mut self, path: &str) {
        let now = hash_now(&self.root.join(path));
        self.files.insert(path.to_string(), now);
    }
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    #[test]
    fn a_file_changed_before_an_agent_writes_it_again_has_strayed() {
        let tree = TempTree::new();
        let mut left = Left::of(tree.path());
        // The first write of a file compares it with what its task began with.
        assert!(!left.let_write("a.jsonl", "1.1", "r1", None));
        tree.write("a.jsonl", "one\n");
        left.done("1.1", "r1");
        assert!(!left.let_write("a.jsonl", "1.1", "r2", None));
        tree.write("a.jsonl", "two\n");
        left.done("1.1", "r2");
        tree.write("a.jsonl", "mine\n");
        assert!(left.let_write("a.jsonl", "1.2", "r1", None));
        tree.write("b.jsonl", "mine\n");
        let began = hash_now(&tree.path().join("b.jsonl"));
        assert!(left.let_write("b.jsonl", "1.2", "r2", None));
        left.done("1.2", "r2");
        tree.write("c.jsonl", "mine\n");
        assert!(!left.let_write("c.jsonl", "1.2", "r3", began.as_deref()));
    }

    #[test]
    fn a_file_is_not_looked_at_while_its_write_is_not_known_done() {
        let tree = TempTree::new();
        let mut left = Left::of(tree.path());
        tree.write("a.jsonl", "one\n");
        left.settle(["a.jsonl"]);
        assert!(!left.let_write("a.jsonl", "1.1", "r1", None));
        tree.write("a.jsonl", "two\n");
        assert!(left.strayed().is_empty());
        // A second write before the first is known done compares nothing.
        assert!(!left.let_write("a.jsonl", "1.1", "r2", None));
        left.over("1.1");
        assert!(left.strayed().is_empty());
        tree.write("a.jsonl", "mine\n");
        assert_eq!(left.strayed(), ["a.jsonl"]);
        // Told once.
        assert!(left.strayed().is_empty());
    }

    #[test]
    fn a_file_taken_away_has_strayed() {
        let tree = TempTree::new();
        let mut left = Left::of(tree.path());
        tree.write("a.jsonl", "one\n");
        left.settle(["a.jsonl"]);
        std::fs::remove_file(tree.path().join("a.jsonl")).unwrap();
        assert_eq!(left.strayed(), ["a.jsonl"]);
    }
}
