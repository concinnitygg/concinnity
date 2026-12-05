//! Process-global state in tests, such as the working directory.
//!
//! cargo-nextest runs every test in a process of its own, so a test may move
//! any of it freely. What it must not do is share the process with a second
//! test doing the same, which is what a plain `cargo test` of a whole binary
//! does. [`own_process`] turns that silent race into a failure naming the fix.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::thread::{self, ThreadId};

use crate::TempTree;

static OWNER: OnceLock<ThreadId> = OnceLock::new();

/// Claim this process's global state for the calling test.
///
/// The first thread to call this owns the process for the rest of its life;
/// calling it again from that thread does nothing.
///
/// # Panics
///
/// When another thread already owns the process: two tests reaching global
/// state in one process race each other, so they run under cargo-nextest.
pub fn own_process() {
    assert!(
        claim(&OWNER, thread::current().id()),
        "two tests reached process-global state in one process; run them under \
         `cargo nextest`, which gives each test a process of its own"
    );
}

// Whether `me` owns the process once this returns.
fn claim(owner: &OnceLock<ThreadId>, me: ThreadId) -> bool {
    *owner.get_or_init(|| me) == me
}

/// The working directory moved into a fresh [`TempTree`] for the life of the
/// value, so a cwd-relative write never lands in the source checkout.
///
/// Entering one [owns the process](own_process).
///
/// ```
/// # use concinnity_testing::TempCwd;
/// let cwd = TempCwd::enter();
/// std::fs::write("cook-lock.json", "{}").unwrap();
/// assert!(cwd.root().join("cook-lock.json").exists());
/// ```
pub struct TempCwd {
    previous: PathBuf,
    // Dropped after the working directory has left it.
    tree: TempTree,
}

impl TempCwd {
    /// Own the process and enter a fresh tree.
    ///
    /// # Panics
    ///
    /// If another test owns the process, or the working directory cannot be
    /// read or changed.
    pub fn enter() -> Self {
        own_process();
        let previous = std::env::current_dir().expect("the working directory is readable");
        let tree = TempTree::new();
        std::env::set_current_dir(tree.path()).expect("the tree is entered");
        Self { previous, tree }
    }

    /// The tree the working directory points at.
    pub fn tree(&self) -> &TempTree {
        &self.tree
    }

    /// The root of that tree.
    pub fn root(&self) -> &Path {
        self.tree.path()
    }
}

impl Drop for TempCwd {
    #[expect(
        clippy::let_underscore_must_use,
        reason = "a drop has nowhere to report, and the tree is removed either way"
    )]
    fn drop(&mut self) {
        // Leave the tree before it is removed: some hosts refuse to remove the
        // working directory.
        let _ = std::env::set_current_dir(&self.previous);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_owner_may_claim_again() {
        let owner = OnceLock::new();
        let me = thread::current().id();
        assert!(claim(&owner, me));
        assert!(claim(&owner, me));
    }

    #[test]
    fn a_second_thread_is_refused() {
        let owner = OnceLock::new();
        assert!(claim(&owner, thread::current().id()));
        let other = thread::spawn(|| thread::current().id()).join().unwrap();
        assert!(!claim(&owner, other));
    }

    #[test]
    fn a_relative_write_lands_in_the_tree_and_the_cwd_comes_back() {
        let before = std::env::current_dir().expect("cwd");
        let root = {
            let cwd = TempCwd::enter();
            std::fs::write("relative.txt", "x").expect("write");
            assert!(cwd.root().join("relative.txt").exists());
            cwd.root().to_path_buf()
        };

        assert_eq!(std::env::current_dir().expect("cwd"), before);
        assert!(!root.exists(), "the tree went with the guard");
    }
}
