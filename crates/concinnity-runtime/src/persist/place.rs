//! Where a world keeps its settings and saves: files under its state tree, or
//! in a browser, the page's local storage.

use concinnity_host::store::paths::StateTree;

use super::shelf::{FileShelf, Shelf};

/// The shelves a world's settings and saves live on.
#[derive(Debug)]
pub(crate) enum Place<'a> {
    /// Files under the state tree's writable root.
    Files(&'a StateTree),
    /// The page's local storage, under keys that start with this prefix.
    #[cfg(all(target_family = "wasm", target_os = "unknown"))]
    Page(String),
}

impl<'a> Place<'a> {
    /// The place for a world with `tree`, or in a browser without one, the
    /// page's local storage. `None` where there is nowhere to keep anything.
    pub(crate) fn of(tree: Option<&'a StateTree>) -> Option<Self> {
        tree.map(Self::Files).or_else(Self::page)
    }

    #[cfg(all(target_family = "wasm", target_os = "unknown"))]
    fn page() -> Option<Self> {
        super::local::page_prefix().map(Self::Page)
    }

    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    fn page() -> Option<Self> {
        None
    }

    /// The shelf the settings record lives on.
    pub(crate) fn settings(&self) -> Box<dyn Shelf> {
        match self {
            Self::Files(tree) => Box::new(FileShelf::new(
                tree.writable_root().to_path_buf(),
                "cn-settings-writer",
            )),
            #[cfg(all(target_family = "wasm", target_os = "unknown"))]
            Self::Page(prefix) => Box::new(super::local::LocalShelf::new(prefix.clone())),
        }
    }

    /// The shelf saves live on, written (where writes are queued) by a thread
    /// called `writer`.
    pub(crate) fn saves(&self, writer: &'static str) -> Box<dyn Shelf> {
        match self {
            Self::Files(tree) => Box::new(FileShelf::new(tree.saves_dir(), writer)),
            #[cfg(all(target_family = "wasm", target_os = "unknown"))]
            Self::Page(prefix) => {
                let saves = concinnity_host::store::paths::SAVES_DIR;
                Box::new(super::local::LocalShelf::new(format!("{prefix}{saves}:")))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::shelf;
    use super::*;
    use concinnity_host::store::paths::SETTINGS_FILE;

    #[test]
    fn a_world_without_a_tree_keeps_nothing() {
        assert!(Place::of(None).is_none());
    }

    // The shelves of a tree are the files its paths name: the settings file in
    // the writable root and the records in the saves directory.
    #[test]
    fn a_trees_shelves_are_its_settings_file_and_saves_directory() {
        let dir = concinnity_testing::TempTree::new();
        let tree = StateTree::at(dir.path());
        let place = Place::of(Some(&tree)).expect("a tree is a place");
        shelf::store(&*place.settings(), SETTINGS_FILE, &1u32, "test");
        shelf::store(&*place.saves("test-writer"), "auto", &2u32, "test");
        assert_eq!(
            concinnity_host::store::cbor::read::<u32>(&tree.settings_path(), "test"),
            Some(1)
        );
        assert_eq!(
            concinnity_host::store::cbor::read::<u32>(&tree.saves_dir().join("auto"), "test"),
            Some(2)
        );
    }
}
