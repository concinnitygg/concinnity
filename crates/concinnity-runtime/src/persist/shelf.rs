//! Where the persistence stores keep their records: named CBOR records on a
//! shelf, which is a directory of files written off the sim thread, memory for
//! a preview session, or a browser's local storage.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

use concinnity_host::store::cbor;
use concinnity_host::store::writer::FileWriter;

/// Named records a store reads back and replaces. A write may land later, but
/// a read or an existence check sees every write made before it.
pub(crate) trait Shelf: std::fmt::Debug + Send + Sync {
    /// The record called `name`, or `None` when there is none.
    ///
    /// # Errors
    ///
    /// Returns an error if the record is there but cannot be read.
    fn read(&self, name: &str) -> std::io::Result<Option<Vec<u8>>>;

    /// Replace the record called `name` with `bytes`.
    fn write(&self, name: &str, bytes: Vec<u8>);

    /// Remove the record called `name`; a missing one is not an error.
    fn remove(&self, name: &str);

    /// Whether there is a record called `name`.
    fn exists(&self, name: &str) -> bool;
}

/// The record called `name` decoded, or `None` when there is none or it does
/// not read, which is logged naming `what`.
pub(crate) fn load<T: serde::de::DeserializeOwned>(
    shelf: &dyn Shelf,
    name: &str,
    what: &str,
) -> Option<T> {
    cbor::decode_read(shelf.read(name), what)
}

/// Replace the record called `name` with `value`; a value that does not encode
/// is logged naming `what`.
pub(crate) fn store<T: serde::Serialize>(shelf: &dyn Shelf, name: &str, value: &T, what: &str) {
    match cbor::encode(value) {
        Ok(bytes) => shelf.write(name, bytes),
        Err(e) => tracing::warn!("{what} save failed: {e}"),
    }
}

/// Records as files in a directory, written in order on a background thread.
#[derive(Debug)]
pub(crate) struct FileShelf {
    dir: PathBuf,
    writer: FileWriter,
}

impl FileShelf {
    /// The files in `dir`, written by a thread called `writer` once the first
    /// write is queued.
    pub(crate) fn new(dir: PathBuf, writer: &'static str) -> Self {
        Self {
            dir,
            writer: FileWriter::new(writer),
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

impl Shelf for FileShelf {
    fn read(&self, name: &str) -> std::io::Result<Option<Vec<u8>>> {
        self.writer.flush();
        cbor::read_bytes(&self.path(name))
    }

    fn write(&self, name: &str, bytes: Vec<u8>) {
        self.writer.write(self.path(name), bytes);
    }

    fn remove(&self, name: &str) {
        self.writer.remove(self.path(name));
    }

    fn exists(&self, name: &str) -> bool {
        self.writer.flush();
        self.path(name).exists()
    }
}

/// Records in memory, which last as long as the shelf.
#[derive(Debug, Default)]
pub(crate) struct MemoryShelf(Mutex<BTreeMap<String, Vec<u8>>>);

impl MemoryShelf {
    fn records(&self) -> MutexGuard<'_, BTreeMap<String, Vec<u8>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Shelf for MemoryShelf {
    fn read(&self, name: &str) -> std::io::Result<Option<Vec<u8>>> {
        Ok(self.records().get(name).cloned())
    }

    fn write(&self, name: &str, bytes: Vec<u8>) {
        self.records().insert(name.to_string(), bytes);
    }

    fn remove(&self, name: &str) {
        self.records().remove(name);
    }

    fn exists(&self, name: &str) -> bool {
        self.records().contains_key(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Every shelf keeps records the same way: absent until written, read back
    // decoded, replaced by a later write, gone once removed, and a record that
    // does not decode reads as nothing.
    fn keeps_records(shelf: &dyn Shelf) {
        assert_eq!(load::<Vec<u32>>(shelf, "a", "test"), None);
        assert!(!shelf.exists("a"));
        store(shelf, "a", &vec![1u32, 2], "test");
        store(shelf, "b", &vec![3u32], "test");
        assert_eq!(load::<Vec<u32>>(shelf, "a", "test"), Some(vec![1, 2]));
        store(shelf, "a", &vec![4u32], "test");
        assert_eq!(load::<Vec<u32>>(shelf, "a", "test"), Some(vec![4]));
        shelf.remove("a");
        assert!(!shelf.exists("a"));
        assert!(shelf.exists("b"));
        shelf.write("c", b"not cbor".to_vec());
        assert_eq!(load::<Vec<u32>>(shelf, "c", "test"), None);
    }

    #[test]
    fn a_memory_shelf_keeps_records() {
        keeps_records(&MemoryShelf::default());
    }

    #[test]
    fn a_file_shelf_keeps_records_as_files() {
        let tree = concinnity_testing::TempTree::new();
        let shelf = FileShelf::new(tree.join("records"), "test-writer");
        keeps_records(&shelf);
        assert!(tree.join("records/b").exists());
    }

    // A record that is there but cannot be read (a directory in its place)
    // reads as nothing rather than failing the caller.
    #[test]
    fn an_unreadable_file_reads_as_nothing() {
        let tree = concinnity_testing::TempTree::new();
        std::fs::create_dir_all(tree.join("records/a")).expect("a directory in the way");
        let shelf = FileShelf::new(tree.join("records"), "test-writer");
        assert_eq!(load::<Vec<u32>>(&shelf, "a", "test"), None);
    }
}
