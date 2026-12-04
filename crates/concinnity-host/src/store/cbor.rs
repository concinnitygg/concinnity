//! CBOR for small persisted records: the settings store, story saves and
//! behavior state, as files or wherever else a store keeps its records. Each
//! reads as absent when missing or corrupt, and a file write creates the
//! parent directory.

use std::path::Path;

/// Read `path` as CBOR. `None` when the file is absent; `None` with a warning
/// naming `what` when it is present but unreadable, so a truncated or
/// incompatible file starts fresh rather than failing the caller.
pub fn read<T: serde::de::DeserializeOwned>(path: &Path, what: &str) -> Option<T> {
    decode_read(read_bytes(path), what)
}

/// The record a read returned, decoded: `None` when there was none, and `None`
/// with a warning naming `what` when it could not be read or decoded.
pub fn decode_read<T: serde::de::DeserializeOwned>(
    read: std::io::Result<Option<Vec<u8>>>,
    what: &str,
) -> Option<T> {
    match read {
        Ok(bytes) => decode(&bytes?, what),
        Err(e) => {
            tracing::warn!("{what} unreadable, starting fresh: {e}");
            None
        }
    }
}

/// The bytes of the file at `path`, or `None` when there is none.
///
/// # Errors
///
/// Returns an error if the file is there but cannot be read.
pub fn read_bytes(path: &Path) -> std::io::Result<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Read `bytes` as CBOR. `None` with a warning naming `what` when they do not
/// decode, so a truncated or incompatible record starts fresh.
pub fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8], what: &str) -> Option<T> {
    match ciborium::from_reader(bytes) {
        Ok(value) => Some(value),
        Err(e) => {
            tracing::warn!("{what} unreadable, starting fresh: {e}");
            None
        }
    }
}

/// Write `value` to `path` as CBOR, creating the parent directory as needed.
///
/// # Errors
///
/// Returns an error if `value` does not encode or the file cannot be written.
pub fn write<T: serde::Serialize>(path: &Path, value: &T) -> std::io::Result<()> {
    super::atomic::replace_durable(path, &encode(value)?)
}

/// `value` as the CBOR bytes `write` stores, for a caller that writes elsewhere.
///
/// # Errors
///
/// Returns an error if `value` does not encode.
pub fn encode<T: serde::Serialize>(value: &T) -> std::io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    ciborium::into_writer(value, &mut bytes).map_err(std::io::Error::other)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_then_read_round_trips_through_a_created_directory() {
        let tree = concinnity_testing::TempTree::new();
        let path = tree.join("outer/nested/store");

        write(&path, &vec![1u32, 2, 3]).expect("write creates the parent dir");
        assert_eq!(read::<Vec<u32>>(&path, "test store"), Some(vec![1, 2, 3]));
    }

    #[test]
    fn a_missing_or_corrupt_file_reads_as_none() {
        let tree = concinnity_testing::TempTree::new();
        let path = tree.join("store");

        assert_eq!(read::<Vec<u32>>(&path, "test store"), None, "missing file");

        tree.write("store", b"not cbor at all");
        assert_eq!(read::<Vec<u32>>(&path, "test store"), None, "corrupt file");
    }

    #[test]
    fn a_present_path_that_cannot_be_read_reads_as_none() {
        let tree = concinnity_testing::TempTree::new();
        let path = tree.join("store");
        std::fs::create_dir(&path).expect("a directory where the file belongs");

        assert_eq!(read::<Vec<u32>>(&path, "test store"), None);
    }
}
