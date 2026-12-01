//! Why a blob file could not be read.

use concinnity_engine::blob::BlobError;
use thiserror::Error;

/// Why a blob file could not be read.
///
/// The format crate is I/O-free and never learns which file its bytes came
/// from, so the path and the failing read belong here, wrapped around the
/// format's own verdict rather than flattened into a status.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum BlobLoadError {
    /// Nothing anchored the blob layout, so there is no path to read from.
    #[error("no blob layout is anchored, so there is nowhere to read world data from")]
    NoStateRoot,

    /// The file could not be read.
    #[error("reading {} failed: {source}", path.display())]
    Io {
        /// The file that was being read.
        path: std::path::PathBuf,
        /// What the read reported.
        #[source]
        source: std::io::Error,
    },

    /// The file was read but is not usable world data.
    #[error("{} is not usable world data: {source}", path.display())]
    Format {
        /// The file that was read.
        path: std::path::PathBuf,
        /// What the format rejected.
        #[source]
        source: BlobError,
    },

    /// A blob handed over in memory is not usable world data.
    #[error("blob {index} is not usable world data: {source}")]
    FormatInMemory {
        /// Which blob, by index.
        index: u32,
        /// What the format rejected.
        #[source]
        source: BlobError,
    },

    /// The world needs a blob that was not handed over.
    #[error("the world needs blob {index}, which was not supplied")]
    MissingBlob {
        /// Which blob, by index.
        index: u32,
    },
}

impl BlobLoadError {
    pub(super) fn io(path: &std::path::Path, source: std::io::Error) -> Self {
        Self::Io {
            path: path.to_path_buf(),
            source,
        }
    }

    pub(super) fn format(path: &std::path::Path, source: BlobError) -> Self {
        Self::Format {
            path: path.to_path_buf(),
            source,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

    // The path is the actionable half and the cause is what the flat status
    // used to drop, so both have to survive.
    #[test]
    fn every_failure_that_names_a_file_names_it_and_keeps_its_cause() {
        let io = BlobLoadError::io(
            std::path::Path::new("data/0"),
            std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied"),
        );
        assert!(io.to_string().contains("data/0"), "{io}");
        assert!(io.to_string().ends_with(": denied"), "{io}");
        assert_eq!(io.source().expect("the io error").to_string(), "denied");

        let format = BlobLoadError::format(
            std::path::Path::new("data/0"),
            BlobError::ValidityMismatch(7),
        );
        assert!(format.to_string().contains("data/0"), "{format}");
        assert!(format.to_string().contains("different version"), "{format}");
        assert!(format.source().is_some());
    }

    // An unanchored layout names no file, which is what distinguishes it from
    // a read that failed.
    #[test]
    fn an_unanchored_layout_names_no_file() {
        let error = BlobLoadError::NoStateRoot;
        assert!(error.source().is_none());
        assert!(error.to_string().contains("no blob layout"), "{error}");
    }
}
