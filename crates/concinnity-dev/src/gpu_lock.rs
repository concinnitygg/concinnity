//! The lock on this machine's GPU that a session or a benchmark holds while it
//! renders, so neither runs beside another.
//!
//! It is the operating system's lock on a file in the per-user directory, which
//! goes with the process however that ends. The file stays, and means nothing
//! by itself. The benchmark scripts look for the same lock before a launch.

use std::fs::{File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};

/// The GPU, held until this is dropped or the process ends.
#[derive(Debug)]
#[must_use = "the GPU is held only while this lives"]
pub struct GpuLock(#[expect(dead_code, reason = "open for the lock it carries")] File);

impl GpuLock {
    /// Take the GPU without waiting for it.
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::ResourceBusy`] when a session or a benchmark holds it,
    /// else why the lock's file could not be opened or locked.
    pub fn take() -> io::Result<Self> {
        let path = path().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "no per-user directory to keep the GPU lock in",
            )
        })?;
        Self::take_at(&path)
    }

    pub(crate) fn take_at(path: &Path) -> io::Result<Self> {
        let failed = |e: io::Error| {
            io::Error::new(e.kind(), format!("the GPU lock at {}: {e}", path.display()))
        };
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(failed)?;
        }
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(failed)?;
        match file.try_lock() {
            Ok(()) => Ok(Self(file)),
            Err(TryLockError::WouldBlock) => Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "the GPU is in use by another session or a benchmark; try again once it has ended",
            )),
            Err(TryLockError::Error(e)) => Err(failed(e)),
        }
    }
}

fn path() -> Option<PathBuf> {
    let base = concinnity_host::store::paths::per_user_base()?;
    Some(base.join("concinnity").join("gpu.lock"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_testing::TempTree;

    #[test]
    fn one_holder_at_a_time_and_dropping_it_frees_the_gpu() {
        let dir = TempTree::new();
        let path = dir.join("new/gpu.lock");
        let held = GpuLock::take_at(&path).expect("the first takes it");
        let refused = GpuLock::take_at(&path).expect_err("the second is refused");
        assert_eq!(refused.kind(), io::ErrorKind::ResourceBusy);
        assert!(refused.to_string().contains("in use"), "{refused}");
        drop(held);
        assert!(path.is_file(), "the file outlives its lock");
        drop(GpuLock::take_at(&path).expect("free again"));
    }

    #[test]
    fn a_lock_that_cannot_be_opened_names_its_path() {
        let dir = TempTree::new();
        let failed = GpuLock::take_at(dir.path()).expect_err("a folder is no lock file");
        assert!(failed.to_string().contains("the GPU lock at"), "{failed}");
    }
}
