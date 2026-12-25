//! How much room the disk that holds a path has. Best-effort: `None` where the
//! platform cannot answer.

use std::path::Path;

/// The size of a disk and how much of it is free, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Space {
    /// The size of the whole disk.
    pub total: u64,
    /// What this user may still write to it.
    pub free: u64,
}

/// The room on the disk that holds `path`, which must exist. `None` if the
/// platform query is unsupported or fails.
pub fn space(path: &Path) -> Option<Space> {
    imp::space(path)
}

#[cfg(unix)]
mod imp {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    use super::Space;

    pub(super) fn space(path: &Path) -> Option<Space> {
        let path = CString::new(path.as_os_str().as_bytes()).ok()?;
        // SAFETY: `statvfs` is a plain C struct of integer fields, so all-zero
        // is a valid inhabitant.
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: `path` is a valid NUL-terminated C string and `stat` a
        // correctly sized output buffer.
        let rc = unsafe { libc::statvfs(path.as_ptr(), &raw mut stat) };
        if rc != 0 {
            return None;
        }
        let block = wide(stat.f_frsize);
        Some(Space {
            total: block.saturating_mul(wide(stat.f_blocks)),
            free: block.saturating_mul(wide(stat.f_bavail)),
        })
    }

    // The fields are 32 bits wide on some of the unix targets and 64 on others.
    fn wide(n: impl Into<u64>) -> u64 {
        n.into()
    }
}

#[cfg(windows)]
mod imp {
    use std::path::Path;

    use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    use windows::core::HSTRING;

    use super::Space;

    pub(super) fn space(path: &Path) -> Option<Space> {
        let path = HSTRING::from(path.as_os_str());
        let (mut free, mut total) = (0u64, 0u64);
        // SAFETY: `path` is a NUL-terminated wide string that lives through
        // the call, and both outputs are valid u64s.
        unsafe { GetDiskFreeSpaceExW(&path, Some(&raw mut free), Some(&raw mut total), None) }
            .ok()?;
        Some(Space { total, free })
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    use std::path::Path;

    use super::Space;

    pub(super) fn space(_path: &Path) -> Option<Space> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_disk_has_no_more_free_than_its_size() {
        let dir = concinnity_testing::TempTree::new();
        let space = space(dir.path()).expect("the disk a test writes to is read");
        assert!(space.total > 0);
        assert!(space.free <= space.total);
    }

    #[test]
    fn nothing_is_read_for_a_path_that_is_not_there() {
        let dir = concinnity_testing::TempTree::new();
        assert_eq!(space(&dir.join("absent")), None);
    }
}
