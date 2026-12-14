//! The runtime directory: every installed SDK's libraries staged flat into
//! `<vendor>/runtime-<os>-<arch>/`, laid out as they sit beside a shipped app,
//! with their license notices under `licenses/<sdk>/`. A development run loads
//! from it, and an export copies it beside the player.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use super::component::Component;
use super::files::{install, lock, remove_dir_quietly, staging_dir, write_whole};
use super::host::Host;
use super::{Context, Result};

/// The runtime directory for `host` under `vendor`.
pub(crate) fn runtime_dir(vendor: &Path, host: Host) -> PathBuf {
    vendor.join(format!("runtime-{}", host.slug()))
}

/// The staged runtime directory for a tool started in `cwd`, in the vendor
/// directory [`vendor_root`](super::root::vendor_root) resolves, if one is.
pub(crate) fn staged_for(cwd: &Path, per_user_base: Option<&Path>) -> Option<PathBuf> {
    staged(&super::root::vendor_root(cwd, per_user_base)?)
}

/// The staged runtime directory for the machine this runs on, if one is.
pub(crate) fn staged(vendor: &Path) -> Option<PathBuf> {
    let dir = runtime_dir(vendor, Host::current()?);
    dir.is_dir().then_some(dir)
}

/// What staging left in the runtime directory.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Staged {
    /// The SDKs it holds.
    pub(crate) sdks: Vec<&'static str>,
    /// Whether it already held exactly these, so nothing was rewritten.
    pub(crate) unchanged: bool,
}

/// Bring the runtime directory for `host` in line with the `sdks` installed
/// under `vendor`. A directory that already holds exactly their files is left
/// alone; otherwise a new one is assembled aside and swapped in, and the old
/// one is kept until the swap has succeeded, so an app with the old libraries
/// loaded never leaves it half-deleted. One staging at a time works on it.
///
/// # Errors
///
/// When a file cannot be copied, or the directory cannot be swapped, as when
/// an app still has its libraries loaded.
pub(crate) fn stage(sdks: &[&Component], vendor: &Path, host: Host) -> Result<Staged> {
    let _held = hold(vendor, host).context("lock")?;
    let installed: Vec<&Component> = sdks
        .iter()
        .copied()
        .filter(|sdk| sdk.installed(vendor, host))
        .collect();
    let names = installed.iter().map(|sdk| sdk.name).collect();
    let target = runtime_dir(vendor, host);
    if holds_exactly(&target, &installed, vendor, host) {
        write_stamp(vendor, host, &installed)?;
        return Ok(Staged {
            sdks: names,
            unchanged: true,
        });
    }

    let staging = staging_dir(&target);
    remove_dir_quietly(&staging);
    fs::create_dir_all(&staging).context(staging.display())?;
    for sdk in &installed {
        let release = sdk.install_dir(vendor, host);
        for file in sdk.shipped() {
            install(&release.join(file.from), &staging.join(file.to))?;
        }
    }
    swap_in(&staging, &target)?;
    write_stamp(vendor, host, &installed)?;
    Ok(Staged {
        sdks: names,
        unchanged: false,
    })
}

// Replace `target` with `staging`. The old directory moves aside first and
// comes back if the new one cannot take its place; it is deleted only once
// the new one has.
fn swap_in(staging: &Path, target: &Path) -> Result {
    let name = target.file_name().unwrap_or_default().to_string_lossy();
    let aside = target.with_file_name(format!(".{name}.old"));
    remove_dir_quietly(&aside);
    let moved_aside = target.exists();
    if moved_aside {
        fs::rename(target, &aside).context(format!(
            "{} (is an app that loads from it still running?)",
            target.display()
        ))?;
    }
    if let Err(e) = fs::rename(staging, target) {
        if moved_aside {
            let _restored = fs::rename(&aside, target);
        }
        remove_dir_quietly(staging);
        return Err(e).context(target.display());
    }
    remove_dir_quietly(&aside);
    Ok(())
}

/// Hold the runtime directory for `host` under `vendor` against staging until
/// the returned file is dropped, so a reader sees it whole.
///
/// # Errors
///
/// When the lock file cannot be made or locked.
pub(crate) fn hold(vendor: &Path, host: Host) -> std::io::Result<fs::File> {
    lock(&vendor.join(format!(".runtime-{}.lock", host.slug())))
}

/// The runtime directory for `host` under `vendor`, if one is staged, held
/// against staging while the returned value is kept.
///
/// # Errors
///
/// When the directory cannot be locked.
#[cfg(any(test, not(target_os = "macos")))]
pub(crate) fn held(vendor: &Path, host: Host) -> std::io::Result<Option<HeldRuntime>> {
    if !vendor.is_dir() {
        return Ok(None);
    }
    let lock = hold(vendor, host)?;
    let dir = runtime_dir(vendor, host);
    Ok(dir.is_dir().then_some(HeldRuntime { dir, _lock: lock }))
}

/// A staged runtime directory no staging changes while this is kept.
#[cfg(any(test, not(target_os = "macos")))]
pub(crate) struct HeldRuntime {
    /// The directory.
    pub(crate) dir: PathBuf,
    _lock: fs::File,
}

/// Whether the last staging for `host` under `vendor` staged `sdk`'s pinned
/// release, and its files are still the ones it staged.
pub(crate) fn holds(sdk: &Component, vendor: &Path, host: Host) -> bool {
    let now = staged_sdk(sdk, &runtime_dir(vendor, host));
    now.is_some() && read_stamp(vendor, host).get(sdk.name) == now.as_ref()
}

// What staging recorded for each SDK it staged, by name.
type Stamp = BTreeMap<String, StagedSdk>;

// An SDK as staging left it: its release, and each file it put in the runtime
// directory.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct StagedSdk {
    release: String,
    files: BTreeMap<String, FileIdentity>,
}

// What tells a staged file from one replaced since, without reading it. The
// modification time is in nanoseconds from the Unix epoch, negative before it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct FileIdentity {
    size: u64,
    modified_ns: i128,
}

// `sdk` as the runtime directory `dir` holds it, `None` when a file is missing.
fn staged_sdk(sdk: &Component, dir: &Path) -> Option<StagedSdk> {
    let files = sdk
        .shipped()
        .map(|file| Some((file.to.to_string(), identity(&dir.join(file.to))?)))
        .collect::<Option<_>>()?;
    Some(StagedSdk {
        release: sdk.release.to_string(),
        files,
    })
}

fn identity(path: &Path) -> Option<FileIdentity> {
    let meta = fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?;
    let modified_ns = match modified.duration_since(UNIX_EPOCH) {
        Ok(after) => i128::try_from(after.as_nanos()).ok()?,
        Err(before) => -i128::try_from(before.duration().as_nanos()).ok()?,
    };
    Some(FileIdentity {
        size: meta.len(),
        modified_ns,
    })
}

// Where staging records what it staged for `host`.
fn stamp_path(vendor: &Path, host: Host) -> PathBuf {
    vendor.join(format!(".runtime-{}.staged.json", host.slug()))
}

// Record that `sdks` are what the runtime directory for `host` now holds.
fn write_stamp(vendor: &Path, host: Host, sdks: &[&Component]) -> Result {
    let dir = runtime_dir(vendor, host);
    let stamp: Stamp = sdks
        .iter()
        .filter_map(|sdk| Some((sdk.name.to_string(), staged_sdk(sdk, &dir)?)))
        .collect();
    let bytes = serde_json::to_vec(&stamp).context("stamp")?;
    write_whole(&stamp_path(vendor, host), &bytes)
}

// What the last staging for `host` recorded, empty when it recorded none.
fn read_stamp(vendor: &Path, host: Host) -> Stamp {
    fs::read(stamp_path(vendor, host))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

// Whether `dir` holds exactly the files `sdks` ship, each the same bytes as in
// its release.
fn holds_exactly(dir: &Path, sdks: &[&Component], vendor: &Path, host: Host) -> bool {
    let mut expected: Vec<PathBuf> = Vec::new();
    for sdk in sdks {
        let release = sdk.install_dir(vendor, host);
        for file in sdk.shipped() {
            let staged = dir.join(file.to);
            let same = fs::read(&staged)
                .ok()
                .zip(fs::read(release.join(file.from)).ok())
                .is_some_and(|(have, want)| have == want);
            if !same {
                return false;
            }
            expected.push(staged);
        }
    }
    let mut present = Vec::new();
    if !files_under(dir, &mut present) {
        return false;
    }
    expected.sort();
    present.sort();
    expected == present
}

// Collect every file under `dir` into `out`; `false` when it cannot be read.
fn files_under(dir: &Path, out: &mut Vec<PathBuf>) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if !files_under(&path, out) {
                return false;
            }
        } else {
            out.push(path);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vendor::sdks::{AGILITY, XESS};

    fn install_release(vendor: &Path, sdk: &Component, host: Host) {
        let release = sdk.install_dir(vendor, host);
        let files = std::iter::once((sdk.payload)(host)).chain(sdk.shipped().map(|f| f.from));
        for file in files {
            let path = release.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, file).unwrap();
        }
    }

    #[test]
    fn installed_sdks_are_staged_as_an_app_loads_them() {
        let vendor = tempfile::tempdir().unwrap();
        let host = Host::WindowsX64;
        install_release(vendor.path(), &AGILITY, host);
        let staged = stage(&[&AGILITY, &XESS], vendor.path(), host).unwrap();
        assert_eq!(staged.sdks, ["agility"]);
        assert!(!staged.unchanged);
        let dir = runtime_dir(vendor.path(), host);
        assert!(dir.join("D3D12/D3D12Core.dll").is_file());
        assert!(dir.join("D3D12/d3d12SDKLayers.dll").is_file());
        assert!(dir.join("licenses/agility/LICENSE.txt").is_file());
        assert!(!dir.join("libxess.dll").exists());
    }

    #[test]
    fn an_unchanged_runtime_directory_is_left_alone() {
        let vendor = tempfile::tempdir().unwrap();
        let host = Host::WindowsX64;
        install_release(vendor.path(), &XESS, host);
        assert!(!stage(&[&XESS], vendor.path(), host).unwrap().unchanged);
        assert!(stage(&[&XESS], vendor.path(), host).unwrap().unchanged);

        // A stray file or a changed library makes it restage.
        let dir = runtime_dir(vendor.path(), host);
        fs::write(dir.join("stray.dll"), b"").unwrap();
        assert!(!stage(&[&XESS], vendor.path(), host).unwrap().unchanged);
        assert!(!dir.join("stray.dll").exists());
        fs::write(dir.join("libxess.dll"), b"old").unwrap();
        assert!(!stage(&[&XESS], vendor.path(), host).unwrap().unchanged);
        assert!(stage(&[&XESS], vendor.path(), host).unwrap().unchanged);
    }

    #[test]
    fn restaging_drops_what_is_no_longer_installed() {
        let vendor = tempfile::tempdir().unwrap();
        let host = Host::WindowsX64;
        install_release(vendor.path(), &XESS, host);
        stage(&[&XESS], vendor.path(), host).unwrap();
        let dir = runtime_dir(vendor.path(), host);
        assert!(dir.join("libxess.dll").is_file());

        remove_dir_quietly(&XESS.install_dir(vendor.path(), host));
        assert!(
            stage(&[&XESS], vendor.path(), host)
                .unwrap()
                .sdks
                .is_empty()
        );
        assert!(!dir.join("libxess.dll").exists());
        assert!(!staging_dir(&dir).exists());
    }

    // A swap that cannot place the new directory puts the old one back.
    #[test]
    fn a_failed_swap_keeps_the_old_directory() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("runtime");
        fs::create_dir_all(&target).unwrap();
        fs::write(target.join("kept.dll"), b"").unwrap();
        let missing = dir.path().join("no-such-staging");
        assert!(swap_in(&missing, &target).is_err());
        assert!(target.join("kept.dll").is_file());
    }

    #[test]
    fn an_sdk_is_held_once_staged_from_its_release() {
        let vendor = tempfile::tempdir().unwrap();
        let host = Host::WindowsX64;
        install_release(vendor.path(), &XESS, host);
        assert!(!holds(&XESS, vendor.path(), host));
        stage(&[&XESS], vendor.path(), host).unwrap();
        assert!(holds(&XESS, vendor.path(), host));
        fs::remove_file(stamp_path(vendor.path(), host)).unwrap();
        assert!(
            !holds(&XESS, vendor.path(), host),
            "nothing says what was staged"
        );
    }

    // A swap that failed leaves the last release's files, the same names and
    // sizes, with the stamp that names it.
    #[test]
    fn an_sdk_left_from_another_release_is_not_held() {
        let vendor = tempfile::tempdir().unwrap();
        let host = Host::WindowsX64;
        install_release(vendor.path(), &XESS, host);
        stage(&[&XESS], vendor.path(), host).unwrap();
        let mut stamp = read_stamp(vendor.path(), host);
        stamp.get_mut(XESS.name).unwrap().release = "2.0.0".to_string();
        let bytes = serde_json::to_vec(&stamp).unwrap();
        write_whole(&stamp_path(vendor.path(), host), &bytes).unwrap();
        assert!(!holds(&XESS, vendor.path(), host));
    }

    // Staging again records the files as they are, here dated before the epoch.
    #[test]
    fn an_sdk_staged_with_a_time_before_the_epoch_is_held() {
        let vendor = tempfile::tempdir().unwrap();
        let host = Host::WindowsX64;
        install_release(vendor.path(), &XESS, host);
        stage(&[&XESS], vendor.path(), host).unwrap();
        let before = UNIX_EPOCH - std::time::Duration::from_secs(1);
        for file in XESS.shipped() {
            let staged = runtime_dir(vendor.path(), host).join(file.to);
            let opened = fs::File::options().write(true).open(staged).unwrap();
            opened.set_modified(before).unwrap();
        }
        assert!(stage(&[&XESS], vendor.path(), host).unwrap().unchanged);
        let stamp = read_stamp(vendor.path(), host);
        let files = &stamp[XESS.name].files;
        assert!(
            files
                .values()
                .all(|file| file.modified_ns == -1_000_000_000)
        );
        assert!(holds(&XESS, vendor.path(), host));
    }

    // A file replaced in place after staging, at the same size, with the stamp
    // left as staging wrote it.
    #[test]
    fn an_sdk_file_replaced_since_staging_is_not_held() {
        let vendor = tempfile::tempdir().unwrap();
        let host = Host::WindowsX64;
        install_release(vendor.path(), &XESS, host);
        stage(&[&XESS], vendor.path(), host).unwrap();
        let shipped = XESS.shipped().next().unwrap();
        let staged = runtime_dir(vendor.path(), host).join(shipped.to);
        let replaced = vec![b'x'; fs::read(&staged).unwrap().len()];
        fs::write(&staged, replaced).unwrap();
        let earlier = UNIX_EPOCH + std::time::Duration::from_secs(1);
        let file = fs::File::options().write(true).open(&staged).unwrap();
        file.set_modified(earlier).unwrap();
        drop(file);
        assert!(!holds(&XESS, vendor.path(), host));
    }

    #[test]
    fn a_runtime_that_cannot_be_locked_is_an_error() {
        let vendor = tempfile::tempdir().unwrap();
        let host = Host::WindowsX64;
        install_release(vendor.path(), &XESS, host);
        stage(&[&XESS], vendor.path(), host).unwrap();
        assert!(held(vendor.path(), host).unwrap().is_some());
        let lock = vendor.path().join(format!(".runtime-{}.lock", host.slug()));
        fs::remove_file(&lock).unwrap();
        fs::create_dir(&lock).unwrap();
        assert!(held(vendor.path(), host).is_err());
    }

    #[test]
    fn nothing_staged_is_held_as_none() {
        let vendor = tempfile::tempdir().unwrap();
        assert!(held(vendor.path(), Host::WindowsX64).unwrap().is_none());
    }

    #[test]
    fn staging_waits_while_the_runtime_is_held() {
        let vendor = tempfile::tempdir().unwrap();
        let host = Host::WindowsX64;
        install_release(vendor.path(), &XESS, host);
        let held = hold(vendor.path(), host).unwrap();
        let root = vendor.path().to_path_buf();
        let staging = std::thread::spawn(move || stage(&[&XESS], &root, host).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(!runtime_dir(vendor.path(), host).exists());
        drop(held);
        staging.join().unwrap();
        assert!(holds(&XESS, vendor.path(), host));
    }

    #[test]
    fn the_runtime_directory_is_named_for_its_host() {
        assert_eq!(
            runtime_dir(Path::new("/v"), Host::WindowsX64),
            Path::new("/v/runtime-windows-x86_64")
        );
    }
}
