//! Putting a release beside the others the install script and earlier updates
//! left, switching the command to it, and removing the ones no longer needed.
//!
//! What `cn` runs changes in one step, the switch. A process killed before it
//! leaves the command on the release it had, and one killed after it on the
//! new one.

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use super::install::{FOLDER_METADATA, Rename, clear, foreign_entry, names, with_path};
use super::release::Version;
use concinnity_api::installed::{Places, try_alone};
use concinnity_api::release_files::program_file;

// What a release on its way out is named, before its version.
const RETIRED: &str = ".old-";
// What the install scripts name the folder they unpack a release in.
const STAGING: &str = ".staging-";
// How old an install script's folder is before it counts as abandoned.
const ABANDONED: Duration = Duration::from_hours(24);

/// Fail unless the command is one an update may switch: a release's of
/// `places`, or none at all.
///
/// # Errors
///
/// When the command is something else.
pub(super) fn check_command(places: &Places) -> io::Result<()> {
    let command = places.command();
    if !concinnity_api::per_user::present(&command) || leads_to_a_release(places, &command) {
        return Ok(());
    }
    Err(io::Error::other(format!(
        "{} was not put there by the install script; move it aside and try again, or update it \
         the way it was installed",
        command.display()
    )))
}

// Whether the command is a link into the folder of releases. The release it
// names may be gone.
#[cfg(not(windows))]
fn leads_to_a_release(places: &Places, command: &Path) -> bool {
    linked_release(places, command).is_some()
}

// Whether the command is a copy of an installed release's.
#[cfg(windows)]
fn leads_to_a_release(places: &Places, command: &Path) -> bool {
    releases(places).is_ok_and(|found| {
        found.iter().any(|version| {
            let cn = places.release(version).join(program_file("cn"));
            same_file(&cn, command).unwrap_or(false)
        })
    })
}

// The name of the release folder the link `command` leads into.
#[cfg(not(windows))]
fn linked_release(places: &Places, command: &Path) -> Option<String> {
    let target = fs::read_link(command).ok()?;
    let release = target.parent()?;
    let versions = release.parent()?;
    let ours = versions == places.versions
        || matches!(
            (versions.canonicalize(), places.versions.canonicalize()),
            (Ok(a), Ok(b)) if a == b
        );
    ours.then(|| release.file_name()?.to_str().map(str::to_string))?
}

/// Put the release `staged` holds in place as `version`, and switch the
/// command to it. An installed release that is the same stays as it is, and
/// one that differs is replaced.
///
/// # Errors
///
/// When the release cannot be put in place or the command cannot be switched,
/// which leaves the command as it was.
pub(super) fn install(
    places: &Places,
    staged: &Path,
    version: &str,
    rename: Rename<'_>,
) -> io::Result<()> {
    place(places, staged, version, rename)?;
    switch(places, version, rename)
}

fn place(places: &Places, staged: &Path, version: &str, rename: Rename<'_>) -> io::Result<()> {
    let release = places.release(version);
    if !concinnity_api::per_user::present(&release) {
        return rename(staged, &release).map_err(|e| with_path(&e, &release));
    }
    if same_tree(staged, &release)? {
        return Ok(());
    }
    if !release.is_dir() || foreign_entry(&release)?.is_some() {
        return Err(io::Error::other(format!(
            "{} is in the way and holds files that are not part of a Concinnity release; \
             move it aside and try again",
            release.display()
        )));
    }
    let retired = retire(places, version, rename)?;
    if let Err(e) = rename(staged, &release) {
        rename(&retired, &release).map_err(|_stuck| {
            io::Error::other(format!(
                "{e}; the release that was there is in {}",
                retired.display()
            ))
        })?;
        return Err(with_path(&e, &release));
    }
    let _next_time = fs::remove_dir_all(&retired);
    Ok(())
}

// Rename the release `version` out of the way, so that one half removed is
// never taken for a release.
fn retire(places: &Places, version: &str, rename: Rename<'_>) -> io::Result<PathBuf> {
    let retired = places.versions.join(format!("{RETIRED}{version}"));
    clear(&retired)?;
    let release = places.release(version);
    rename(&release, &retired).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!(
                "could not replace {}: {e}; close any running cn or concinnity and try again",
                release.display()
            ),
        )
    })?;
    Ok(retired)
}

#[cfg(not(windows))]
fn switch(places: &Places, version: &str, rename: Rename<'_>) -> io::Result<()> {
    let command = places.command();
    let new = places.bin.join(".cn.new");
    fs::create_dir_all(&places.bin).map_err(|e| with_path(&e, &places.bin))?;
    remove_if_there(&new)?;
    let cn = places.release(version).join(program_file("cn"));
    std::os::unix::fs::symlink(&cn, &new).map_err(|e| with_path(&e, &new))?;
    rename(&new, &command).map_err(|e| with_path(&e, &command))
}

#[cfg(windows)]
fn switch(places: &Places, version: &str, rename: Rename<'_>) -> io::Result<()> {
    switch_copy(places, version, rename)
}

// Switch a command that is a copy. A running program cannot be replaced on
// Windows but can be renamed, so the old one moves aside first. A process
// killed between the two renames leaves no command until the next install.
#[cfg(any(windows, test))]
fn switch_copy(places: &Places, version: &str, rename: Rename<'_>) -> io::Result<()> {
    let command = places.command();
    let new = places.bin.join(program_file(".cn.new"));
    fs::create_dir_all(&places.bin).map_err(|e| with_path(&e, &places.bin))?;
    let cn = places.release(version).join(program_file("cn"));
    fs::copy(&cn, &new).map_err(|e| with_path(&e, &new))?;
    clear_old_commands(places);
    if !command.exists() {
        return rename(&new, &command).map_err(|e| with_path(&e, &command));
    }
    // One still running from an earlier switch keeps its name.
    let old = (0..u32::MAX)
        .map(|n| places.bin.join(program_file(&format!(".cn.old-{n}"))))
        .find(|old| !old.exists())
        .ok_or_else(|| io::Error::other("no free name for the old cn"))?;
    rename(&command, &old).map_err(|e| with_path(&e, &command))?;
    if let Err(e) = rename(&new, &command) {
        rename(&old, &command).map_err(|_stuck| {
            io::Error::other(format!("{e}; the old cn is in {}", old.display()))
        })?;
        return Err(with_path(&e, &command));
    }
    Ok(())
}

// Remove the commands earlier switches moved aside, but for those that run.
#[cfg(any(windows, test))]
fn clear_old_commands(places: &Places) {
    for name in names(&places.bin).unwrap_or_default() {
        if name
            .to_str()
            .is_some_and(|name| name.starts_with(".cn.old-"))
        {
            let _running = fs::remove_file(places.bin.join(name));
        }
    }
}

/// Remove every installed release but the ones named in `keep`, the one the
/// command leads to and any a process still runs. What cannot be removed waits
/// for the next update.
pub(super) fn prune(places: &Places, keep: &[&str], rename: Rename<'_>) {
    #[cfg(not(windows))]
    let linked = linked_release(places, &places.command());
    #[cfg(windows)]
    let linked: Option<String> = None;
    for version in releases(places).unwrap_or_default() {
        if keep.contains(&version.as_str()) || linked.as_ref() == Some(&version) {
            continue;
        }
        let lock = places.lock(&version);
        let Ok(Some(_alone)) = try_alone(&lock) else {
            continue;
        };
        if let Ok(retired) = retire(places, &version, rename) {
            let _next_time = fs::remove_dir_all(retired);
            let _next_time = fs::remove_file(&lock);
        }
    }
}

/// Whether a process still runs an installed release other than `version`.
pub(super) fn others_in_use(places: &Places, version: &str) -> bool {
    releases(places).is_ok_and(|found| {
        found
            .iter()
            .any(|other| other != version && matches!(try_alone(&places.lock(other)), Ok(None)))
    })
}

/// Remove what an update or an install script that was killed left behind.
pub(super) fn clear_leftovers(places: &Places) {
    for name in names(&places.versions).unwrap_or_default() {
        let Some(text) = name.to_str() else { continue };
        let path = places.versions.join(&name);
        if text.starts_with(RETIRED) {
            let _next_time = clear(&path);
        } else if text.starts_with(STAGING) && is_abandoned(&path) {
            let _next_time = fs::remove_dir_all(&path);
        }
    }
}

fn is_abandoned(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| {
        meta.is_dir()
            && meta.modified().is_ok_and(|at| {
                SystemTime::now()
                    .duration_since(at)
                    .is_ok_and(|age| age > ABANDONED)
            })
    })
}

// The versions installed: each folder named for one that holds nothing but a
// release.
fn releases(places: &Places) -> io::Result<Vec<String>> {
    Ok(names(&places.versions)?
        .iter()
        .filter_map(|name| release_name(name))
        .filter(|version| {
            let dir = places.release(version);
            fs::symlink_metadata(&dir).is_ok_and(|meta| meta.is_dir())
                && foreign_entry(&dir).is_ok_and(|entry| entry.is_none())
        })
        .map(str::to_string)
        .collect())
}

fn release_name(name: &OsStr) -> Option<&str> {
    let name = name.to_str()?;
    (Version::parse(name)?.to_string() == name).then_some(name)
}

#[cfg(not(windows))]
fn remove_if_there(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(with_path(&e, path)),
        _ => Ok(()),
    }
}

// Whether `a` and `b` are folders of the same files, whatever Finder left in
// them. A release's folders nest a few deep, as `a`, which an update just
// unpacked, does.
fn same_tree(a: &Path, b: &Path) -> io::Result<bool> {
    let (kind_a, kind_b) = (fs::symlink_metadata(a)?, fs::symlink_metadata(b)?);
    if kind_a.is_file() && kind_b.is_file() {
        return same_file(a, b);
    }
    if !(kind_a.is_dir() && kind_b.is_dir()) {
        return Ok(false);
    }
    let files = |dir| -> io::Result<Vec<_>> {
        let mut files = names(dir)?;
        files.retain(|name| name != FOLDER_METADATA);
        Ok(files)
    };
    let found = files(a)?;
    if found != files(b)? {
        return Ok(false);
    }
    for name in found {
        if !same_tree(&a.join(&name), &b.join(&name))? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn same_file(a: &Path, b: &Path) -> io::Result<bool> {
    if fs::metadata(a)?.len() != fs::metadata(b)?.len() {
        return Ok(false);
    }
    Ok(fs::read(a)? == fs::read(b)?)
}

#[cfg(test)]
#[path = "versions_tests.rs"]
mod tests;
