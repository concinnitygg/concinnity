//! Moving several files of a project to the system's trash as one folder, and
//! back. They are gathered first in a folder of their own in the project's
//! `.concinnity/trashing`, each at its path in the project, and that folder
//! goes to the trash whole. Whatever is found there later goes back to its
//! place: a server that stopped partway left it, or the person took it out of
//! the trash.

use std::io;
use std::path::{Component, Path, PathBuf};

use concinnity_host::store::atomic::replace_durable;
use concinnity_host::store::source::{LIBRARY_MARKER, TOOL_TRASHING_DIR};
use serde::{Deserialize, Serialize};

use super::{assets_in, there, under};
use crate::api::agent::{Generated, Made};
use crate::authoring::named;
use crate::command::stays_under;
use crate::project::archive_dir;

// The file in a gathered folder that says what is in it.
const CONTENTS: &str = "restore.json";

// What the files gathered end with: an application's first, and those an agent
// may make.
const KINDS: [&str; 3] = ["jsonl", "hlsl", "md"];

// The longest name a gathered folder is given, in characters.
const NAME_LIMIT: usize = 60;

/// One file to gather.
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct Item {
    /// Its path in the project.
    pub(super) path: String,
    /// How the list of files agents made has it, when it does.
    pub(super) made: Option<Made>,
}

/// Hand `items` of the project at `root`, together in a folder called `name`,
/// to `discard`, and take them off the list of the files agents made. All of
/// them go or none does.
///
/// # Errors
///
/// When one of them cannot be moved or `discard` fails, with where they are if
/// they could not go back either.
pub(super) fn discard_together(
    root: &Path,
    name: &str,
    items: &[Item],
    discard: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<(), String> {
    let failed = |e: io::Error| format!("its files could not be gathered: {e}");
    let folder = make_folder(root, name).map_err(failed)?;
    let gathered = gather(root, &folder, items);
    let discarded = gathered.and_then(|()| {
        // Off the list first: a server that stops once they are in the trash
        // leaves none listed, and going back lists them again.
        unlist(root, items.iter().map(|item| item.path.as_str()));
        discard(&folder)
    });
    let Err(why) = discarded else {
        return Ok(());
    };
    match put_back(root, &folder) {
        Ok(in_the_way) if in_the_way.is_empty() => Err(why),
        Ok(in_the_way) => Err(format!(
            "{why}; its files are in {}, as others are in their place: {}",
            folder.display(),
            in_the_way.join(", ")
        )),
        Err(e) => Err(format!(
            "{why}; its files are in {}, as they could not go back: {e}",
            folder.display()
        )),
    }
}

/// Check that the file `path` names in the project at `root` can go to the
/// trash and back: an application's, or one of a kind gathered in the assets
/// folder or the archive, outside hidden folders, that no link is or leads to.
///
/// # Errors
///
/// When it cannot.
pub(super) fn check(root: &Path, path: &str) -> Result<(), String> {
    let assets = assets_in(root)?;
    goes_back(root, &assets, path)
        .and_then(|()| own_folders(root, path, false))
        .map_err(|e| e.to_string())?;
    if is_file(&under(root, path)) {
        Ok(())
    } else {
        Err(format!("{path} is not a file of its own"))
    }
}

/// Whether anything of the project at `root` waits to go back.
pub(super) fn waiting(root: &Path) -> bool {
    !folders(root).is_empty()
}

/// Put what was gathered in the project at `root`, and is still or again
/// there, back in its place, over no other file. Returns the files in the way,
/// where nothing of their folder went back.
///
/// # Errors
///
/// When a file cannot be moved.
pub(super) fn put_all_back(root: &Path) -> io::Result<Vec<String>> {
    let mut in_the_way = Vec::new();
    let mut failed = Ok(());
    for folder in folders(root) {
        match put_back(root, &folder) {
            Ok(files) => in_the_way.extend(files),
            // The others go back all the same.
            Err(e) => {
                let folder = named(root, &folder);
                failed = Err(io::Error::new(e.kind(), format!("{folder}: {e}")));
            }
        }
    }
    failed.map(|()| in_the_way)
}

// The gathered folders of the project at `root`: those that say what is in
// them, or hold nothing as a server stopped before it could say. None is a
// link.
fn folders(root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = trashing(root, false).and_then(std::fs::read_dir) else {
        return Vec::new();
    };
    let mut folders: Vec<PathBuf> = entries
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .map(|entry| entry.path())
        .filter(|folder| is_file(&folder.join(CONTENTS)) || holds_nothing(folder))
        .collect();
    folders.sort();
    folders
}

// The folder of the project at `root` files are gathered in, made when `make`
// and not there. It stays once empty, as the system restores into it.
fn trashing(root: &Path, make: bool) -> io::Result<PathBuf> {
    let marker = root.join(LIBRARY_MARKER);
    there(&marker, make)?;
    let folder = marker.join(TOOL_TRASHING_DIR);
    there(&folder, make)?;
    Ok(folder)
}

// Make a new folder to gather files in, called `name` as far as every system
// takes it, so the person knows it in the trash.
fn make_folder(root: &Path, name: &str) -> io::Result<PathBuf> {
    let trashing = trashing(root, true)?;
    let name: String = name
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*' => '-',
            c if c.is_control() => '-',
            c => c,
        })
        .take(NAME_LIMIT)
        .collect();
    let name = name.trim_matches([' ', '.']);
    let name = if name.is_empty() || crate::settings::reserved(name) {
        "app"
    } else {
        name
    };
    let mut n = 1_u32;
    loop {
        let folder = trashing.join(if n == 1 {
            name.to_string()
        } else {
            format!("{name} {n}")
        });
        match std::fs::create_dir(&folder) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => n += 1,
            made => return made.map(|()| folder),
        }
    }
}

// Move `items` into the new `folder`, once it says what is to be in it, so
// each can go back from there whenever this stops.
fn gather(root: &Path, folder: &Path, items: &[Item]) -> Result<(), String> {
    let gathering = |e: io::Error| format!("its files could not be gathered: {e}");
    for item in items {
        check(root, &item.path)?;
    }
    let contents = serde_json::to_vec(items).map_err(|e| gathering(e.into()))?;
    replace_durable(&folder.join(CONTENTS), &contents).map_err(gathering)?;
    for item in items {
        let to = under(folder, &item.path);
        to.parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::rename(under(root, &item.path), &to))
            .map_err(|e| format!("{} could not be moved: {e}", item.path))?;
    }
    Ok(())
}

// Put what is in the gathered `folder` back in the project at `root`, list it
// as it was among the files agents made, and take the folder away. Nothing
// moves when other files are in the way, which are returned.
fn put_back(root: &Path, folder: &Path) -> io::Result<Vec<String>> {
    let contents = match std::fs::read(folder.join(CONTENTS)) {
        Ok(contents) => contents,
        // It was made and nothing was moved yet.
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            tidy(folder);
            return Ok(Vec::new());
        }
        Err(e) => return Err(e),
    };
    let items: Vec<Item> = serde_json::from_slice(&contents)
        .map_err(|e| io::Error::other(format!("{CONTENTS} cannot be read: {e}")))?;
    let assets = assets_in(root).map_err(io::Error::other)?;
    let mut waiting = Vec::new();
    for item in items {
        // The folder may have come with the project, from anyone, so it puts
        // nothing where the project has no files of its own.
        goes_back(root, &assets, &item.path)?;
        own_folders(folder, &item.path, false)?;
        own_folders(root, &item.path, false)?;
        if is_file(&under(folder, &item.path)) {
            waiting.push(item);
        }
    }
    let in_the_way: Vec<String> = waiting
        .iter()
        .filter(|item| !is_free(&under(root, &item.path)))
        .map(|item| item.path.clone())
        .collect();
    if !in_the_way.is_empty() {
        unlist(root, in_the_way.iter().map(String::as_str));
        return Ok(in_the_way);
    }
    // Listed first, so none is taken for a person's when this stops partway.
    list_again(root, &waiting);
    let mut in_the_way = Vec::new();
    let mut failed = Ok(());
    for item in waiting {
        let placed = own_folders(root, &item.path, true)
            .and_then(|()| place(&under(folder, &item.path), &under(root, &item.path)));
        match placed {
            Ok(true) => {}
            Ok(false) => in_the_way.push(item.path),
            Err(e) => {
                failed = Err(io::Error::new(e.kind(), format!("{}: {e}", item.path)));
                break;
            }
        }
    }
    unlist(root, in_the_way.iter().map(String::as_str));
    failed?;
    if in_the_way.is_empty() {
        tidy(folder);
    }
    Ok(in_the_way)
}

// Check that `path` names a file that may be put in the project at `root`,
// whose assets folder is called `assets`: a `.jsonl` file directly in it, as an
// application's is, or one of a kind gathered in that folder or the archive,
// outside hidden folders.
fn goes_back(root: &Path, assets: &str, path: &str) -> io::Result<()> {
    stays_under(root, &under(root, path))?;
    let archive = named(root, &archive_dir(root));
    let path_in = Path::new(path);
    let top = path_in.components().count() == 1;
    let inside = [assets, &archive]
        .iter()
        .find_map(|folder| path_in.strip_prefix(folder).ok())
        .or_else(|| top.then_some(path_in));
    let kinds = if top { &KINDS[..1] } else { &KINDS[..] };
    let plain = |part: Component<'_>| matches!(part, Component::Normal(name) if !name.to_string_lossy().starts_with('.'));
    let taken = inside.is_some_and(|inside| {
        inside.components().all(plain)
            && inside
                .extension()
                .is_some_and(|kind| kinds.iter().any(|known| kind.eq_ignore_ascii_case(known)))
    });
    if taken {
        Ok(())
    } else {
        let not = format!("{path} is not a file of the project's assets");
        Err(io::Error::new(io::ErrorKind::InvalidInput, not))
    }
}

// Check that each folder on the way from `root` to the file `path` names in it
// is one of its own, not a link, making those that are not there when `make`.
fn own_folders(root: &Path, path: &str, make: bool) -> io::Result<()> {
    let parents = Path::new(path).parent().unwrap_or_else(|| Path::new(""));
    let mut folder = root.to_path_buf();
    for part in parents.components() {
        folder.push(part);
        match there(&folder, make) {
            Err(e) if e.kind() == io::ErrorKind::NotFound && !make => return Ok(()),
            checked => checked?,
        };
    }
    Ok(())
}

// List `items` in the project at `root` as agents' again, as they were.
fn list_again(root: &Path, items: &[Item]) {
    Generated::of(root).change(|files| {
        for item in items {
            if let Some(made) = &item.made {
                files
                    .entry(item.path.clone())
                    .or_insert_with(|| made.clone());
            }
        }
    });
}

// Take the files at `paths` in the project at `root` off the list of those
// agents made: they are gone, or another is there now.
fn unlist<'a>(root: &Path, paths: impl Iterator<Item = &'a str>) {
    Generated::of(root).change(|files| {
        for path in paths {
            files.remove(path);
        }
    });
}

/// Move the file at `from` to `to`, over no file but an empty one: false when
/// there is one.
///
/// # Errors
///
/// When the file cannot be moved.
pub(super) fn place(from: &Path, to: &Path) -> io::Result<bool> {
    // The name is taken first, so a file someone puts there meanwhile stays.
    let taken = match std::fs::File::create_new(to) {
        Ok(_) => true,
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => false,
        Err(e) => return Err(e),
    };
    if !is_free(to) {
        return Ok(false);
    }
    std::fs::rename(from, to).inspect_err(|_| {
        if taken && let Err(e) = std::fs::remove_file(to) {
            tracing::debug!("{} was not removed: {e}", to.display());
        }
    })?;
    Ok(true)
}

// Whether a file can be put at `path`: nothing is there, or an empty file, as a
// move that was cut short leaves, which holds nothing to lose.
fn is_free(path: &Path) -> bool {
    match path.symlink_metadata() {
        Ok(meta) => meta.is_file() && meta.len() == 0,
        Err(e) => e.kind() == io::ErrorKind::NotFound,
    }
}

fn is_file(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|meta| meta.is_file())
}

// Whether `folder` holds nothing but what is left of saying what is in it.
fn holds_nothing(folder: &Path) -> bool {
    std::fs::read_dir(folder).is_ok_and(|mut entries| {
        entries.all(|entry| entry.is_ok_and(|entry| says_contents(&entry)))
    })
}

// Whether `entry` says what is in its folder, or is a temporary file of
// writing that.
fn says_contents(entry: &std::fs::DirEntry) -> bool {
    entry.file_name().to_string_lossy().starts_with(CONTENTS)
        && entry.file_type().is_ok_and(|kind| kind.is_file())
}

// Take the gathered `folder` away, its files being out of it. Anything else a
// person put in it stays, with the folders it is in.
fn tidy(folder: &Path) {
    for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
        if says_contents(&entry)
            && let Err(e) = std::fs::remove_file(entry.path())
        {
            tracing::warn!("{} was not removed: {e}", entry.path().display());
        }
    }
    remove_empty(folder);
}

// Remove `folder` and the folders in it, but for those that hold a file.
fn remove_empty(folder: &Path) {
    for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
        if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            remove_empty(&entry.path());
        }
    }
    if let Err(e) = std::fs::remove_dir(folder) {
        tracing::debug!("{} was not removed: {e}", folder.display());
    }
}
