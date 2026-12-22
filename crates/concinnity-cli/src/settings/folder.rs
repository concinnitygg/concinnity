//! The folders settings name in a project. A project may be anyone's, so one
//! it names has to be in it, links and all: an export empties folders, and a
//! link in the project may lead anywhere.

use std::path::{Component, Path};

use concinnity_host::store::links::stay_in;
use concinnity_host::store::paths::GENERATED;

/// Whether `folder`'s path alone stays in the project it is named in.
pub(super) fn stays(folder: &str) -> bool {
    Path::new(folder)
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
}

/// Check that `name` is one plain folder name that every system takes, or say
/// what it is instead, to follow the name in a sentence.
///
/// # Errors
///
/// When it is a path, hidden, or a name a file system reads as something else.
pub(super) fn plain(name: &str) -> Result<(), &'static str> {
    if name.is_empty() || name == "." || name == ".." {
        return Err("names no folder");
    }
    if name.contains(['/', '\\', ':']) || name.chars().any(char::is_control) {
        return Err("is a path");
    }
    if name.starts_with('.') {
        return Err("is hidden");
    }
    // On a machine with no per-user folder these are at the top of the project.
    if GENERATED
        .iter()
        .chain([&crate::project::PREVIEW_DIR])
        .any(|written| written.eq_ignore_ascii_case(name))
    {
        return Err("is a name the tools write under");
    }
    if name.ends_with([' ', '.']) || name.contains(['<', '>', '"', '|', '?', '*']) || reserved(name)
    {
        return Err("is not a name every system takes");
    }
    Ok(())
}

/// Whether Windows reserves `name`, whatever its extension.
pub(crate) fn reserved(name: &str) -> bool {
    let stem = name
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ["COM", "LPT"].iter().any(|device| {
            stem.strip_prefix(device)
                .is_some_and(|n| n.len() == 1 && n.bytes().all(|b| b.is_ascii_digit()))
        })
}

/// Check, as it is about to be used, that a link in the project at `project`
/// does not lead `folder`, the setting `name`, out of it. Only the person's own
/// settings name a folder whose path leaves the project, so one is let be. A
/// refusal says that `flag` names any folder.
///
/// # Errors
///
/// When a link on it leads out of the project or nowhere, or it cannot be read.
pub(super) fn check_links(
    project: &Path,
    name: &str,
    folder: &str,
    flag: &str,
) -> Result<(), String> {
    if !stays(folder) {
        return Ok(());
    }
    stay_in(project, Path::new(folder))
        .map_err(|e| format!("{name}: {e}; to write there, name the folder with {flag}"))
}
