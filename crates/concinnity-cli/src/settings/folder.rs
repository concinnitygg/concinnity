//! The folders settings name in a project. A project may be anyone's, so one
//! it names has to be in it, links and all: an export empties folders, and a
//! link in the project may lead anywhere.

use std::path::{Component, Path};

use concinnity_host::store::links::stay_in;

/// Whether `folder`'s path alone stays in the project it is named in.
pub(super) fn stays(folder: &str) -> bool {
    Path::new(folder)
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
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
