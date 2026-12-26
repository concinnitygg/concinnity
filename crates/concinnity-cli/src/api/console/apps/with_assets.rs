//! Deleting an application together with the files agents made for it, once
//! the person has seen how many go.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::going::{Going, Place};
use super::trashing::{self, Item};
use super::{Deleting, assets_in, file, folder, under};
use crate::api::agent::{Agents, Generated, MadeFiles, hex};
use crate::api::host::projects::Projects;
use crate::authoring::named;
use crate::command::stays_under;
use crate::project::archive_dir;

/// What of the files agents made would go with the application `params` name,
/// in the project or, when they say `archived`, its archive: how many `files`,
/// in which `folders`, how many of them were `edited` since, how many more
/// stay as others use them (`shared`), and what to give `apps/delete` for them
/// to go (`seen`). `blocked` says why none can go, when what others use is not
/// known. `saves` says whether saves go with it: those its runs kept, unless
/// its other copy shares them.
///
/// # Errors
///
/// When there is no such application.
pub(in crate::api::console) fn deletable(
    projects: &Projects,
    params: &Value,
) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let assets = assets_in(&root)?;
    let deleting = Deleting::asked(&root, &assets, file(params)?, params)?;
    Ok(found_for(&deleting))
}

// What [`deletable`] answers of `deleting`.
pub(super) fn found_for(deleting: &Deleting<'_>) -> Value {
    found(deleting).map_or_else(
        |why| json!({ "blocked": why, "saves": deleting.saves().is_some() }),
        |(_, going)| shown(deleting, &going),
    )
}

/// Put the files of applications that were on their way to the trash, or were
/// taken out of it, back in the project `params` name. Answers those that are
/// `in_the_way`, and why the rest `failed` to go back, if they did.
///
/// # Errors
///
/// When the folder is not a project in `projects`, or its files are busy.
pub(in crate::api::console) fn put_back(
    projects: &Projects,
    agents: &Agents,
    params: &Value,
) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    // Asked each time the page looks at the project, which mostly has none.
    let back = if trashing::waiting(&root) {
        agents.between_settled_runs(&root, || Ok(trashing::put_all_back(&root)))?
    } else {
        Ok(Vec::new())
    };
    let failed = back.as_ref().err().map(ToString::to_string);
    Ok(json!({ "in_the_way": back.unwrap_or_default(), "failed": failed }))
}

/// Hand the application and the files that go with it to `discard`, in one
/// folder, provided they are those `seen` stands for. Returns what would go
/// now, and moves nothing, when they are not.
///
/// # Errors
///
/// When what goes is not known, or it cannot be moved; all of it is then where
/// it was.
pub(super) fn delete(
    deleting: &Deleting<'_>,
    seen: &str,
    discard: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<Option<Value>, String> {
    let (made, going) = found(deleting)?;
    if going.files.is_empty() || token(&going) != seen {
        return Ok(Some(shown(deleting, &going)));
    }
    let Deleting {
        root, assets, app, ..
    } = deleting;
    let mut items = vec![Item {
        path: named(root, &app.path),
        made: None,
    }];
    items.extend(going.files.iter().map(|file| Item {
        path: format!("{assets}/{}", file.path),
        made: made.get(&file.path).cloned(),
    }));
    trashing::discard_together(root, &app.name, &items, discard)?;
    remove_emptied(&root.join(assets), &going);
    Ok(None)
}

// The files agents made, and what of them goes with the application.
fn found(deleting: &Deleting<'_>) -> Result<(MadeFiles, Going), String> {
    trashing::check(deleting.root, &named(deleting.root, &deleting.app.path))?;
    let made = Generated::of(deleting.root)
        .files()
        .map_err(|e| e.to_string())?;
    let archive = archive_dir(deleting.root);
    let place = Place {
        name: deleting.assets.to_string(),
        assets: deleting
            .root
            .join(deleting.assets)
            .canonicalize()
            .map_err(|e| format!("{} cannot be read: {e}", deleting.assets))?,
        archive: stays_under(deleting.root, &archive)
            .ok()
            .and_then(|()| archive.canonicalize().ok()),
    };
    let going = place.going(&deleting.app.path, deleting.inside(), &made)?;
    Ok((made, going))
}

// What the page shows of `going`.
fn shown(deleting: &Deleting<'_>, going: &Going) -> Value {
    let mut folders: BTreeMap<String, usize> = BTreeMap::new();
    for file in &going.files {
        let inside = file.path.rsplit_once('/').map(|(folder, _)| folder);
        let folder = inside.map_or_else(
            || deleting.assets.to_string(),
            |inside| format!("{}/{inside}", deleting.assets),
        );
        *folders.entry(folder).or_default() += 1;
    }
    let counted = |by: &str, (name, files): (&String, &usize)| json!({ by: name, "files": files });
    json!({
        "files": going.files.len(),
        "folders": folders.iter().map(|one| counted("folder", one)).collect::<Vec<_>>(),
        "edited": going.files.iter().filter(|file| file.edited).count(),
        "shared": going
            .shared
            .iter()
            .map(|(by, files)| counted("by", (by, files)))
            .collect::<Vec<_>>(),
        "seen": token(going),
        "blocked": null,
        "saves": deleting.saves().is_some(),
    })
}

// What stands for the files of `going` as they are now.
fn token(going: &Going) -> String {
    let mut hasher = Sha256::new();
    for file in &going.files {
        hasher.update(file.path.as_bytes());
        hasher.update([0]);
        hasher.update(file.hash.as_bytes());
        hasher.update([0]);
    }
    hex(&hasher.finalize())
}

// Remove the folders in the assets folder `assets` that held the files of
// `going` and hold nothing now, the deepest first.
fn remove_emptied(assets: &Path, going: &Going) {
    let folders: BTreeSet<&Path> = going
        .files
        .iter()
        .flat_map(|file| Path::new(&file.path).ancestors().skip(1))
        .filter(|folder| !folder.as_os_str().is_empty())
        .collect();
    // A folder sorts before what is in it.
    for folder in folders.into_iter().rev() {
        let folder = under(assets, &folder.to_string_lossy());
        if let Err(e) = std::fs::remove_dir(&folder) {
            tracing::debug!("{} was not removed: {e}", folder.display());
        }
    }
}

#[cfg(test)]
mod tests;
