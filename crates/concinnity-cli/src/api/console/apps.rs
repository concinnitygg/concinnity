//! The applications in a project folder, which the page shows a card for each,
//! and the pictures on those cards: the preview an application names, else
//! one taken while the application played or as an agent looked at it. An
//! application's file is named from the top of its project, as a session is
//! asked to open it, so one in the assets folder is `assets/app.jsonl`. The
//! archive keeps each at the same path under it.

mod assets;
mod going;
mod trashing;
mod with_assets;

use std::fs::File;
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use concinnity_cook::build_only::include::file_root;
use concinnity_host::scratch::Scratch;
use concinnity_host::store::atomic;
use concinnity_host::store::source::{LIBRARY_MARKER, TOOL_ARCHIVE_DIR, TOOL_THUMBNAILS_DIR};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::api::agent::sessions::Sessions;
use crate::api::agent::{Agents, Generated, hex, leave_behind};
use crate::api::feed::now;
use crate::api::host::projects::Projects;
use crate::api::picture;
use crate::authoring::named;
use crate::command::{App, app_at, apps_under, stays_under};
use crate::project::{assets_name, within_assets};
pub(super) use assets::assets;
pub(super) use with_assets::{deletable, put_back};

// The bytes every PNG starts with.
const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

// The largest preview image sent, in bytes.
const PREVIEW_BYTES: u64 = 16 * 1024 * 1024;

// How many bytes of a file's hash name its picture.
const DIGEST_BYTES: usize = 8;

// The longest edge of a picture taken for a card: twice the card's width, for
// a dense display.
const CAPTURED_EDGE: u32 = 640;

// How many pictures taken of one application are kept, the last of them its
// card's: the rest are for when what an agent changed is put back, and the
// card with it.
const CAPTURES: usize = 12;

/// Every application in the folder `params` names, in path order: its name,
/// its file as the project names it, and where its card's picture comes from:
/// `"named"` for the preview it names, `"captured"` for one taken of it, with
/// when as `taken`, or null for none. A new project has none.
///
/// # Errors
///
/// When the folder is not a project in `projects`.
pub(super) fn list(projects: &Projects, params: &Value) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let assets = &assets_in(&root)?;
    Ok(apps_in(&root, assets)
        .iter()
        .map(|app| {
            let file = named(&root, &app.path);
            let mut listed = json!({ "name": app.name, "file": file, "preview": null });
            if app.preview.is_some() {
                listed["preview"] = json!("named");
            } else if let Some((taken, _)) = kept(&root, &pictured(&root, assets, &app.path)) {
                listed["preview"] = json!("captured");
                listed["taken"] = json!(taken);
            }
            listed
        })
        .collect())
}

/// The picture on the card of the application in the `file` `params` names, a
/// PNG in base64: the preview it names, else the one taken of it, or null when
/// there is neither.
///
/// # Errors
///
/// When no application in the folder is in that file, or its picture is not a
/// PNG in the project.
pub(super) fn preview(projects: &Projects, params: &Value) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let assets = &assets_in(&root)?;
    let file = file(params)?;
    let app = app_in(&root, assets, file).ok_or_else(|| format!("no application is in {file}"))?;
    let png = if let Some(preview) = &app.preview {
        let assets = root.join(assets);
        let from = file_root(Some(&app.path), Some(&assets), Some(&assets))
            .unwrap_or_else(|| assets.clone());
        let failed = |why: &str| format!("the preview {preview} of {} {why}", app.name);
        Some(read_png(&assets, &from.join(preview), failed)?)
    } else {
        let failed = |why: &str| format!("the picture taken of {} {why}", app.name);
        kept(&root, &pictured(&root, assets, &app.path))
            .map(|(_, shot)| read_png(&root, &shot, failed))
            .transpose()?
    };
    Ok(json!({ "png": png.map(|png| BASE64.encode(png)) }))
}

// The application a request is to delete, and where it is.
struct Deleting<'a> {
    root: &'a Path,
    // The name of the project's assets folder.
    assets: &'a str,
    // Its file as the project names it, or the one it was archived from.
    file: &'a str,
    app: App,
    archived: bool,
}

impl<'a> Deleting<'a> {
    // The application in `file` of the project at `root`, whose assets folder
    // is called `assets`, or in its archive when `params` say `archived`.
    fn asked(
        root: &'a Path,
        assets: &'a str,
        file: &'a str,
        params: &Value,
    ) -> Result<Self, String> {
        let archived = params["archived"].as_bool().unwrap_or(false);
        let app = if archived {
            archived_in(root, assets, file)
                .ok_or_else(|| format!("no archived application is in {file}"))?
        } else {
            app_in(root, assets, file).ok_or_else(|| format!("no application is in {file}"))?
        };
        Ok(Self {
            root,
            assets,
            file,
            app,
            archived,
        })
    }

    // Its file's path in the assets folder, which the archive keeps.
    fn inside(&self) -> &str {
        within_assets(self.assets, self.file).unwrap_or(self.file)
    }

    // Whether a file is where its other copy would be: in the project for an
    // archived one, in the archive for one in the project. That one shares
    // what is kept about this one, whether or not it reads as an application.
    fn shared(&self) -> bool {
        let other = if self.archived {
            under(self.root, self.file)
        } else {
            under(&archive_dir(self.root), self.inside())
        };
        crate::per_user::present(&other)
    }

    // The folder its runs kept their saves in, when they kept any that its
    // other copy does not share.
    fn saves(&self) -> Option<PathBuf> {
        if self.shared() {
            return None;
        }
        crate::project::saves_kept(self.root, self.inside())
    }

    // It is gone: forget what is kept about it, unless its other copy shares
    // that.
    fn forget(&self) {
        if !self.shared() {
            forget_pictures(self.root, self.inside(), 0);
            Generated::of(self.root).change(|files| leave_behind(files, self.inside()));
        }
    }

    // Hand its `saves` to `discard` once it is gone. Says where they are when
    // they did not go.
    fn discard_saves(
        saves: Option<PathBuf>,
        discard: impl FnOnce(&Path) -> Result<(), String>,
    ) -> Option<String> {
        let saves = saves?;
        let why = discard(&saves).err()?;
        Some(format!("{}: {why}", saves.display()))
    }
}

/// Take the application in the `file` `params` names out of its project, or
/// out of its archive when `params` say `archived`, by handing its file, and
/// that file alone, to `discard`, which the server has move it to the
/// system's trash. The files it includes stay, as another application may
/// include them too, unless `params` give as `seen` what [`deletable`] said of
/// those agents made for it: they then go with it, in one folder. When they are
/// not the same any more nothing goes, and what would now is answered as
/// `changed`, as it is when `params` give as `saves` what [`deletable`] said of
/// its saves and that is no longer so. The folder its runs kept their saves in
/// goes to `discard` after it, unless its other copy, in the project or the
/// archive, shares them; `saves_kept` says where they are when they did not
/// go.
///
/// # Errors
///
/// When there is no such application, a link leads it out of the project, a
/// session is open or opening in the project, a prompt in the project or an
/// upload is changing its files, an application in the project is being
/// exported, or `discard` fails for its file.
pub(super) fn delete(
    projects: &Projects,
    agents: &Agents,
    params: &Value,
    mut discard: impl FnMut(&Path) -> Result<(), String>,
) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let assets = &assets_in(&root)?;
    let file = file(params)?;
    // Found with the runs held off, so it is the file there now.
    let found = || {
        let deleting = Deleting::asked(&root, assets, file, params)?;
        stays_under(&root, &deleting.app.path)
            .map_err(|e| format!("{file} is not deleted: {e}"))?;
        // A session there may be writing saves, or about to.
        if in_session(agents.sessions(), &root)? {
            return Err(format!(
                "{file} is not deleted while a session is open in its project; stop it first"
            ));
        }
        Ok::<_, String>(deleting)
    };
    let failed = |e: String| format!("{file} could not be moved to the trash: {e}");
    let changed = if let Some(seen) = params["seen"].as_str() {
        agents.between_settled_runs(&root, || {
            let deleting = found()?;
            let saves = deleting.saves();
            if saves_differ(params, saves.as_deref()) {
                return Ok((Some(with_assets::found_for(&deleting)), None));
            }
            let changed = with_assets::delete(&deleting, seen, &mut discard).map_err(failed)?;
            if changed.is_some() {
                return Ok((changed, None));
            }
            deleting.forget();
            Ok((None, Deleting::discard_saves(saves, &mut discard)))
        })?
    } else {
        agents.between_runs(&root, || {
            let deleting = found()?;
            let saves = deleting.saves();
            if saves_differ(params, saves.as_deref()) {
                return Ok((Some(with_assets::found_for(&deleting)), None));
            }
            discard(&deleting.app.path).map_err(failed)?;
            deleting.forget();
            Ok((None, Deleting::discard_saves(saves, &mut discard)))
        })?
    };
    Ok(match changed {
        (Some(changed), _) => json!({ "changed": changed }),
        (None, None) => json!({ "file": file }),
        (None, Some(why)) => json!({ "file": file, "saves_kept": why }),
    })
}

/// Move the application in the `file` `params` names into the project's
/// archive, at the same path under it, where no command finds it and the page
/// lists it apart. The files it includes stay where they are.
///
/// # Errors
///
/// When no application in the folder is in that file, one archived from the
/// same path is still there, a link leads either out of the project, a prompt
/// in the project or an upload is changing its files, an application in the
/// project is being exported, or the file cannot be moved.
pub(super) fn archive(
    projects: &Projects,
    agents: &Agents,
    params: &Value,
) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let assets = &assets_in(&root)?;
    let file = file(params)?;
    agents.between_runs(&root, || {
        let none = || format!("no application is in {file}");
        let app = app_in(&root, assets, file).ok_or_else(none)?;
        let to = under(&archive_dir(&root), within_assets(assets, file).ok_or_else(none)?);
        if shift(&root, &app.path, &to).map_err(|e| format!("{file} is not archived: {e}"))? {
            return Ok(());
        }
        Err(format!(
            "an application archived from {file} is still in the archive; restore it or move it to the trash first"
        ))
    })?;
    Ok(json!({ "file": file }))
}

/// Every application in the archive of the folder `params` names, in path
/// order: its name and the file it was archived from.
///
/// # Errors
///
/// When the folder is not a project in `projects`.
pub(super) fn archived(projects: &Projects, params: &Value) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let assets = &assets_in(&root)?;
    let archive = archive_dir(&root);
    if stays_under(&root, &archive).is_err() {
        return Ok(json!([]));
    }
    Ok(apps_under(&archive)
        .iter()
        .map(|app| json!({ "name": app.name, "file": archived_name(&root, assets, &app.path) }))
        .collect())
}

/// Put the archived application `params` name back at the file it was
/// archived from.
///
/// # Errors
///
/// When no archived application is in that file, another file is at its place
/// now, a link leads either out of the project, a prompt in the project or an
/// upload is changing its files, an application in the project is being
/// exported, or the file cannot be moved.
pub(super) fn restore(
    projects: &Projects,
    agents: &Agents,
    params: &Value,
) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let assets = &assets_in(&root)?;
    let file = file(params)?;
    agents.between_runs(&root, || {
        let app = archived_in(&root, assets, file)
            .ok_or_else(|| format!("no archived application is in {file}"))?;
        let to = under(&root, file);
        if !shift(&root, &app.path, &to).map_err(|e| format!("{file} is not restored: {e}"))? {
            return Err(format!(
                "{file} is in the project again; move or rename that file to restore this one"
            ));
        }
        Ok(())
    })?;
    Ok(json!({ "file": file }))
}

// The name of the assets folder of the project at `root`, which its archive
// keeps too: read from the project, as the archive has no settings.
fn assets_in(root: &Path) -> Result<String, String> {
    assets_name(root).map_err(|e| e.to_string())
}

// The applications of the project at `root`: those in its folder called
// `assets`.
fn apps_in(root: &Path, assets: &str) -> Vec<App> {
    apps_under(&root.join(assets))
}

// The application in `file`, as `root` names it, among [`apps_in`].
fn app_in(root: &Path, assets: &str, file: &str) -> Option<App> {
    app_at(&root.join(assets), within_assets(assets, file)?)
}

// The archived application of the project at `root` that came from `file`.
// The archive keeps each at its path in the assets folder, whatever that
// folder is called, so one archived before the folder was renamed is still
// found, and goes back to the folder as it is called now.
fn archived_in(root: &Path, assets: &str, file: &str) -> Option<App> {
    app_at(&archive_dir(root), within_assets(assets, file)?)
}

// The file the archived application at `path` goes back to, as the project
// at `root` names it.
fn archived_name(root: &Path, assets: &str, path: &Path) -> String {
    format!("{assets}/{}", named(&archive_dir(root), path))
}

/// The folder of the project at `root` that its archived applications are in.
pub(in crate::api) fn archive_dir(root: &Path) -> PathBuf {
    root.join(LIBRARY_MARKER).join(TOOL_ARCHIVE_DIR)
}

// The file the project at `root` names `file`, its parts pushed one by one, as
// a path that is verbatim on Windows takes no `/` between them.
fn under(root: &Path, file: &str) -> PathBuf {
    let mut path = root.to_path_buf();
    path.extend(Path::new(file).components());
    path
}

// Move the file at `from` to `to`, both under `root` and neither led out of it
// by a link, making the folders `to` needs: false, moving nothing, when a file
// is at `to` already. The name is taken first with a new empty file, which the
// move then replaces, so it never overwrites a file someone else put there.
fn shift(root: &Path, from: &Path, to: &Path) -> io::Result<bool> {
    stays_under(root, from)?;
    stays_under(root, to)?;
    if let Some(parent) = to.parent() {
        std::fs::create_dir_all(parent)?;
    }
    match File::create_new(to) {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Ok(false),
        Err(e) => return Err(e),
    }
    std::fs::rename(from, to).inspect_err(|_| {
        // Only the empty file this made is there to take away.
        #[expect(
            clippy::let_underscore_must_use,
            reason = "the move's own error is the one reported"
        )]
        let _ = std::fs::remove_file(to);
    })?;
    Ok(true)
}

// Whether `params` say what the person was shown of the saves, as `saves`, and
// it is not whether `saves` go now.
fn saves_differ(params: &Value, saves: Option<&Path>) -> bool {
    params["saves"]
        .as_bool()
        .is_some_and(|shown| shown != saves.is_some())
}

/// Move the file at `path` to the system's trash, where its user can restore
/// it.
///
/// # Errors
///
/// Why it could not be moved there.
pub(super) fn to_trash(path: &Path) -> Result<(), String> {
    trash_context().delete(path).map_err(|e| match e {
        trash::Error::Unknown { description } | trash::Error::Os { description, .. } => {
            system_said(&description).to_string()
        }
        other => other.to_string(),
    })
}

// What the system said in the trash library's `description` of a failure:
// what follows the library's own words on macOS, which name the path and the
// call, and all of it where it has none.
fn system_said(description: &str) -> &str {
    const CALL: &str = "`trashItemAtURL` failed: ";
    description
        .split_once(CALL)
        .map_or(description, |(_, said)| said)
}

// On macOS the file manager moves it at once, where the default asks Finder,
// which can hold the call on a permission prompt while the project's runs are
// held off.
#[cfg(target_os = "macos")]
fn trash_context() -> trash::TrashContext {
    use trash::macos::{DeleteMethod, TrashContextExtMacos as _};
    let mut context = trash::TrashContext::default();
    context.set_delete_method(DeleteMethod::NsFileManager);
    context
}

#[cfg(not(target_os = "macos"))]
fn trash_context() -> trash::TrashContext {
    trash::TrashContext::default()
}

/// Take the picture on the card of the application in the `file` `params`
/// names from the session playing it, and keep it in the project for the next
/// time the page shows the card. An application that names a preview keeps
/// that one. Answers the picture, a PNG in base64.
///
/// # Errors
///
/// When no application in the folder is in that file, it names a preview, the
/// open session is not playing it, or the picture cannot be taken or kept.
pub(super) fn capture(
    projects: &Projects,
    sessions: &Sessions,
    params: &Value,
) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let assets = &assets_in(&root)?;
    let file = file(params)?;
    let app = app_in(&root, assets, file).ok_or_else(|| format!("no application is in {file}"))?;
    if app.preview.is_some() {
        return Err(format!("{} names its own preview", app.name));
    }
    let playing = || -> Result<(), String> {
        let status = sessions.ask("session-status", json!({}))?;
        if plays(&status, &root, &app.path) {
            Ok(())
        } else {
            Err(format!("{} is not playing", app.name))
        }
    };
    playing()?;
    let shot = Scratch::file("card.png");
    sessions.ask("screenshot", json!({ "path": shot.path() }))?;
    // One that stopped or changed while the picture was taken may have drawn
    // something else.
    playing()?;
    let png =
        std::fs::read(shot.path()).map_err(|e| format!("the picture could not be read: {e}"))?;
    let png = picture::shrink(&png, CAPTURED_EDGE)?;
    keep_card(&root, assets, &app, &png)?;
    prune(&root);
    Ok(json!({ "png": BASE64.encode(png) }))
}

/// Keep `png`, which an agent's look drew of the whole application in `file` as
/// it starts, as the picture on its card, made as small as a play's, in the
/// project at `root`. An application that names a preview keeps that one.
///
/// # Errors
///
/// When no application is in that file, or the picture cannot be read or kept.
pub(in crate::api) fn keep_look(root: &Path, file: &str, png: &[u8]) -> Result<(), String> {
    let assets = &assets_in(root)?;
    let app = app_in(root, assets, file).ok_or_else(|| format!("no application is in {file}"))?;
    if app.preview.is_some() {
        return Ok(());
    }
    keep_card(root, assets, &app, &picture::shrink(png, CAPTURED_EDGE)?)
}

// Keep `png` as the picture on the card of `app`, in the project at `root`,
// whose assets folder is called `assets`.
fn keep_card(root: &Path, assets: &str, app: &App, png: &[u8]) -> Result<(), String> {
    keep(root, &pictured(root, assets, &app.path), png)
        .map_err(|e| format!("the picture of {} could not be kept: {e}", app.name))
}

/// The application in the `file` `params` names and the folder of its project.
///
/// # Errors
///
/// When the folder is not a project in `projects`, or no application in it is
/// in that file.
pub(in crate::api) fn asked(projects: &Projects, params: &Value) -> Result<(PathBuf, App), String> {
    let root = projects.admitted(folder(params)?)?;
    let file = file(params)?;
    let app = app_in(&root, &assets_in(&root)?, file)
        .ok_or_else(|| format!("no application is in {file}"))?;
    Ok((root, app))
}

fn folder(params: &Value) -> Result<&str, &'static str> {
    params["folder"].as_str().ok_or("a folder is needed")
}

fn file(params: &Value) -> Result<&str, &'static str> {
    params["file"].as_str().ok_or("a file is needed")
}

/// Whether a session is open in the project at `root`, whatever it runs, or
/// one is waiting to open anywhere.
///
/// # Errors
///
/// When the session's status cannot be read, so one may be.
pub(super) fn in_session(sessions: &Sessions, root: &Path) -> Result<bool, String> {
    let real = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let status = sessions
        .ask("session-status", json!({}))
        .map_err(|e| format!("whether a session of this project is open is not known: {e}"))?;
    let here = status["project"].as_str().map(|path| real(Path::new(path)));
    Ok(status["opening"] == true || status["open"] == true && here == Some(real(root)))
}

// Whether `status` is of a session the page opened to play the application in
// `world` of the project at `root`. A benchmark is left alone, as a picture
// would stall a frame it measures.
fn plays(status: &Value, root: &Path, world: &Path) -> bool {
    let real = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let at = |field: &str| status[field].as_str().map(|path| real(Path::new(path)));
    status["open"] == true
        && status["play"] == true
        && status["bench"] != true
        && status["look"] != true
        && status["demo"] != true
        && at("project") == Some(real(root))
        && at("world") == Some(real(world))
}

// What the picture of the application at `path` in the project at `root` is
// kept by: its path in the folder called `assets`, which an archived one has
// under the archive too, so a picture outlasts archiving and a renamed folder.
fn pictured(root: &Path, assets: &str, path: &Path) -> String {
    named(&root.join(assets), path)
}

// What the names of the pictures taken of the application in `file`, its path
// in the assets folder, begin with: a hash of it, so any name the project gives
// one makes a name a folder takes.
fn picture_key(file: &str) -> String {
    hex(&Sha256::digest(file)[..DIGEST_BYTES])
}

// The name of the picture taken at `taken`, in milliseconds since the Unix
// epoch, of the application `key` is of.
fn picture_name(key: &str, taken: u64) -> String {
    format!("{key}-{taken}.png")
}

// The key and the time in `name`, when it is one `picture_name` gives, which
// only a picture of the tools' own has.
fn picture_parts(name: &str) -> Option<(&str, u64)> {
    let (key, taken) = name.strip_suffix(".png")?.split_once('-')?;
    let digest = key.len() == DIGEST_BYTES * 2
        && key
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    let taken = taken.parse().ok()?;
    (digest && picture_name(key, taken) == name).then_some((key, taken))
}

// The folder of the project at `root` the pictures are kept in, made when
// `make` and not there. Never one a link stands for, which could lead a write
// or a removal anywhere in the project or out of it.
fn pictures(root: &Path, make: bool) -> io::Result<PathBuf> {
    let marker = root.join(LIBRARY_MARKER);
    let marker_made = there(&marker, make)?;
    let folder = marker.join(TOOL_THUMBNAILS_DIR);
    if let Err(e) = there(&folder, make) {
        // A folder made here for nothing is not left behind.
        if marker_made && let Err(e) = std::fs::remove_dir(&marker) {
            tracing::debug!("{} was not removed: {e}", marker.display());
        }
        return Err(e);
    }
    Ok(folder)
}

// Make sure `folder` is a directory of its own, making it when `make` and it is
// not there. Whether it was made.
fn there(folder: &Path, make: bool) -> io::Result<bool> {
    match std::fs::symlink_metadata(folder) {
        // A link is never a directory here, as its own metadata says.
        Ok(meta) if meta.is_dir() => Ok(false),
        Ok(_) => {
            let not = format!("{} is not a folder of its own", folder.display());
            Err(io::Error::other(not))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound && make => {
            std::fs::create_dir(folder).map(|()| true)
        }
        Err(e) => Err(e),
    }
}

// Every picture of the tools' own in `folder`, the pictures' folder: its
// application's key, when it was taken and its file. Links are left out.
fn pictures_in(folder: &Path) -> Vec<(String, u64, PathBuf)> {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    entries
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .filter_map(|entry| {
            let name = entry.file_name();
            let (key, taken) = picture_parts(name.to_str()?)?;
            Some((key.to_string(), taken, entry.path()))
        })
        .collect()
}

// The pictures kept of the application in `file`, as [`pictured`] gives it, in
// the project at `root`, and when each was taken, the last one last.
fn all_kept(root: &Path, file: &str) -> Vec<(u64, PathBuf)> {
    let Ok(folder) = pictures(root, false) else {
        return Vec::new();
    };
    let of = picture_key(file);
    let mut kept: Vec<_> = pictures_in(&folder)
        .into_iter()
        .filter(|(key, ..)| *key == of)
        .map(|(_, taken, shot)| (taken, shot))
        .collect();
    kept.sort();
    kept
}

// The last of [`all_kept`], which the card shows.
fn kept(root: &Path, file: &str) -> Option<(u64, PathBuf)> {
    all_kept(root, file).pop()
}

// Keep `png` as the last picture of the application in `file` in the project at
// `root`, in a folder the project's history leaves out, and no more than
// `CAPTURES` of it. A link where a file goes is replaced, not written through.
fn keep(root: &Path, file: &str, png: &[u8]) -> io::Result<()> {
    let folder = pictures(root, true)?;
    let ignore = folder.join(".gitignore");
    if !std::fs::symlink_metadata(&ignore).is_ok_and(|meta| meta.is_file()) {
        atomic::replace(&ignore, |out| out.write_all(b"*\n"))?;
    }
    let had = all_kept(root, file);
    // Past the last one's, should the clock have been set back.
    let taken = had.last().map_or(0, |(last, _)| last + 1).max(now());
    let name = picture_name(&picture_key(file), taken);
    atomic::replace(&folder.join(name), |out| out.write_all(png))?;
    let excess = (had.len() + 1).saturating_sub(CAPTURES);
    for (_, shot) in &had[..excess] {
        remove_picture(shot);
    }
    Ok(())
}

/// Remove the pictures taken since `since`, in milliseconds since the Unix
/// epoch, of the application in `file`, named from the assets folder, in the
/// project at `root`: all of them, given 0, once it is gone, or those that show
/// what was put back since. Its card then shows the one taken before.
pub(in crate::api) fn forget_pictures(root: &Path, file: &str, since: u64) {
    for (taken, shot) in all_kept(root, file) {
        if taken >= since {
            remove_picture(&shot);
        }
    }
}

fn remove_picture(shot: &Path) {
    if let Err(e) = std::fs::remove_file(shot) {
        tracing::debug!("{} was not removed: {e}", shot.display());
    }
}

// Remove the pictures kept for applications the project at `root` no longer
// has in it or in its archive, as one renamed or deleted leaves behind. Only
// the tools' own pictures are removed: files of their own with the names they
// give.
fn prune(root: &Path) {
    let Ok(folder) = pictures(root, false) else {
        return;
    };
    let Ok(assets) = assets_in(root) else {
        return;
    };
    let archive = archive_dir(root);
    let archived = if stays_under(root, &archive).is_ok() {
        apps_under(&archive)
    } else {
        Vec::new()
    };
    let current: Vec<String> = apps_in(root, &assets)
        .iter()
        .map(|app| picture_key(&pictured(root, &assets, &app.path)))
        .chain(
            archived
                .iter()
                .map(|app| picture_key(&named(&archive, &app.path))),
        )
        .collect();
    for (key, _, shot) in pictures_in(&folder) {
        if !current.contains(&key) {
            remove_picture(&shot);
        }
    }
}

// The PNG at `path`, which neither the path nor a link on it takes out of
// `root`, the project's folder or its assets folder. `failed` says why it
// cannot be read.
fn read_png(root: &Path, path: &Path, failed: impl Fn(&str) -> String) -> Result<Vec<u8>, String> {
    let (Ok(real), Ok(top)) = (path.canonicalize(), root.canonicalize()) else {
        return Err(failed("is not there"));
    };
    if !real.starts_with(top) {
        return Err(failed("is not in the project"));
    }
    let mut png = Vec::new();
    File::open(real)
        .and_then(|file| file.take(PREVIEW_BYTES + 1).read_to_end(&mut png))
        .map_err(|e| failed(&format!("could not be read: {e}")))?;
    if png.len() as u64 > PREVIEW_BYTES {
        return Err(failed("is too large"));
    }
    if png.starts_with(PNG_SIGNATURE) {
        Ok(png)
    } else {
        Err(failed("is not a PNG"))
    }
}

/// Pictures for the tests of what forgets them.
#[cfg(test)]
pub(in crate::api) mod taken {
    use super::*;

    /// Keep a picture of the application in `file`, named from the assets
    /// folder, as if taken at `at`.
    pub(in crate::api) fn keep(root: &Path, file: &str, at: u64) {
        let name = picture_name(&picture_key(file), at);
        std::fs::write(pictures(root, true).unwrap().join(name), PNG_SIGNATURE).unwrap();
    }

    /// When each picture kept of it was taken.
    pub(in crate::api) fn all(root: &Path, file: &str) -> Vec<u64> {
        all_kept(root, file).into_iter().map(|(at, _)| at).collect()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::{Arc, Mutex};

    use concinnity_testing::{TempTree, fixtures};
    use serde_json::Map;

    use super::*;
    use crate::api::agent::sessions::Sessions;
    use crate::api::console::settings::LiveSettings;
    use crate::api::feed::Feed;
    use crate::api::transport::server::{Executor, Reply};
    use crate::api::transport::tools::call_result;
    use crate::settings::ToolSettings;

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\nrest";

    fn app(name: &str, preview: &str) -> String {
        json!(["AppConfig", { "name": name, "preview": preview }]).to_string()
    }

    fn asked(tree: &TempTree, file: &str) -> Value {
        json!({ "folder": tree.path().to_string_lossy(), "file": file })
    }

    #[test]
    fn each_file_that_declares_an_application_is_listed() {
        let tree = TempTree::new();
        let projects = Projects::new([tree.path().to_path_buf()]);
        let list = |tree: &TempTree| list(&projects, &asked(tree, "")).unwrap();
        assert_eq!(list(&tree), json!([]), "a new project has none");

        tree.write("assets/arena.jsonl", app("Arena", "art/arena.png"));
        tree.write("assets/garden.jsonl", app("Garden", ""));
        tree.write("assets/props.jsonl", "[\"Logger\",{}]\n");
        tree.write("assets/areas/lamps/lamps.jsonl", "[\"PointLight\",{}]\n");
        tree.write(
            "assets/wrapper.jsonl",
            "[\"Include\",{\"path\":\"arena.jsonl\"}]\n",
        );
        // Only a file directly in the assets folder is an application.
        tree.write("assets/apps/deep.jsonl", app("Deep", ""));
        tree.write("top.jsonl", app("Top", ""));
        assert_eq!(
            list(&tree),
            json!([
                { "name": "Arena", "file": "assets/arena.jsonl", "preview": "named" },
                { "name": "Garden", "file": "assets/garden.jsonl", "preview": null },
            ])
        );
        let other = TempTree::new();
        assert!(super::list(&projects, &asked(&other, "")).is_err());
    }

    #[test]
    fn an_applications_preview_is_a_png_in_its_project() {
        let tree = TempTree::new();
        tree.write("work/secret.png", PNG);
        tree.write("work/assets/art/arena.png", PNG);
        tree.write("work/assets/art/notes.png", "text");
        for (file, preview) in [
            ("arena", "art/arena.png"),
            ("plain", ""),
            ("gone", "art/gone.png"),
            ("text", "art/notes.png"),
            ("outside", "../secret.png"),
        ] {
            tree.write(&format!("work/assets/{file}.jsonl"), app(file, preview));
        }
        // Files the list leaves out are no more an application here.
        tree.write("work/assets/props.jsonl", "[\"Logger\",{}]\n");
        for file in [
            "work/beside",
            "work/assets/.kept/arena",
            "work/assets/deep/arena",
        ] {
            tree.write(&format!("{file}.jsonl"), app(file, ""));
        }
        let projects = Projects::new([tree.join("work")]);
        let ask = |file: &str| {
            let folder = tree.join("work");
            let file = format!("assets/{file}");
            let params = json!({ "folder": folder.to_string_lossy(), "file": file });
            preview(&projects, &params)
        };
        assert_eq!(
            ask("arena.jsonl").unwrap(),
            json!({ "png": BASE64.encode(PNG) })
        );
        assert_eq!(ask("plain.jsonl").unwrap(), json!({ "png": null }));
        for (file, why) in [
            ("gone.jsonl", "is not there"),
            ("text.jsonl", "is not a PNG"),
            ("outside.jsonl", "is not in the project"),
            ("art/arena.png", "no application is in"),
            ("props.jsonl", "no application is in"),
            ("../beside.jsonl", "no application is in"),
            (".kept/arena.jsonl", "no application is in"),
            ("deep/arena.jsonl", "no application is in"),
        ] {
            let refused = ask(file).unwrap_err();
            assert!(refused.contains(why), "{refused}");
        }
    }

    #[test]
    fn deleting_an_application_discards_its_file_alone() {
        let tree = TempTree::new();
        tree.write("work/assets/arena.jsonl", app("Arena", ""));
        tree.write("work/assets/props.jsonl", "[\"Logger\",{}]\n");
        tree.write("work/assets/.kept/arena.jsonl", app("Kept", ""));
        tree.write("work/beside.jsonl", app("Beside", ""));
        let projects = Projects::new([tree.join("work")]);
        let agents = agents(&projects);
        let discarded = RefCell::new(Vec::<PathBuf>::new());
        let ask = |file: &str| {
            let params = json!({ "folder": tree.join("work").to_string_lossy(), "file": file });
            delete(&projects, &agents, &params, |path| {
                discarded.borrow_mut().push(path.to_path_buf());
                Ok(())
            })
        };
        assert_eq!(
            ask("assets/arena.jsonl").unwrap(),
            json!({ "file": "assets/arena.jsonl" })
        );
        assert_eq!(
            discarded.borrow().as_slice(),
            [tree
                .join("work")
                .canonicalize()
                .unwrap()
                .join("assets/arena.jsonl")]
        );
        for file in [
            "assets/props.jsonl",
            "assets/.kept/arena.jsonl",
            "beside.jsonl",
            "assets/../beside.jsonl",
            "assets/gone.jsonl",
        ] {
            let refused = ask(file).unwrap_err();
            assert!(refused.contains("no application is in"), "{refused}");
        }
        assert_eq!(discarded.borrow().len(), 1, "nothing else is discarded");

        let failed = delete(
            &projects,
            &agents,
            &json!({ "folder": tree.join("work").to_string_lossy(), "file": "assets/arena.jsonl" }),
            |_| Err("the trash is full".to_string()),
        );
        assert_eq!(
            failed.unwrap_err(),
            "assets/arena.jsonl could not be moved to the trash: the trash is full"
        );
    }

    // Prompts that never run in `projects`, whose changes wait only for them.
    fn agents(projects: &Projects) -> Agents {
        let settings = Arc::new(LiveSettings::new(ToolSettings::default(), None));
        Agents::new(
            Feed::default(),
            settings,
            projects.clone(),
            0,
            None,
            Sessions::idle(),
        )
    }

    // The archive keeps the project's own name for its assets folder, which
    // only the project's settings say.
    #[test]
    fn a_project_that_names_its_assets_folder_archives_and_restores() {
        let tree = TempTree::new();
        tree.write(".concinnity/settings.json", r#"{"assets_dir":"content"}"#);
        tree.write("content/arena.jsonl", app("Arena", ""));
        let projects = Projects::new([tree.path().to_path_buf()]);
        let agents = agents(&projects);
        let ask = |file: &str| asked(&tree, file);

        archive(&projects, &agents, &ask("content/arena.jsonl")).unwrap();
        assert!(!tree.join("content/arena.jsonl").exists());
        assert_eq!(list(&projects, &ask("")).unwrap(), json!([]));
        assert_eq!(
            archived(&projects, &ask("")).unwrap(),
            json!([{ "name": "Arena", "file": "content/arena.jsonl" }])
        );
        keep(tree.path(), "arena.jsonl", PNG).unwrap();
        // Renamed with one archived, the project still lists it, keeps its
        // picture, and puts it back in the folder as it is called now.
        tree.write(".concinnity/settings.json", r#"{"assets_dir":"art"}"#);
        tree.write("art/garden.jsonl", app("Garden", ""));
        keep(tree.path(), "garden.jsonl", PNG).unwrap();
        assert_eq!(
            archived(&projects, &ask("")).unwrap(),
            json!([{ "name": "Arena", "file": "art/arena.jsonl" }])
        );
        prune(tree.path());
        assert!(kept(tree.path(), "arena.jsonl").is_some());
        assert!(kept(tree.path(), "garden.jsonl").is_some());
        restore(&projects, &agents, &ask("art/arena.jsonl")).unwrap();
        assert!(tree.join("art/arena.jsonl").exists());
        assert_eq!(archived(&projects, &ask("")).unwrap(), json!([]));
    }

    #[test]
    fn an_archived_application_is_listed_apart_until_restored() {
        let tree = TempTree::new();
        tree.write("assets/arena.jsonl", app("Arena", ""));
        tree.write("assets/garden.jsonl", app("Garden", ""));
        tree.write("assets/props.jsonl", "[\"Logger\",{}]\n");
        let projects = Projects::new([tree.path().to_path_buf()]);
        let agents = agents(&projects);
        let ask = |file: &str| asked(&tree, file);
        let names = |listed: Value| -> Vec<String> {
            listed
                .as_array()
                .unwrap()
                .iter()
                .map(|app| app["file"].as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(archived(&projects, &ask("")).unwrap(), json!([]));

        archive(&projects, &agents, &ask("assets/arena.jsonl")).unwrap();
        assert!(!tree.join("assets/arena.jsonl").exists());
        assert_eq!(
            names(list(&projects, &ask("")).unwrap()),
            ["assets/garden.jsonl"]
        );
        assert_eq!(
            archived(&projects, &ask("")).unwrap(),
            json!([{ "name": "Arena", "file": "assets/arena.jsonl" }])
        );
        assert!(
            app_at(&tree.join("assets"), "arena.jsonl").is_none(),
            "no command finds it"
        );

        // One archived from the same path waits for the first to leave.
        tree.write("assets/arena.jsonl", app("Arena 2", ""));
        let refused = archive(&projects, &agents, &ask("assets/arena.jsonl")).unwrap_err();
        assert!(refused.contains("still in the archive"), "{refused}");
        let refused = restore(&projects, &agents, &ask("assets/arena.jsonl")).unwrap_err();
        assert!(refused.contains("in the project again"), "{refused}");
        std::fs::remove_file(tree.join("assets/arena.jsonl")).unwrap();

        restore(&projects, &agents, &ask("assets/arena.jsonl")).unwrap();
        assert_eq!(
            std::fs::read_to_string(tree.join("assets/arena.jsonl")).unwrap(),
            app("Arena", "")
        );
        assert_eq!(archived(&projects, &ask("")).unwrap(), json!([]));
        for refused in [
            archive(&projects, &agents, &ask("assets/props.jsonl")),
            archive(&projects, &agents, &ask("../garden.jsonl")),
            restore(&projects, &agents, &ask("assets/garden.jsonl")),
        ] {
            assert!(
                refused.unwrap_err().contains("no "),
                "only applications move"
            );
        }

        archive(&projects, &agents, &ask("assets/garden.jsonl")).unwrap();
        let mut params = ask("assets/garden.jsonl");
        params["archived"] = json!(true);
        let mut discarded = Vec::new();
        delete(&projects, &agents, &params, |path| {
            discarded.push(path.to_path_buf());
            Ok(())
        })
        .unwrap();
        assert_eq!(
            discarded,
            [tree
                .path()
                .canonicalize()
                .unwrap()
                .join(".concinnity")
                .join("archive")
                .join("garden.jsonl")]
        );
    }

    // A link that leads a project's archive, or an application's file, out of
    // the project moves nothing and hands nothing to the trash.
    #[cfg(unix)]
    #[test]
    fn no_link_leads_an_application_out_of_its_project() {
        use std::os::unix::fs::symlink;

        for linked in [".concinnity", ".concinnity/archive"] {
            let tree = TempTree::new();
            tree.write("work/assets/garden.jsonl", app("Garden", ""));
            tree.write("outside/archive/arena.jsonl", app("Arena", ""));
            tree.write("outside/arena.jsonl", app("Arena", ""));
            let target = if linked == ".concinnity" {
                "outside"
            } else {
                "outside/archive"
            };
            if linked != ".concinnity" {
                std::fs::create_dir_all(tree.join("work/.concinnity")).unwrap();
            }
            symlink(tree.join(target), tree.join("work").join(linked)).unwrap();
            let projects = Projects::new([tree.join("work")]);
            let agents = agents(&projects);
            let ask =
                |file: &str| json!({ "folder": tree.join("work").to_string_lossy(), "file": file });
            assert_eq!(
                archived(&projects, &ask("")).unwrap(),
                json!([]),
                "{linked}"
            );
            assert!(
                archive(&projects, &agents, &ask("assets/garden.jsonl")).is_err(),
                "{linked}"
            );
            assert!(tree.join("work/assets/garden.jsonl").exists(), "{linked}");
            assert!(
                restore(&projects, &agents, &ask("assets/arena.jsonl")).is_err(),
                "{linked}"
            );
            assert!(
                tree.join("outside/archive/arena.jsonl").exists(),
                "{linked}"
            );
            assert!(!tree.join("work/assets/arena.jsonl").exists(), "{linked}");
            let mut trashed = ask("assets/arena.jsonl");
            trashed["archived"] = json!(true);
            let refused = delete(&projects, &agents, &trashed, |_| {
                panic!("nothing is discarded")
            });
            assert!(refused.is_err(), "{linked}");
            assert!(
                tree.join("outside/archive/arena.jsonl").exists(),
                "{linked}"
            );
        }

        let tree = TempTree::new();
        tree.write("outside/arena.jsonl", app("Arena", ""));
        std::fs::create_dir_all(tree.join("work/assets")).unwrap();
        symlink(
            tree.join("outside/arena.jsonl"),
            tree.join("work/assets/arena.jsonl"),
        )
        .unwrap();
        let projects = Projects::new([tree.join("work")]);
        let agents = agents(&projects);
        let params =
            json!({ "folder": tree.join("work").to_string_lossy(), "file": "assets/arena.jsonl" });
        let refused = delete(&projects, &agents, &params, |_| {
            panic!("nothing is discarded")
        });
        assert!(refused.unwrap_err().contains("is not deleted"));
        assert!(archive(&projects, &agents, &params).is_err());
        assert!(tree.join("outside/arena.jsonl").exists());
    }

    // A host whose session has the status it is given, and whose screenshot
    // draws a solid picture larger than a card's and gives it `next`.
    #[derive(Clone, Default)]
    struct Host {
        status: Arc<Mutex<Value>>,
        next: Arc<Mutex<Option<Value>>>,
    }

    impl Host {
        fn set(&self, status: Value) {
            *self.status.lock().unwrap() = status;
        }
    }

    impl Executor for Host {
        fn call(&self, name: &str, arguments: Map<String, Value>, reply: Reply) {
            let status = self.status.lock().unwrap().clone();
            let answer = match name {
                "session-status" => Ok(status),
                "screenshot" if status["open"] == true => {
                    let png = fixtures::png::solid(1920, 1080, [40, 80, 120, 255]);
                    std::fs::write(arguments["path"].as_str().unwrap(), png).unwrap();
                    if let Some(next) = self.next.lock().unwrap().take() {
                        self.set(next);
                    }
                    Ok(json!({}))
                }
                _ => Err("no session is open".to_string()),
            };
            reply.send(call_result(answer));
        }
    }

    #[test]
    fn a_card_keeps_a_picture_of_its_application_at_play() {
        let tree = TempTree::new();
        tree.write("assets/arena.jsonl", app("Arena", ""));
        tree.write("assets/garden.jsonl", app("Garden", ""));
        tree.write("assets/art/named.png", PNG);
        tree.write("assets/named.jsonl", app("Named", "art/named.png"));
        let projects = Projects::new([tree.path().to_path_buf()]);
        let host = Host::default();
        let sessions = Sessions::new(host.clone(), host.clone());
        let playing = |file: &str, more: Value| {
            let mut status = json!({
                "open": true,
                "play": true,
                "project": tree.path(),
                "world": tree.join(file),
            });
            for (key, value) in more.as_object().unwrap() {
                status[key] = value.clone();
            }
            status
        };
        let capture = |file: &str| capture(&projects, &sessions, &asked(&tree, file));

        // A picture of an application since renamed or deleted.
        taken::keep(tree.path(), "gone.jsonl", 7);
        host.set(playing("assets/arena.jsonl", json!({})));
        let shot = capture("assets/arena.jsonl").unwrap();
        assert!(
            kept(tree.path(), "gone.jsonl").is_none(),
            "a capture clears what is left of others"
        );
        let png = BASE64.decode(shot["png"].as_str().unwrap()).unwrap();
        let info = png::Decoder::new(io::Cursor::new(&png))
            .read_info()
            .unwrap()
            .info()
            .clone();
        assert_eq!((info.width, info.height), (640, 360), "shrunk to a card's");
        assert_eq!(
            preview(&projects, &asked(&tree, "assets/arena.jsonl")).unwrap(),
            shot,
            "kept for the next visit"
        );
        let (at, picture) = kept(tree.path(), "arena.jsonl").unwrap();
        assert_eq!(
            list(&projects, &asked(&tree, "")).unwrap(),
            json!([
                {
                    "name": "Arena",
                    "file": "assets/arena.jsonl",
                    "preview": "captured",
                    "taken": at,
                },
                { "name": "Garden", "file": "assets/garden.jsonl", "preview": null },
                { "name": "Named", "file": "assets/named.jsonl", "preview": "named" },
            ])
        );
        assert_eq!(
            std::fs::read_to_string(picture.with_file_name(".gitignore")).unwrap(),
            "*\n",
            "left out of the project's history"
        );

        for (file, status, why) in [
            (
                "assets/named.jsonl",
                playing("assets/named.jsonl", json!({})),
                "names its own preview",
            ),
            (
                "assets/garden.jsonl",
                playing("assets/arena.jsonl", json!({})),
                "is not playing",
            ),
            (
                "assets/arena.jsonl",
                playing("assets/arena.jsonl", json!({ "play": false })),
                "is not playing",
            ),
            (
                "assets/arena.jsonl",
                playing("assets/arena.jsonl", json!({ "look": true })),
                "is not playing",
            ),
            (
                "assets/arena.jsonl",
                playing("assets/arena.jsonl", json!({ "bench": true })),
                "is not playing",
            ),
            (
                "assets/arena.jsonl",
                playing("assets/arena.jsonl", json!({ "open": false })),
                "is not playing",
            ),
            (
                "assets/props.jsonl",
                playing("assets/arena.jsonl", json!({})),
                "no application is in",
            ),
        ] {
            host.set(status);
            let refused = capture(file).unwrap_err();
            assert!(refused.contains(why), "{file}: {refused}");
        }
        assert!(kept(tree.path(), "garden.jsonl").is_none());

        let key = picture_key("arena.jsonl");
        assert_eq!(picture_parts(&picture_name(&key, 7)), Some((&*key, 7)));
        for name in [
            "notes.png",
            "0123456789abcdef.png",
            "0123456789ABCDEF-7.png",
            "0123456789abcdef-07.png",
            "0123456789abcdef-7.jpg",
            ".gitignore",
        ] {
            assert_eq!(picture_parts(name), None, "{name}");
        }

        // A session that moved on while the picture was taken may have drawn
        // another application.
        host.set(playing("assets/garden.jsonl", json!({})));
        *host.next.lock().unwrap() = Some(playing("assets/arena.jsonl", json!({})));
        let refused = capture("assets/garden.jsonl").unwrap_err();
        assert!(refused.contains("is not playing"), "{refused}");
        assert!(kept(tree.path(), "garden.jsonl").is_none());
    }

    // A pictures' folder that is a link may lead anywhere, the project's own
    // art among it: nothing is written or removed through it.
    #[cfg(unix)]
    #[test]
    fn no_picture_is_kept_or_pruned_through_a_link() {
        let tree = TempTree::new();
        tree.write("assets/arena.jsonl", app("Arena", ""));
        tree.write("art/notes.png", PNG);
        // Named as a picture of an application the project does not have.
        let art = tree
            .path()
            .join("art")
            .join(picture_name(&picture_key("gone.jsonl"), 7));
        std::fs::write(&art, PNG).unwrap();
        std::fs::create_dir(tree.path().join(LIBRARY_MARKER)).unwrap();
        std::os::unix::fs::symlink(
            "../art",
            tree.path().join(LIBRARY_MARKER).join(TOOL_THUMBNAILS_DIR),
        )
        .unwrap();
        let projects = Projects::new([tree.path().to_path_buf()]);
        let host = Host::default();
        host.set(json!({
            "open": true,
            "play": true,
            "project": tree.path(),
            "world": tree.join("assets/arena.jsonl"),
        }));
        let sessions = Sessions::new(host.clone(), host);
        let refused =
            capture(&projects, &sessions, &asked(&tree, "assets/arena.jsonl")).unwrap_err();
        assert!(refused.contains("not a folder of its own"), "{refused}");
        assert!(
            tree.path().join(LIBRARY_MARKER).is_dir(),
            "a marker that was there stays"
        );
        prune(tree.path());
        assert!(
            art.exists() && tree.join("art/notes.png").exists(),
            "the art survives"
        );
        assert!(!tree.join("art/.gitignore").exists());
        assert_eq!(
            list(&projects, &asked(&tree, "")).unwrap()[0]["preview"],
            Value::Null,
            "nothing through the link is taken for a picture"
        );
    }

    // The card shows the last picture kept, and the one before once those taken
    // since are forgotten, however the clock was set.
    #[test]
    fn a_card_goes_back_to_the_picture_taken_before() {
        let tree = TempTree::new();
        let root = tree.path();
        tree.write("assets/arena.jsonl", app("Arena", ""));
        let png = fixtures::png::solid(1536, 864, [40, 80, 120, 255]);
        let ahead = now() + 60_000;
        taken::keep(root, "arena.jsonl", 5);
        taken::keep(root, "arena.jsonl", ahead);
        taken::keep(root, "garden.jsonl", 9);
        keep_look(root, "assets/arena.jsonl", &png).unwrap();
        assert_eq!(taken::all(root, "arena.jsonl"), [5, ahead, ahead + 1]);
        let (_, last) = kept(root, "arena.jsonl").unwrap();
        let look = std::fs::read(last).unwrap();
        assert_eq!(look, picture::shrink(&png, CAPTURED_EDGE).unwrap());
        forget_pictures(root, "arena.jsonl", 6);
        assert_eq!(taken::all(root, "arena.jsonl"), [5]);
        assert_eq!(taken::all(root, "garden.jsonl"), [9], "another's stay");
        for _ in 0..CAPTURES {
            keep(root, "arena.jsonl", PNG).unwrap();
        }
        let all = taken::all(root, "arena.jsonl");
        assert_eq!(all.len(), CAPTURES);
        assert!(!all.contains(&5), "the oldest goes");
    }

    // An archived application keeps its picture for when it is restored; one
    // moved to the trash takes its picture with it.
    #[test]
    fn a_picture_stays_with_an_archived_application_and_goes_with_a_trashed_one() {
        let tree = TempTree::new();
        tree.write("assets/arena.jsonl", app("Arena", ""));
        tree.write("assets/garden.jsonl", app("Garden", ""));
        let projects = Projects::new([tree.path().to_path_buf()]);
        let agents = agents(&projects);
        let root = tree.path().canonicalize().unwrap();
        for file in ["arena.jsonl", "garden.jsonl"] {
            keep(&root, file, PNG).unwrap();
        }
        archive(&projects, &agents, &asked(&tree, "assets/arena.jsonl")).unwrap();
        prune(&root);
        assert!(
            kept(&root, "arena.jsonl").is_some(),
            "the archived one keeps it"
        );
        let trash = |params: &Value| {
            delete(&projects, &agents, params, |path| {
                std::fs::remove_file(path).map_err(|e| e.to_string())
            })
        };
        trash(&asked(&tree, "assets/garden.jsonl")).unwrap();
        assert!(kept(&root, "garden.jsonl").is_none());
        tree.write("assets/arena.jsonl", app("Arena 2", ""));
        let mut params = asked(&tree, "assets/arena.jsonl");
        params["archived"] = json!(true);
        trash(&params).unwrap();
        assert!(
            kept(&root, "arena.jsonl").is_some(),
            "the new one at that path keeps it"
        );
        trash(&asked(&tree, "assets/arena.jsonl")).unwrap();
        assert!(kept(&root, "arena.jsonl").is_none());
    }
    // An application's saves stay with it in the archive, and go to the trash
    // after it. One the trash did not take keeps them.
    #[test]
    fn saves_stay_with_an_archived_application_and_go_with_a_trashed_one() {
        let tree = TempTree::new();
        tree.write("assets/arena.jsonl", app("Arena", ""));
        tree.write("assets/garden.jsonl", app("Garden", ""));
        let projects = Projects::new([tree.path().to_path_buf()]);
        let agents = agents(&projects);
        let root = tree.path().canonicalize().unwrap();
        let saves = |file: &str| saves_of(&root, file);
        for file in ["arena.jsonl", "garden.jsonl"] {
            save(&root, file);
        }
        let discarded = RefCell::new(Vec::<PathBuf>::new());
        let trash = |params: &Value| {
            delete(&projects, &agents, params, |path| {
                discarded.borrow_mut().push(path.to_path_buf());
                remove(path)
            })
        };
        let go = |params: &Value| deletable(&projects, params).unwrap()["saves"].clone();

        let full = |_: &Path| Err("the trash is full".to_string());
        delete(
            &projects,
            &agents,
            &asked(&tree, "assets/garden.jsonl"),
            full,
        )
        .unwrap_err();
        assert!(saves("garden.jsonl").join("auto").is_file());

        archive(&projects, &agents, &asked(&tree, "assets/arena.jsonl")).unwrap();
        assert_eq!(go(&asked(&tree, "assets/garden.jsonl")), json!(true));
        assert_eq!(
            trash(&asked(&tree, "assets/garden.jsonl")).unwrap(),
            json!({ "file": "assets/garden.jsonl" })
        );
        assert_eq!(
            discarded.borrow().as_slice(),
            [root.join("assets/garden.jsonl"), saves("garden.jsonl")],
            "the application first, then its saves"
        );
        assert!(
            saves("arena.jsonl").join("auto").is_file(),
            "the archived one keeps them"
        );
        let mut archived = asked(&tree, "assets/arena.jsonl");
        archived["archived"] = json!(true);
        trash(&archived).unwrap();
        assert!(!saves("arena.jsonl").exists());
        // With none kept there is nothing to say goes.
        tree.write("assets/arena.jsonl", app("Arena", ""));
        assert_eq!(go(&asked(&tree, "assets/arena.jsonl")), json!(false));
        std::fs::remove_dir_all(saves("")).unwrap();
    }

    // The library's words on macOS, as a read-only saves directory gave them.
    #[test]
    fn a_trash_failure_is_told_in_the_systems_words() {
        let said = "\u{201c}arena.jsonl\u{201d} couldn\u{2019}t be moved to the trash because \
                    you don\u{2019}t have permission to access it.";
        let wrapped = format!(
            "While deleting '\"/Users/me/.concinnity/projects/proj-dbd530451c3a/saves/arena.jsonl\"', \
             `trashItemAtURL` failed: {said}"
        );
        assert_eq!(system_said(&wrapped), said);
        assert_eq!(system_said("Access is denied."), "Access is denied.");
    }

    // Saves kept, or gone, since the person was told what goes: nothing does,
    // and they are told again.
    #[test]
    fn nothing_goes_when_the_saves_are_not_as_the_person_saw() {
        let tree = TempTree::new();
        tree.write("assets/arena.jsonl", app("Arena", ""));
        let projects = Projects::new([tree.path().to_path_buf()]);
        let agents = agents(&projects);
        let root = tree.path().canonicalize().unwrap();
        let trash = |saves: bool| {
            let mut params = asked(&tree, "assets/arena.jsonl");
            params["saves"] = json!(saves);
            delete(&projects, &agents, &params, remove).unwrap()
        };

        let shown = deletable(&projects, &asked(&tree, "assets/arena.jsonl")).unwrap();
        assert_eq!(shown["saves"], false);
        save(&root, "arena.jsonl");
        let now = trash(false);
        assert_eq!(now["changed"]["saves"], true);
        assert!(tree.join("assets/arena.jsonl").is_file());
        assert!(saves_of(&root, "arena.jsonl").join("auto").is_file());

        assert_eq!(trash(true), json!({ "file": "assets/arena.jsonl" }));
        assert!(!saves_of(&root, "arena.jsonl").exists());
        std::fs::remove_dir_all(saves_of(&root, "")).unwrap();
    }

    // The application is in the trash by then, so the page is told where its
    // saves still are.
    #[test]
    fn saves_the_trash_does_not_take_are_named() {
        let tree = TempTree::new();
        tree.write("assets/arena.jsonl", app("Arena", ""));
        let projects = Projects::new([tree.path().to_path_buf()]);
        let agents = agents(&projects);
        let root = tree.path().canonicalize().unwrap();
        save(&root, "arena.jsonl");
        let saves = saves_of(&root, "arena.jsonl");

        let answer = delete(
            &projects,
            &agents,
            &asked(&tree, "assets/arena.jsonl"),
            |path| {
                if path.is_dir() {
                    Err("the trash is full".to_string())
                } else {
                    remove(path)
                }
            },
        )
        .unwrap();

        assert_eq!(
            answer["saves_kept"],
            json!(format!("{}: the trash is full", saves.display()))
        );
        assert!(!tree.join("assets/arena.jsonl").exists());
        assert!(saves.join("auto").is_file());
        std::fs::remove_dir_all(saves_of(&root, "")).unwrap();
    }

    // A file at the other copy's place keeps the saves for it, even one that
    // does not read as an application just now.
    #[test]
    fn saves_stay_while_any_file_is_where_the_other_copy_would_be() {
        let tree = TempTree::new();
        let projects = Projects::new([tree.path().to_path_buf()]);
        let agents = agents(&projects);
        let root = tree.path().canonicalize().unwrap();
        let trash = |params: &Value| delete(&projects, &agents, params, remove);
        let go = |params: &Value| deletable(&projects, params).unwrap()["saves"].clone();
        let in_project = asked(&tree, "assets/arena.jsonl");
        let mut archived = in_project.clone();
        archived["archived"] = json!(true);
        let half_edited = "[\"AppConfig\", {\"name\": ";

        // The archived one goes while the project's is half edited.
        tree.write("assets/arena.jsonl", app("Arena", ""));
        archive(&projects, &agents, &in_project).unwrap();
        tree.write("assets/arena.jsonl", half_edited);
        save(&root, "arena.jsonl");
        assert_eq!(go(&archived), json!(false));
        trash(&archived).unwrap();
        assert!(saves_of(&root, "arena.jsonl").join("auto").is_file());

        // The project's goes while the archived one is half edited.
        tree.write("assets/arena.jsonl", app("Arena", ""));
        tree.write(".concinnity/archive/arena.jsonl", half_edited);
        assert_eq!(go(&in_project), json!(false));
        trash(&in_project).unwrap();
        assert!(saves_of(&root, "arena.jsonl").join("auto").is_file());
        std::fs::remove_dir_all(saves_of(&root, "")).unwrap();
    }

    // A session in the project may be writing saves, or about to: one still
    // opening, one opened to look and not to play, and one waiting to open.
    #[test]
    fn nothing_is_deleted_while_a_session_is_open_or_opening_in_the_project() {
        let tree = TempTree::new();
        let other = TempTree::new();
        tree.write("assets/arena.jsonl", app("Arena", ""));
        tree.write("assets/garden.jsonl", app("Garden", ""));
        let projects = Projects::new([tree.path().to_path_buf()]);
        let host = Host::default();
        let settings = Arc::new(LiveSettings::new(ToolSettings::default(), None));
        let agents = Agents::new(
            Feed::default(),
            settings,
            projects.clone(),
            0,
            None,
            Sessions::new(host.clone(), host.clone()),
        );
        archive(&projects, &agents, &asked(&tree, "assets/garden.jsonl")).unwrap();
        let mut archived = asked(&tree, "assets/garden.jsonl");
        archived["archived"] = json!(true);
        let trash = |params: &Value| delete(&projects, &agents, params, remove);

        for status in [
            json!({ "open": true, "state": "opening", "project": tree.path() }),
            json!({ "open": true, "play": false, "look": true, "project": tree.path() }),
            json!({ "open": false, "opening": true }),
        ] {
            host.set(status.clone());
            for params in [&asked(&tree, "assets/arena.jsonl"), &archived] {
                let refused = trash(params).unwrap_err();
                assert!(
                    refused.contains("while a session is open"),
                    "{status}: {refused}"
                );
            }
        }
        assert!(tree.join("assets/arena.jsonl").is_file());

        // A host that cannot say may have one.
        let gone = Agents::new(
            Feed::default(),
            Arc::new(LiveSettings::new(ToolSettings::default(), None)),
            projects.clone(),
            0,
            None,
            Sessions::none(),
        );
        let refused = delete(
            &projects,
            &gone,
            &asked(&tree, "assets/arena.jsonl"),
            remove,
        );
        assert!(refused.unwrap_err().contains("is not known"));
        assert!(tree.join("assets/arena.jsonl").is_file());

        host.set(json!({ "open": true, "play": true, "project": other.path() }));
        trash(&asked(&tree, "assets/arena.jsonl")).unwrap();
        host.set(json!({ "open": false }));
        trash(&archived).unwrap();
    }

    // What a test's trash does with the file or folder handed to it.
    fn remove(path: &Path) -> Result<(), String> {
        if path.is_dir() {
            std::fs::remove_dir_all(path)
        } else {
            std::fs::remove_file(path)
        }
        .map_err(|e| e.to_string())
    }

    // Where the runs of `file`, in the assets folder of the project at `root`,
    // keep their saves.
    fn saves_of(root: &Path, file: &str) -> PathBuf {
        let project = crate::project::tree_for(root).unwrap();
        let file = project.content_root().join(file);
        crate::project::tree_running(&project, Some(&file)).saves_dir()
    }

    fn save(root: &Path, file: &str) {
        std::fs::create_dir_all(saves_of(root, file)).unwrap();
        std::fs::write(saves_of(root, file).join("auto"), "saved").unwrap();
    }
}
