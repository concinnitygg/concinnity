//! The applications in a project folder, which the page shows a card for each.

use std::fs::File;
use std::io::{ErrorKind, Read as _};
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use concinnity_cook::build_only::include::file_root;
use concinnity_host::store::source::{LIBRARY_MARKER, TOOL_ARCHIVE_DIR};
use serde_json::{Value, json};

use crate::api::agent::Agents;
use crate::api::host::projects::Projects;
use crate::authoring::named;
use crate::command::{App, app_at, apps_under, stays_under};

// The bytes every PNG starts with.
const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

// The largest preview image sent, in bytes.
const PREVIEW_BYTES: u64 = 16 * 1024 * 1024;

/// Every application in the folder `params` names, in path order: its name,
/// its file as the project names it, and whether it names a preview image. A
/// new project has none.
///
/// # Errors
///
/// When the folder is not a project in `projects`.
pub(super) fn list(projects: &Projects, params: &Value) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    Ok(apps_under(&root)
        .iter()
        .map(|app| {
            json!({
                "name": app.name,
                "file": named(&root, &app.path),
                "preview": app.preview.is_some(),
            })
        })
        .collect())
}

/// The preview image of the application in the `file` `params` names, a PNG in
/// base64, or null when it names none.
///
/// # Errors
///
/// When no application in the folder is in that file, or its preview is not a
/// PNG in the project.
pub(super) fn preview(projects: &Projects, params: &Value) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let file = file(params)?;
    let app = app_at(&root, file).ok_or_else(|| format!("no application is in {file}"))?;
    let png = match &app.preview {
        Some(preview) => Some(read_png(&root, &app, preview)?),
        None => None,
    };
    Ok(json!({ "png": png.map(|png| BASE64.encode(png)) }))
}

/// Take the application in the `file` `params` names out of its project, or
/// out of its archive when `params` say `archived`, by handing its file, and
/// that file alone, to `discard`, which the server has move it to the
/// system's trash. The files it includes stay, as another application may
/// include them too.
///
/// # Errors
///
/// When there is no such application, a link leads it out of the project, a
/// prompt in the project or an upload is changing its files, or `discard`
/// fails.
pub(super) fn delete(
    projects: &Projects,
    agents: &Agents,
    params: &Value,
    discard: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let file = file(params)?;
    let archived = params["archived"].as_bool().unwrap_or(false);
    agents.between_runs(&root, || {
        // Found with the runs held off, so it is the file there now.
        let app = if archived {
            app_at(&archive_dir(&root), file)
                .ok_or_else(|| format!("no archived application is in {file}"))?
        } else {
            app_at(&root, file).ok_or_else(|| format!("no application is in {file}"))?
        };
        stays_under(&root, &app.path).map_err(|e| format!("{file} is not deleted: {e}"))?;
        discard(&app.path).map_err(|e| format!("{file} could not be moved to the trash: {e}"))?;
        if archived {
            prune(&archive_dir(&root), &app.path);
        }
        Ok(())
    })?;
    Ok(json!({ "file": file }))
}

/// Move the application in the `file` `params` names into the project's
/// archive, at the same path under it, where no command finds it and the page
/// lists it apart. The files it includes stay where they are.
///
/// # Errors
///
/// When no application in the folder is in that file, one archived from the
/// same path is still there, a link leads either out of the project, a prompt
/// in the project or an upload is changing its files, or the file cannot be
/// moved.
pub(super) fn archive(
    projects: &Projects,
    agents: &Agents,
    params: &Value,
) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let file = file(params)?;
    agents.between_runs(&root, || {
        let app = app_at(&root, file).ok_or_else(|| format!("no application is in {file}"))?;
        let to = under(&archive_dir(&root), file);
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
    let archive = archive_dir(&root);
    if stays_under(&root, &archive).is_err() {
        return Ok(json!([]));
    }
    Ok(apps_under(&archive)
        .iter()
        .map(|app| json!({ "name": app.name, "file": named(&archive, &app.path) }))
        .collect())
}

/// Put the archived application `params` name back at the file it was
/// archived from.
///
/// # Errors
///
/// When no archived application is in that file, another file is at its place
/// now, a link leads either out of the project, a prompt in the project or an
/// upload is changing its files, or the file cannot be moved.
pub(super) fn restore(
    projects: &Projects,
    agents: &Agents,
    params: &Value,
) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let file = file(params)?;
    agents.between_runs(&root, || {
        let app = app_at(&archive_dir(&root), file)
            .ok_or_else(|| format!("no archived application is in {file}"))?;
        let to = under(&root, file);
        if !shift(&root, &app.path, &to).map_err(|e| format!("{file} is not restored: {e}"))? {
            return Err(format!(
                "{file} is in the project again; move or rename that file to restore this one"
            ));
        }
        prune(&archive_dir(&root), &app.path);
        Ok(())
    })?;
    Ok(json!({ "file": file }))
}

// The folder of the project at `root` that its archived applications are in.
fn archive_dir(root: &Path) -> PathBuf {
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
fn shift(root: &Path, from: &Path, to: &Path) -> std::io::Result<bool> {
    stays_under(root, from)?;
    stays_under(root, to)?;
    if let Some(parent) = to.parent() {
        std::fs::create_dir_all(parent)?;
    }
    match File::create_new(to) {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::AlreadyExists => return Ok(false),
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

// Take away the folders `moved`, a file that has left the archive at
// `archive`, was in that are empty now. The archive itself stays, so the
// tools' folder never goes empty, which would mark the project as a library.
fn prune(archive: &Path, moved: &Path) {
    for dir in moved.ancestors().skip(1) {
        if dir == archive || !dir.starts_with(archive) || std::fs::remove_dir(dir).is_err() {
            break;
        }
    }
}

/// Move the file at `path` to the system's trash, where its user can restore
/// it.
///
/// # Errors
///
/// Why it could not be moved there.
pub(super) fn to_trash(path: &Path) -> Result<(), String> {
    trash_context().delete(path).map_err(|e| e.to_string())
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

fn folder(params: &Value) -> Result<&str, &'static str> {
    params["folder"].as_str().ok_or("a folder is needed")
}

fn file(params: &Value) -> Result<&str, &'static str> {
    params["file"].as_str().ok_or("a file is needed")
}

// The PNG `app` names as `preview`, which neither the path nor a link on it
// takes out of the project at `root`.
fn read_png(root: &Path, app: &App, preview: &str) -> Result<Vec<u8>, String> {
    let failed = |why: &str| format!("the preview {preview} of {} {why}", app.name);
    let from = file_root(Some(&app.path), Some(root), Some(root)).unwrap_or_else(|| root.into());
    let (Ok(real), Ok(top)) = (from.join(preview).canonicalize(), root.canonicalize()) else {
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

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::Arc;

    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::agent::sessions::Sessions;
    use crate::api::console::settings::LiveSettings;
    use crate::api::feed::Feed;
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

        tree.write("arena.jsonl", app("Arena", "art/arena.png"));
        tree.write("apps/garden.jsonl", app("Garden", ""));
        tree.write("props.jsonl", "[\"Logger\",{}]\n");
        tree.write("areas/lamps/lamps.jsonl", "[\"PointLight\",{}]\n");
        tree.write(
            "wrapper.jsonl",
            "[\"Include\",{\"path\":\"arena.jsonl\"}]\n",
        );
        assert_eq!(
            list(&tree),
            json!([
                { "name": "Garden", "file": "apps/garden.jsonl", "preview": false },
                { "name": "Arena", "file": "arena.jsonl", "preview": true },
            ])
        );
        let other = TempTree::new();
        assert!(super::list(&projects, &asked(&other, "")).is_err());
    }

    #[test]
    fn an_applications_preview_is_a_png_in_its_project() {
        let tree = TempTree::new();
        tree.write("secret.png", PNG);
        tree.write("work/art/arena.png", PNG);
        tree.write("work/art/notes.png", "text");
        for (file, preview) in [
            ("arena", "art/arena.png"),
            ("plain", ""),
            ("gone", "art/gone.png"),
            ("text", "art/notes.png"),
            ("outside", "../secret.png"),
        ] {
            tree.write(&format!("work/{file}.jsonl"), app(file, preview));
        }
        // Files the list leaves out are no more an application here.
        tree.write("work/props.jsonl", "[\"Logger\",{}]\n");
        tree.write("work/target/CACHEDIR.TAG", "");
        for file in ["beside", "work/.kept/arena", "work/target/arena"] {
            tree.write(&format!("{file}.jsonl"), app(file, ""));
        }
        let projects = Projects::new([tree.join("work")]);
        let ask = |file: &str| {
            let folder = tree.join("work");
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
            ("target/arena.jsonl", "no application is in"),
        ] {
            let refused = ask(file).unwrap_err();
            assert!(refused.contains(why), "{refused}");
        }
    }

    #[test]
    fn deleting_an_application_discards_its_file_alone() {
        let tree = TempTree::new();
        tree.write("work/arena.jsonl", app("Arena", ""));
        tree.write("work/props.jsonl", "[\"Logger\",{}]\n");
        tree.write("work/.kept/arena.jsonl", app("Kept", ""));
        tree.write("beside.jsonl", app("Beside", ""));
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
            ask("arena.jsonl").unwrap(),
            json!({ "file": "arena.jsonl" })
        );
        assert_eq!(
            discarded.borrow().as_slice(),
            [tree
                .join("work")
                .canonicalize()
                .unwrap()
                .join("arena.jsonl")]
        );
        for file in [
            "props.jsonl",
            ".kept/arena.jsonl",
            "../beside.jsonl",
            "gone.jsonl",
        ] {
            let refused = ask(file).unwrap_err();
            assert!(refused.contains("no application is in"), "{refused}");
        }
        assert_eq!(discarded.borrow().len(), 1, "nothing else is discarded");

        let failed = delete(
            &projects,
            &agents,
            &json!({ "folder": tree.join("work").to_string_lossy(), "file": "arena.jsonl" }),
            |_| Err("the trash is full".to_string()),
        );
        assert_eq!(
            failed.unwrap_err(),
            "arena.jsonl could not be moved to the trash: the trash is full"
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
            Sessions::none(),
        )
    }

    #[test]
    fn an_archived_application_is_listed_apart_until_restored() {
        let tree = TempTree::new();
        tree.write("apps/arena.jsonl", app("Arena", ""));
        tree.write("garden.jsonl", app("Garden", ""));
        tree.write("props.jsonl", "[\"Logger\",{}]\n");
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

        archive(&projects, &agents, &ask("apps/arena.jsonl")).unwrap();
        assert!(!tree.join("apps/arena.jsonl").exists());
        assert_eq!(names(list(&projects, &ask("")).unwrap()), ["garden.jsonl"]);
        assert_eq!(
            archived(&projects, &ask("")).unwrap(),
            json!([{ "name": "Arena", "file": "apps/arena.jsonl" }])
        );
        assert!(
            app_at(tree.path(), "apps/arena.jsonl").is_none(),
            "no command finds it"
        );

        // One archived from the same path waits for the first to leave.
        tree.write("apps/arena.jsonl", app("Arena 2", ""));
        let refused = archive(&projects, &agents, &ask("apps/arena.jsonl")).unwrap_err();
        assert!(refused.contains("still in the archive"), "{refused}");
        let refused = restore(&projects, &agents, &ask("apps/arena.jsonl")).unwrap_err();
        assert!(refused.contains("in the project again"), "{refused}");
        std::fs::remove_file(tree.join("apps/arena.jsonl")).unwrap();

        restore(&projects, &agents, &ask("apps/arena.jsonl")).unwrap();
        assert_eq!(
            std::fs::read_to_string(tree.join("apps/arena.jsonl")).unwrap(),
            app("Arena", "")
        );
        assert_eq!(archived(&projects, &ask("")).unwrap(), json!([]));
        for refused in [
            archive(&projects, &agents, &ask("props.jsonl")),
            archive(&projects, &agents, &ask("../garden.jsonl")),
            restore(&projects, &agents, &ask("garden.jsonl")),
        ] {
            assert!(
                refused.unwrap_err().contains("no "),
                "only applications move"
            );
        }

        archive(&projects, &agents, &ask("garden.jsonl")).unwrap();
        let mut params = ask("garden.jsonl");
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
            tree.write("work/garden.jsonl", app("Garden", ""));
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
                archive(&projects, &agents, &ask("garden.jsonl")).is_err(),
                "{linked}"
            );
            assert!(tree.join("work/garden.jsonl").exists(), "{linked}");
            assert!(
                restore(&projects, &agents, &ask("arena.jsonl")).is_err(),
                "{linked}"
            );
            assert!(
                tree.join("outside/archive/arena.jsonl").exists(),
                "{linked}"
            );
            assert!(!tree.join("work/arena.jsonl").exists(), "{linked}");
            let mut trashed = ask("arena.jsonl");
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
        std::fs::create_dir_all(tree.join("work")).unwrap();
        symlink(
            tree.join("outside/arena.jsonl"),
            tree.join("work/arena.jsonl"),
        )
        .unwrap();
        let projects = Projects::new([tree.join("work")]);
        let agents = agents(&projects);
        let params =
            json!({ "folder": tree.join("work").to_string_lossy(), "file": "arena.jsonl" });
        let refused = delete(&projects, &agents, &params, |_| {
            panic!("nothing is discarded")
        });
        assert!(refused.unwrap_err().contains("is not deleted"));
        assert!(archive(&projects, &agents, &params).is_err());
        assert!(tree.join("outside/arena.jsonl").exists());
    }

    #[test]
    fn emptied_archive_folders_are_taken_away() {
        let tree = TempTree::new();
        tree.write("apps/deep/arena.jsonl", app("Arena", ""));
        tree.write("apps/deep/garden.jsonl", app("Garden", ""));
        let projects = Projects::new([tree.path().to_path_buf()]);
        let agents = agents(&projects);
        let ask = |file: &str| asked(&tree, file);
        archive(&projects, &agents, &ask("apps/deep/arena.jsonl")).unwrap();
        archive(&projects, &agents, &ask("apps/deep/garden.jsonl")).unwrap();
        restore(&projects, &agents, &ask("apps/deep/arena.jsonl")).unwrap();
        assert!(
            tree.join(".concinnity/archive/apps/deep").is_dir(),
            "one is still archived"
        );
        let mut params = ask("apps/deep/garden.jsonl");
        params["archived"] = json!(true);
        delete(&projects, &agents, &params, |path| {
            std::fs::remove_file(path).map_err(|e| e.to_string())
        })
        .unwrap();
        assert!(!tree.join(".concinnity/archive/apps").exists());
        assert!(
            tree.join(".concinnity/archive").is_dir(),
            "the archive stays"
        );
    }
}
