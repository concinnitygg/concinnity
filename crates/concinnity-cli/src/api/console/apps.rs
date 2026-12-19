//! The applications in a project folder, which the page shows a card for each.

use std::fs::File;
use std::io::Read as _;
use std::path::Path;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use concinnity_cook::build_only::include::file_root;
use serde_json::{Value, json};

use crate::api::host::projects::Projects;
use crate::authoring::named;
use crate::command::{App, app_at, apps_under};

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
    let file = params["file"].as_str().ok_or("apps/preview needs a file")?;
    let app = app_at(&root, file).ok_or_else(|| format!("no application is in {file}"))?;
    let png = match &app.preview {
        Some(preview) => Some(read_png(&root, &app, preview)?),
        None => None,
    };
    Ok(json!({ "png": png.map(|png| BASE64.encode(png)) }))
}

fn folder(params: &Value) -> Result<&str, &'static str> {
    params["folder"].as_str().ok_or("a folder is needed")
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
    use concinnity_testing::TempTree;

    use super::*;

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
}
