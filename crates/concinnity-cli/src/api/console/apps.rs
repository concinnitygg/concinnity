//! The applications in a project folder, which the page shows a card for each,
//! and the pictures on those cards: the preview an application names, else
//! one the page took while the application played.

use std::fs::File;
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use concinnity_cook::build_only::include::file_root;
use concinnity_host::scratch::Scratch;
use concinnity_host::store::atomic;
use concinnity_host::store::source::{LIBRARY_MARKER, TOOL_THUMBNAILS_DIR};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::api::agent::hex;
use crate::api::agent::sessions::Sessions;
use crate::api::host::projects::Projects;
use crate::api::picture;
use crate::authoring::named;
use crate::command::{app_at, apps_under};

// The bytes every PNG starts with.
const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

// The largest preview image sent, in bytes.
const PREVIEW_BYTES: u64 = 16 * 1024 * 1024;

// How many bytes of a file's hash name its picture.
const DIGEST_BYTES: usize = 8;

// The longest edge of a picture taken for a card: twice the card's width, for
// a dense display.
const CAPTURED_EDGE: u32 = 640;

/// Every application in the folder `params` names, in path order: its name,
/// its file as the project names it, and where its card's picture comes from:
/// `"named"` for the preview it names, `"captured"` for one taken while it
/// played, or null for none. A new project has none.
///
/// # Errors
///
/// When the folder is not a project in `projects`.
pub(super) fn list(projects: &Projects, params: &Value) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    Ok(apps_under(&root)
        .iter()
        .map(|app| {
            let file = named(&root, &app.path);
            let preview = if app.preview.is_some() {
                json!("named")
            } else if kept(&root, &file).is_some() {
                json!("captured")
            } else {
                Value::Null
            };
            json!({ "name": app.name, "file": file, "preview": preview })
        })
        .collect())
}

/// The picture on the card of the application in the `file` `params` names, a
/// PNG in base64: the preview it names, else the one taken while it played, or
/// null when there is neither.
///
/// # Errors
///
/// When no application in the folder is in that file, or its picture is not a
/// PNG in the project.
pub(super) fn preview(projects: &Projects, params: &Value) -> Result<Value, String> {
    let root = projects.admitted(folder(params)?)?;
    let file = params["file"].as_str().ok_or("apps/preview needs a file")?;
    let app = app_at(&root, file).ok_or_else(|| format!("no application is in {file}"))?;
    let png = if let Some(preview) = &app.preview {
        let from =
            file_root(Some(&app.path), Some(&root), Some(&root)).unwrap_or_else(|| root.clone());
        let failed = |why: &str| format!("the preview {preview} of {} {why}", app.name);
        Some(read_png(&root, &from.join(preview), failed)?)
    } else {
        let failed = |why: &str| format!("the picture taken of {} {why}", app.name);
        kept(&root, &named(&root, &app.path))
            .map(|shot| read_png(&root, &shot, failed))
            .transpose()?
    };
    Ok(json!({ "png": png.map(|png| BASE64.encode(png)) }))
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
    let file = params["file"].as_str().ok_or("apps/capture needs a file")?;
    let app = app_at(&root, file).ok_or_else(|| format!("no application is in {file}"))?;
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
    keep(&root, &named(&root, &app.path), &png)
        .map_err(|e| format!("the picture of {} could not be kept: {e}", app.name))?;
    prune(&root);
    Ok(json!({ "png": BASE64.encode(png) }))
}

fn folder(params: &Value) -> Result<&str, &'static str> {
    params["folder"].as_str().ok_or("a folder is needed")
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

// The name of the picture taken of the application in `file`: a hash of the
// file's name, so any name the project gives one makes a name a folder takes.
fn picture_name(file: &str) -> String {
    format!("{}.png", hex(&Sha256::digest(file)[..DIGEST_BYTES]))
}

// Whether `name` is one `picture_name` gives, which only a picture of the
// tools' own has.
fn is_picture_name(name: &str) -> bool {
    name.strip_suffix(".png").is_some_and(|digest| {
        digest.len() == DIGEST_BYTES * 2
            && digest
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

// The folder of the project at `root` the pictures are kept in, made when
// `make` and not there. Never one a link stands for, which could lead a write
// or a removal anywhere in the project or out of it.
fn pictures(root: &Path, make: bool) -> io::Result<PathBuf> {
    let marker = root.join(LIBRARY_MARKER);
    let marker_made = there(&marker, make)?;
    let folder = marker.join(TOOL_THUMBNAILS_DIR);
    if let Err(e) = there(&folder, make) {
        // A marker made here and left empty would mark the project as a root.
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

// The picture kept of the application in `file` in the project at `root`, when
// there is one: a file of its own in the pictures' folder.
fn kept(root: &Path, file: &str) -> Option<PathBuf> {
    let shot = pictures(root, false).ok()?.join(picture_name(file));
    std::fs::symlink_metadata(&shot)
        .is_ok_and(|meta| meta.is_file())
        .then_some(shot)
}

// Keep `png` as the picture of the application in `file` in the project at
// `root`, in a folder the project's history leaves out. A link where either
// file goes is replaced, not written through.
fn keep(root: &Path, file: &str, png: &[u8]) -> io::Result<()> {
    let folder = pictures(root, true)?;
    let ignore = folder.join(".gitignore");
    if !std::fs::symlink_metadata(&ignore).is_ok_and(|meta| meta.is_file()) {
        atomic::replace(&ignore, |out| out.write_all(b"*\n"))?;
    }
    atomic::replace(&folder.join(picture_name(file)), |out| out.write_all(png))
}

// Remove the pictures kept for applications the project at `root` no longer
// has, as one renamed or deleted leaves behind. Only the tools' own pictures
// are removed: files of their own with the names they give.
fn prune(root: &Path) {
    let Ok(folder) = pictures(root, false) else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(&folder) else {
        return;
    };
    let current: Vec<String> = apps_under(root)
        .iter()
        .map(|app| picture_name(&named(root, &app.path)))
        .collect();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let picture = entry.file_type().is_ok_and(|kind| kind.is_file())
            && is_picture_name(&name)
            && !current.iter().any(|kept| *kept == name);
        if picture && let Err(e) = std::fs::remove_file(entry.path()) {
            tracing::debug!("{} was not removed: {e}", entry.path().display());
        }
    }
}

// The PNG at `path`, which neither the path nor a link on it takes out of the
// project at `root`. `failed` says why it cannot be read.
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

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use concinnity_testing::{TempTree, fixtures};
    use serde_json::Map;

    use super::*;
    use crate::api::transport::server::{Executor, Reply};
    use crate::api::transport::tools::call_result;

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
                { "name": "Garden", "file": "apps/garden.jsonl", "preview": null },
                { "name": "Arena", "file": "arena.jsonl", "preview": "named" },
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

    // Where the picture taken of the application in `file` is kept, from the
    // project's root.
    fn captured(file: &str) -> PathBuf {
        Path::new(LIBRARY_MARKER)
            .join(TOOL_THUMBNAILS_DIR)
            .join(picture_name(file))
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
        tree.write("arena.jsonl", app("Arena", ""));
        tree.write("apps/garden.jsonl", app("Garden", ""));
        tree.write("art/named.png", PNG);
        tree.write("named.jsonl", app("Named", "art/named.png"));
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
        let stale = tree.path().join(captured("gone.jsonl"));
        tree.write(&named(tree.path(), &stale), PNG);
        host.set(playing("arena.jsonl", json!({})));
        let taken = capture("arena.jsonl").unwrap();
        assert!(!stale.exists(), "a capture clears what is left of others");
        let png = BASE64.decode(taken["png"].as_str().unwrap()).unwrap();
        let info = png::Decoder::new(io::Cursor::new(&png))
            .read_info()
            .unwrap()
            .info()
            .clone();
        assert_eq!((info.width, info.height), (640, 360), "shrunk to a card's");
        assert_eq!(
            preview(&projects, &asked(&tree, "arena.jsonl")).unwrap(),
            taken,
            "kept for the next visit"
        );
        assert_eq!(
            list(&projects, &asked(&tree, "")).unwrap(),
            json!([
                { "name": "Garden", "file": "apps/garden.jsonl", "preview": null },
                { "name": "Arena", "file": "arena.jsonl", "preview": "captured" },
                { "name": "Named", "file": "named.jsonl", "preview": "named" },
            ])
        );
        let kept = tree.path().join(captured("arena.jsonl"));
        assert_eq!(
            std::fs::read_to_string(kept.with_file_name(".gitignore")).unwrap(),
            "*\n",
            "left out of the project's history"
        );

        for (file, status, why) in [
            (
                "named.jsonl",
                playing("named.jsonl", json!({})),
                "names its own preview",
            ),
            (
                "apps/garden.jsonl",
                playing("arena.jsonl", json!({})),
                "is not playing",
            ),
            (
                "arena.jsonl",
                playing("arena.jsonl", json!({ "play": false })),
                "is not playing",
            ),
            (
                "arena.jsonl",
                playing("arena.jsonl", json!({ "look": true })),
                "is not playing",
            ),
            (
                "arena.jsonl",
                playing("arena.jsonl", json!({ "bench": true })),
                "is not playing",
            ),
            (
                "arena.jsonl",
                playing("arena.jsonl", json!({ "open": false })),
                "is not playing",
            ),
            (
                "props.jsonl",
                playing("arena.jsonl", json!({})),
                "no application is in",
            ),
        ] {
            host.set(status);
            let refused = capture(file).unwrap_err();
            assert!(refused.contains(why), "{file}: {refused}");
        }
        assert!(!tree.path().join(captured("apps/garden.jsonl")).exists());

        assert!(is_picture_name(&picture_name("arena.jsonl")));
        for name in [
            "notes.png",
            "0123456789ABCDEF.png",
            "0123456789abcdef.jpg",
            ".gitignore",
        ] {
            assert!(!is_picture_name(name), "{name}");
        }

        // A session that moved on while the picture was taken may have drawn
        // another application.
        host.set(playing("apps/garden.jsonl", json!({})));
        *host.next.lock().unwrap() = Some(playing("arena.jsonl", json!({})));
        let refused = capture("apps/garden.jsonl").unwrap_err();
        assert!(refused.contains("is not playing"), "{refused}");
        assert!(!tree.path().join(captured("apps/garden.jsonl")).exists());
    }

    // A pictures' folder that is a link may lead anywhere, the project's own
    // art among it: nothing is written or removed through it.
    #[cfg(unix)]
    #[test]
    fn no_picture_is_kept_or_pruned_through_a_link() {
        let tree = TempTree::new();
        tree.write("arena.jsonl", app("Arena", ""));
        tree.write("art/notes.png", PNG);
        // Named as a picture of an application the project does not have.
        let art = tree.path().join("art").join(picture_name("gone.jsonl"));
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
            "world": tree.join("arena.jsonl"),
        }));
        let sessions = Sessions::new(host.clone(), host);
        let refused = capture(&projects, &sessions, &asked(&tree, "arena.jsonl")).unwrap_err();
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
}
