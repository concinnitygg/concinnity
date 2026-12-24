//! Files the page uploads into a project and adds to its application, as
//! `cn add FILE` run there would. One file per `POST /upload`: its body is the
//! file, streamed to disk under a size cap, and headers name the project, the
//! file and whether it may replace one of the same name. The page asks
//! `upload/clashes` first, so a refused name costs no upload.
//!
//! A file lands at the top of the project's assets folder under its own name, which must be a
//! plain one: no folder, no hidden or reserved name. It is written beside its
//! place first and moved there whole, and a file it replaces comes back when
//! the add fails.

use std::fs::{self, File};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};

use concinnity_host::store::atomic::create_afresh;
use concinnity_host::store::links::stay_in;
use serde::Deserialize;
use serde_json::{Value, json};

use super::agent::Generated;
use super::console::settings::LiveSettings;
use super::host::projects::Projects;
use crate::authoring::validate;
use crate::command::{add_to_project, app_file};
use crate::http::{Head, decode_field, write_head};
use crate::project::{assets_name, assets_of};

/// The path the page uploads a file at.
pub(in crate::api) const UPLOAD_PATH: &str = "/upload";

/// The header that names the project folder.
pub(in crate::api) const FOLDER_HEADER: &str = "concinnity-folder";

/// The header that names the file.
pub(in crate::api) const FILE_HEADER: &str = "concinnity-file";

/// The header that lets the file replace one of the same name.
pub(in crate::api) const REPLACE_HEADER: &str = "concinnity-replace";

/// The largest file taken.
pub(in crate::api) const MAX_FILE: u64 = 512 << 20;

// The ending of the copy a file is written to before it takes its place.
const PARTIAL: &str = "upload";

// The longest name taken, in bytes: a file system's 255 less what the copies
// it is written to and kept as, `.{name}.upload-kept`, add.
const MAX_NAME: usize = 240;

/// Why an upload was refused, with the status that says so.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::api) struct Refused {
    pub(in crate::api) status: u16,
    pub(in crate::api) why: String,
    /// Whether a file of that name is there, which a replace would overwrite.
    pub(in crate::api) clash: bool,
}

impl Refused {
    fn new(status: u16, why: impl Into<String>) -> Self {
        Self {
            status,
            why: why.into(),
            clash: false,
        }
    }
}

/// What one upload asks for.
pub(in crate::api) struct Upload {
    pub(in crate::api) folder: PathBuf,
    pub(in crate::api) name: String,
    pub(in crate::api) replace: bool,
    pub(in crate::api) length: u64,
}

impl Upload {
    /// The upload `head` asks for, checked against the folders in `projects`.
    ///
    /// # Errors
    ///
    /// When a header is missing or malformed, the folder is not a project
    /// the server knows, the name is not a plain file name, or the file is
    /// too large.
    pub(in crate::api) fn of(head: &Head, projects: &Projects) -> Result<Self, Refused> {
        let field = |name: &str| {
            head.header(name)
                .and_then(decode_field)
                .ok_or_else(|| Refused::new(400, format!("the {name} header is missing")))
        };
        let folder = PathBuf::from(field(FOLDER_HEADER)?);
        if !projects.admits(&folder) {
            return Err(Refused::new(
                403,
                "that folder is not a project the server knows",
            ));
        }
        let name = plain_name(&field(FILE_HEADER)?).map_err(|why| Refused::new(400, why))?;
        let length = match head.header("content-length").map(str::parse::<u64>) {
            Some(Ok(length)) => length,
            Some(Err(_)) => return Err(Refused::new(400, "the Content-Length is not a number")),
            None => return Err(Refused::new(411, "an upload needs a Content-Length")),
        };
        if length > MAX_FILE {
            return Err(Refused::new(
                413,
                format!("{name} is larger than {} MiB", MAX_FILE >> 20),
            ));
        }
        Ok(Self {
            folder,
            name,
            replace: head.header(REPLACE_HEADER) == Some("1"),
            length,
        })
    }

    /// Write the file the upload carries on `input` into its project's assets
    /// folder, made when it is not there, and add it to the application; one this starts gets a `.gitignore` with
    /// the folders in `ignore` too, or none without any.
    /// Returns what changed, a line each.
    ///
    /// # Errors
    ///
    /// When a file of its name is there and it may not replace it, the body is
    /// short, or the file cannot be written or added; the project is then left
    /// as it was.
    pub(in crate::api) fn receive<R: Read>(
        &self,
        input: &mut R,
        ignore: Option<&[String]>,
    ) -> Result<Vec<String>, Refused> {
        // Read once, so the folder checked is the folder written.
        let name = assets_name(&self.folder).map_err(|e| Refused::new(422, e.to_string()))?;
        let assets = self.folder.join(&name);
        let made = !assets.exists();
        let received = self.receive_into(&name, &assets, input, ignore);
        if made && received.is_err() {
            // Only an empty one goes, so nothing a person put there does.
            drop(fs::remove_dir(&assets));
        }
        received
    }

    // [`receive`](Self::receive) into the project's assets folder `assets`,
    // which it makes when it is not there.
    fn receive_into<R: Read>(
        &self,
        name: &str,
        assets: &Path,
        input: &mut R,
        ignore: Option<&[String]>,
    ) -> Result<Vec<String>, Refused> {
        let target = assets.join(&self.name);
        if is_app_file(&self.folder, &target) {
            return Err(Refused::new(422, own_file(&self.name)));
        }
        // Moved aside, a folder would take what is in it out of the project.
        if target.is_dir() {
            return Err(Refused::new(422, folder_there(&self.name)));
        }
        let existed = is_taken(&target);
        if existed && !self.replace {
            return Err(Refused {
                clash: true,
                ..Refused::new(409, format!("{} is already in the project", self.name))
            });
        }
        let staged = assets.join(format!(".{}.{PARTIAL}", self.name));
        let kept = assets.join(format!(".{}.{PARTIAL}-kept", self.name));
        let failed = |status: u16, why: String| {
            drop(fs::remove_file(&staged));
            Refused::new(status, why)
        };
        // A new project is given the folder with its first file.
        stay_in(&self.folder, Path::new(name))
            .and_then(|()| fs::create_dir_all(assets))
            .map_err(|e| Refused::new(500, format!("the {name} folder: {e}")))?;
        let written = write_body(input, self.length, &staged)
            .map_err(|e| failed(400, format!("{} did not arrive whole: {e}", self.name)))?;
        if written != self.length {
            return Err(failed(400, format!("{} did not arrive whole", self.name)));
        }
        // A replaced file the application already uses must leave it as clean
        // as it was, so the application is kept to put back.
        let before = if existed {
            Checked::of(&self.folder)
        } else {
            None
        };
        if existed {
            fs::rename(&target, &kept)
                .map_err(|e| failed(500, format!("{} could not be replaced: {e}", self.name)))?;
        }
        if let Err(e) = fs::rename(&staged, &target) {
            if existed {
                drop(fs::rename(&kept, &target));
            }
            return Err(failed(
                500,
                format!("{} could not be written: {e}", self.name),
            ));
        }
        let added = match add_to_project(&self.folder, std::slice::from_ref(&self.name), ignore) {
            // The application already names a replaced file, which is what
            // the user meant.
            Err(e) if existed && e.kind() == io::ErrorKind::AlreadyExists => {
                Ok(vec![format!("Replaced {}", self.name)])
            }
            added => added,
        };
        let broke = match (&added, &before) {
            (Ok(_), Some(before)) => before.broken_by(&self.folder),
            _ => None,
        };
        if let (Some(why), Some(before)) = (broke, &before) {
            before.restore();
            drop(fs::rename(&kept, &target));
            return Err(Refused::new(
                422,
                format!(
                    "{} did not replace the file there: the app would fail check:\n{why}",
                    self.name
                ),
            ));
        }
        match added {
            Ok(report) => {
                drop(fs::remove_file(&kept));
                Ok(report)
            }
            Err(e) => {
                if existed {
                    drop(fs::rename(&kept, &target));
                } else {
                    drop(fs::remove_file(&target));
                }
                Err(Refused::new(
                    422,
                    format!("{} was not added: {e}", self.name),
                ))
            }
        }
    }
}

// An application that checked clean, and its file's text, to put back should
// a replaced file break it.
struct Checked {
    path: PathBuf,
    text: String,
}

impl Checked {
    // The application of the project at `root`, if it has one that checks
    // clean.
    fn of(root: &Path) -> Option<Self> {
        let path = app_file(root).ok()?;
        let text = fs::read_to_string(&path).ok()?;
        validate(&path, Some(&assets_of(root).ok()?)).ok()?.ok()?;
        Some(Self { path, text })
    }

    // What fails check in the application now, if anything does.
    fn broken_by(&self, root: &Path) -> Option<String> {
        let assets = match assets_of(root) {
            Ok(assets) => assets,
            Err(e) => return Some(e.to_string()),
        };
        match validate(&self.path, Some(&assets)) {
            Ok(Ok(_)) => None,
            Ok(Err(errors)) => Some(
                errors
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
            Err(e) => Some(e.to_string()),
        }
    }

    // Put the application's file back as it was.
    fn restore(&self) {
        drop(fs::write(&self.path, &self.text));
    }
}

// Why an upload does not take the place of the folder `name`, or of a link to
// one.
fn folder_there(name: &str) -> String {
    format!("{name} is a folder in the project")
}

// Whether an upload to `target` takes the place of something there, a link to
// nothing included.
fn is_taken(target: &Path) -> bool {
    target.symlink_metadata().is_ok()
}

// Why the file `name`, the application's own, is not uploaded.
fn own_file(name: &str) -> String {
    format!("Skipped {name}, your app's own file")
}

// Whether `target` is the file of the application in the project at `root`.
fn is_app_file(root: &Path, target: &Path) -> bool {
    match (
        app_file(root).and_then(|app| app.canonicalize()),
        target.canonicalize(),
    ) {
        (Ok(app), Ok(target)) => app == target,
        _ => false,
    }
}

/// Answer the upload `head` opened, whose body is still on `input`. `busy`
/// says why no upload may land now, such as a prompt's run. `settings` say
/// whether an application it starts is given a `.gitignore`.
pub(in crate::api) fn serve<R: BufRead, W: Write>(
    head: &Head,
    projects: &Projects,
    busy: Option<&str>,
    settings: &LiveSettings,
    input: &mut R,
    output: &mut W,
) -> io::Result<()> {
    if head.method != "POST" {
        return write_json(output, 405, &json!({ "error": "an upload takes a POST" }));
    }
    let received = match busy {
        Some(why) => Err(Refused::new(409, why)),
        None => Upload::of(head, projects).and_then(|upload| {
            // Only an application this starts is given a `.gitignore`.
            let starts = app_file(&upload.folder).is_ok_and(|app| !app.exists());
            let ignore = if starts {
                settings
                    .in_project(&upload.folder)
                    .map_err(|why| Refused::new(422, why))?
                    .ignored_folders()
            } else {
                None
            };
            let report = upload.receive(input, ignore.as_deref())?;
            // What an agent made there is the person's file now.
            Generated::of(&upload.folder).change(|files| {
                files.remove(&upload.name);
            });
            Ok(report)
        }),
    };
    match received {
        Ok(report) => write_json(output, 200, &json!({ "report": report })),
        Err(refused) => write_json(
            output,
            refused.status,
            &json!({ "error": refused.why, "clash": refused.clash }),
        ),
    }
}

/// The page's `upload/clashes` method: which of `names` are already in the
/// assets folder of the project `folder`, and why any of them cannot be
/// uploaded at all.
pub(in crate::api) fn clashes(projects: &Projects, params: &Value) -> Result<Value, String> {
    #[derive(Deserialize)]
    struct Asked {
        folder: String,
        names: Vec<String>,
    }
    let asked: Asked = serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
    let folder = Path::new(&asked.folder);
    if !projects.admits(folder) {
        return Err("that folder is not a project the server knows".to_string());
    }
    let assets = assets_of(folder).map_err(|e| e.to_string())?;
    let mut clashes = Vec::new();
    let mut refused = serde_json::Map::new();
    let mut skipped = serde_json::Map::new();
    for name in asked.names {
        match plain_name(&name) {
            Ok(name) if is_app_file(folder, &assets.join(&name)) => {
                skipped.insert(name.clone(), own_file(&name).into());
            }
            Ok(name) if assets.join(&name).is_dir() => {
                let why = folder_there(&name);
                refused.insert(name, why.into());
            }
            Ok(name) if is_taken(&assets.join(&name)) => clashes.push(name),
            Ok(_) => {}
            Err(why) => {
                refused.insert(name, why.into());
            }
        }
    }
    Ok(json!({ "clashes": clashes, "refused": refused, "skipped": skipped }))
}

// `name` when it names a file at the top of an assets folder: one plain part, not hidden,
// and nothing a file system reads as more than a name.
fn plain_name(name: &str) -> Result<String, String> {
    let refuse = |why: &str| Err(format!("{name}: {why}"));
    if name.is_empty() || name.len() > MAX_NAME {
        return refuse("not a file name");
    }
    if name.contains(['/', '\\', ':']) || name.chars().any(char::is_control) {
        return refuse("a file name cannot name a folder");
    }
    if name.starts_with('.') {
        return refuse("hidden files are not uploaded");
    }
    if name.ends_with([' ', '.']) || crate::settings::reserved(name) {
        return refuse("not a name every system takes");
    }
    Ok(name.to_string())
}

// Copy `length` bytes of `input` to a new file at `path`, returning how many
// came. The copy goes through a fixed buffer, whatever the length.
fn write_body<R: Read>(input: &mut R, length: u64, path: &Path) -> io::Result<u64> {
    let mut file = create_afresh(path, File::options().write(true))?;
    let written = io::copy(&mut input.take(length), &mut file)?;
    file.sync_all()?;
    Ok(written)
}

fn write_json<W: Write>(output: &mut W, status: u16, body: &Value) -> io::Result<()> {
    let text = body.to_string();
    write_head(
        output,
        status,
        "Content-Type: application/json\r\n",
        text.len(),
    )?;
    output.write_all(text.as_bytes())?;
    output.flush()
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::host::projects::Grant;
    use crate::http::{encode_field, read_head};
    use crate::settings::ToolSettings;

    struct Fixture {
        tree: TempTree,
        projects: Projects,
        settings: LiveSettings,
    }

    impl Fixture {
        fn new() -> Self {
            let tree = TempTree::new();
            tree.write(
                "lamp/assets/app.jsonl",
                "[\"AppConfig\",{\"name\":\"lamp\"}]\n",
            );
            let projects = Projects::default();
            projects.add(&tree.join("lamp"), Grant::Client).unwrap();
            Self {
                tree,
                projects,
                settings: LiveSettings::new(ToolSettings::default(), None),
            }
        }

        fn folder(&self) -> PathBuf {
            self.tree.join("lamp")
        }

        // Where the project's files, an upload among them, are.
        fn assets(&self) -> PathBuf {
            assets_of(&self.folder()).unwrap()
        }

        // Upload `body` as `name`, returning the status and the answer.
        fn upload(&self, name: &str, body: &str, replace: bool) -> (u16, Value) {
            let folder = encode_field(&self.folder().to_string_lossy());
            let request = format!(
                "POST {UPLOAD_PATH} HTTP/1.1\r\nHost: x\r\n{FOLDER_HEADER}: {folder}\r\n\
                 {FILE_HEADER}: {}\r\n{}Content-Length: {}\r\n\r\n{body}",
                encode_field(name),
                if replace {
                    "Concinnity-Replace: 1\r\n"
                } else {
                    ""
                },
                body.len(),
            );
            let mut input = Cursor::new(request.into_bytes());
            let head = read_head(&mut input).unwrap().unwrap();
            let mut output = Vec::new();
            serve(
                &head,
                &self.projects,
                None,
                &self.settings,
                &mut input,
                &mut output,
            )
            .unwrap();
            let text = String::from_utf8(output).unwrap();
            let status = text[9..12].parse().unwrap();
            let body = text.split_once("\r\n\r\n").unwrap().1;
            (status, serde_json::from_str(body).unwrap())
        }

        fn app(&self) -> String {
            fs::read_to_string(self.assets().join("app.jsonl")).unwrap()
        }

        fn left(&self) -> Vec<String> {
            let mut names: Vec<String> = fs::read_dir(self.assets())
                .unwrap()
                .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        }
    }

    #[test]
    fn an_uploaded_file_lands_in_the_assets_folder_and_is_added() {
        let fixture = Fixture::new();
        let (status, answer) = fixture.upload("intro note.txt", "Hello\n", false);
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["report"][0], "Added TextLabel 'intro note'");
        assert_eq!(
            fs::read_to_string(fixture.assets().join("intro note.txt")).unwrap(),
            "Hello\n"
        );
        assert!(fixture.app().contains("Hello"), "{}", fixture.app());
        assert_eq!(fixture.left(), ["app.jsonl", "intro note.txt"]);
    }

    #[test]
    fn an_upload_that_starts_an_application_gives_it_a_gitignore_when_told_to() {
        for ignore in [true, false] {
            let fixture = Fixture {
                settings: LiveSettings::new(
                    ToolSettings {
                        write_gitignore: ignore,
                        ..ToolSettings::default()
                    },
                    None,
                ),
                ..Fixture::new()
            };
            fs::remove_file(fixture.assets().join("app.jsonl")).unwrap();
            fixture.tree.write(
                "lamp/.concinnity/settings.json",
                r#"{"export_dir":"packed"}"#,
            );
            let (status, body) = fixture.upload("intro.txt", "Hello", false);
            assert_eq!(status, 200, "{body}");
            let written = fs::read_to_string(fixture.folder().join(".gitignore")).ok();
            assert_eq!(written.is_some(), ignore);
            // The folder the project's own settings name.
            assert!(written.is_none_or(|text| text.contains("/packed\n")));
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_at_the_staged_copy_is_never_written_through() {
        let fixture = Fixture::new();
        let kept = fixture.tree.write("kept", "mine");
        let staged = fixture.assets().join(format!(".intro.txt.{PARTIAL}"));
        std::os::unix::fs::symlink(&kept, staged).unwrap();
        assert_eq!(fixture.upload("intro.txt", "Hello", false).0, 200);
        assert_eq!(fs::read(&kept).unwrap(), b"mine");
        assert_eq!(
            fs::read(fixture.assets().join("intro.txt")).unwrap(),
            b"Hello"
        );
    }

    // The settings name the folder an upload lands in, so one that cannot be
    // read lands nowhere.
    #[test]
    fn settings_that_do_not_read_stop_an_upload() {
        let fixture = Fixture::new();
        fixture.tree.write("lamp/.concinnity/settings.json", "{");
        let (status, answer) = fixture.upload("intro.txt", "Hello", false);
        assert_eq!(status, 422, "{answer}");
        assert!(!fixture.folder().join("assets/intro.txt").exists());
    }

    #[test]
    fn a_clash_is_refused_unless_replacing_and_a_replaced_file_is_kept_in_use() {
        let fixture = Fixture::new();
        fixture.tree.write("lamp/assets/sky.hdr", "old");
        let (status, answer) = fixture.upload("sky.hdr", "new", false);
        assert_eq!((status, &answer["clash"]), (409, &json!(true)));
        assert_eq!(
            fs::read_to_string(fixture.assets().join("sky.hdr")).unwrap(),
            "old"
        );
        let clashes = clashes(
            &fixture.projects,
            &json!({ "folder": fixture.folder(), "names": ["sky.hdr", "new.txt", "../up.txt"] }),
        )
        .unwrap();
        assert_eq!(clashes["clashes"], json!(["sky.hdr"]));
        assert!(clashes["refused"]["../up.txt"].is_string());
        fixture.tree.write("lamp/assets/intro.txt", "Hi\n");
        assert_eq!(fixture.upload("intro.txt", "Hi\n", false).0, 409);
        let (status, answer) = fixture.upload("intro.txt", "Hello again\n", true);
        assert_eq!(status, 200, "{answer}");
        assert_eq!(fixture.left(), ["app.jsonl", "intro.txt", "sky.hdr"]);
    }

    #[cfg(unix)]
    #[test]
    fn an_application_a_link_leads_out_takes_no_upload() {
        let fixture = Fixture::new();
        let app = "[\"AppConfig\",{\"name\":\"Arena\"}]\n";
        fixture.tree.write("outside/arena.jsonl", app);
        fixture.tree.write("lamp/assets/old.txt", "old");
        fs::remove_file(fixture.assets().join("app.jsonl")).unwrap();
        let link = fixture.assets().join("arena.jsonl");
        std::os::unix::fs::symlink("../../outside/arena.jsonl", link).unwrap();
        for (name, replace) in [("new.txt", false), ("old.txt", true)] {
            let (status, answer) = fixture.upload(name, "Hello\n", replace);
            assert_eq!(status, 422, "{name}: {answer}");
            let why = answer["error"].as_str().unwrap();
            assert!(why.contains("leads out of"), "{name}: {why}");
        }
        let lamp = fixture.assets();
        assert!(!lamp.join("new.txt").exists());
        assert_eq!(fs::read_to_string(lamp.join("old.txt")).unwrap(), "old");
        let outside = fixture.tree.join("outside");
        assert_eq!(
            fs::read_to_string(outside.join("arena.jsonl")).unwrap(),
            app
        );
        assert_eq!(fs::read_dir(outside).unwrap().count(), 1);
    }

    // Uploads over `name` in `fixture`'s project, where it is a folder, change
    // nothing, and the page never offers to replace it.
    fn assert_folder_kept(fixture: &Fixture, name: &str) {
        let before = fixture.left();
        for replace in [false, true] {
            let (status, answer) = fixture.upload(name, "Hello\n", replace);
            assert_eq!(status, 422, "{answer}");
            let why = answer["error"].as_str().unwrap();
            assert!(why.contains("is a folder in the project"), "{why}");
            assert_eq!(fixture.left(), before);
        }
        let asked = json!({ "folder": fixture.folder(), "names": [name] });
        let clashes = clashes(&fixture.projects, &asked).unwrap();
        assert_eq!(clashes["clashes"], json!([]));
        assert!(clashes["refused"][name].is_string(), "{clashes}");
    }

    #[test]
    fn a_folder_is_never_replaced() {
        let fixture = Fixture::new();
        fixture.tree.write("lamp/assets/old.txt/note.txt", "mine");
        assert_folder_kept(&fixture, "old.txt");
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_a_folder_is_never_replaced() {
        use std::os::unix::fs::symlink;

        for (at, to) in [
            ("outside", "../../outside"),
            ("lamp/assets/shared", "shared"),
        ] {
            let fixture = Fixture::new();
            let lamp = fixture.assets();
            fixture.tree.write(&format!("{at}/note.txt"), "mine");
            symlink(to, lamp.join("apps.txt")).unwrap();
            symlink("apps.txt", lamp.join("chain.txt")).unwrap();
            for name in ["apps.txt", "chain.txt"] {
                assert_folder_kept(&fixture, name);
            }
            assert_eq!(fs::read_link(lamp.join("apps.txt")).unwrap(), Path::new(to));
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_nothing_is_a_clash_and_a_refused_upload_keeps_it() {
        for (name, body, linked_out) in [
            ("new.txt", "Hello\n", true),
            ("new.xyz", "Hello\n", false),
            ("app.jsonl", "[\"Window\",{}]\n", false),
        ] {
            let fixture = Fixture::new();
            let lamp = fixture.assets();
            fs::remove_file(lamp.join("app.jsonl")).unwrap();
            if linked_out {
                let app = "[\"AppConfig\",{\"name\":\"Arena\"}]\n";
                fixture.tree.write("outside/arena.jsonl", app);
                let link = lamp.join("arena.jsonl");
                std::os::unix::fs::symlink("../../outside/arena.jsonl", link).unwrap();
            }
            std::os::unix::fs::symlink("../../none", lamp.join(name)).unwrap();
            for (replace, refused) in [(false, 409), (true, 422)] {
                let (status, answer) = fixture.upload(name, body, replace);
                assert_eq!(status, refused, "{name}: {answer}");
                let to = fs::read_link(lamp.join(name)).unwrap();
                assert_eq!(to, Path::new("../../none"), "{name}");
            }
            assert!(!fixture.tree.join("none").exists(), "{name}");
            let kept = format!(".{name}.{PARTIAL}-kept");
            assert!(lamp.join(kept).symlink_metadata().is_err(), "{name}");
        }
    }

    #[test]
    fn a_file_that_cannot_be_added_leaves_the_project_as_it_was() {
        let fixture = Fixture::new();
        let app = fixture.app();
        let (status, answer) = fixture.upload("notes.xyz", "?", false);
        assert_eq!(status, 422, "{answer}");
        assert_eq!(fixture.left(), ["app.jsonl"]);
        fixture.tree.write("lamp/assets/old.xyz", "kept");
        assert_eq!(fixture.upload("old.xyz", "new", true).0, 422);
        assert_eq!(
            fs::read_to_string(fixture.assets().join("old.xyz")).unwrap(),
            "kept"
        );
        assert_eq!(fixture.left(), ["app.jsonl", "old.xyz"]);
        assert_eq!(fixture.app(), app);
    }

    #[test]
    fn an_asset_file_is_included_and_the_applications_own_file_skipped() {
        let fixture = Fixture::new();
        let (status, answer) = fixture.upload(
            "props.jsonl",
            "[\"TextLabel\",{\"content\":\"Hi\"}]\n",
            false,
        );
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["report"][0], "Added Include");
        assert!(fixture.app().contains("props.jsonl"));
        let asked = clashes(
            &fixture.projects,
            &json!({ "folder": fixture.folder(), "names": ["app.jsonl", "props.jsonl"] }),
        )
        .unwrap();
        assert_eq!(
            asked["skipped"]["app.jsonl"],
            "Skipped app.jsonl, your app's own file"
        );
        assert_eq!(asked["clashes"], json!(["props.jsonl"]));
        let app = fixture.app();
        let (status, answer) = fixture.upload("app.jsonl", "[\"AppConfig\",{}]\n", true);
        assert_eq!(status, 422, "{answer}");
        assert_eq!(answer["error"], "Skipped app.jsonl, your app's own file");
        assert_eq!(fixture.app(), app);
        assert_eq!(fixture.left(), ["app.jsonl", "props.jsonl"]);
    }

    #[test]
    fn a_replacement_that_breaks_a_clean_app_is_refused_and_the_old_file_kept() {
        let fixture = Fixture::new();
        let old = "[\"TextLabel\",{\"content\":\"Hi\"}]\n";
        assert_eq!(fixture.upload("props.jsonl", old, false).0, 200);
        let app = fixture.app();
        let (status, answer) = fixture.upload("props.jsonl", "[\"NoSuchType\",{}]\n", true);
        assert_eq!(status, 422, "{answer}");
        assert!(
            answer["error"].as_str().unwrap().contains("NoSuchType"),
            "{answer}"
        );
        assert_eq!(
            fs::read_to_string(fixture.assets().join("props.jsonl")).unwrap(),
            old
        );
        assert_eq!(fixture.app(), app);
        assert_eq!(fixture.left(), ["app.jsonl", "props.jsonl"]);
        let new = "[\"TextLabel\",{\"content\":\"Hello\"}]\n";
        assert_eq!(fixture.upload("props.jsonl", new, true).0, 200);
        assert_eq!(
            fs::read_to_string(fixture.assets().join("props.jsonl")).unwrap(),
            new
        );
    }

    #[test]
    fn a_name_leaves_room_for_the_copies_it_is_written_to() {
        let longest = format!("{}.txt", "a".repeat(MAX_NAME - 4));
        assert_eq!(plain_name(&longest), Ok(longest.clone()));
        assert!(format!(".{longest}.{PARTIAL}-kept").len() <= 255);
        assert!(plain_name(&format!("a{longest}")).is_err());
    }

    #[test]
    fn only_a_plain_name_at_the_projects_top_is_taken() {
        for name in [
            "",
            "../up.txt",
            "a/b.txt",
            "a\\b.txt",
            "c:x.txt",
            ".env",
            "x.txt.",
            "CON.txt",
            "com1",
            "lpt9.glb",
        ] {
            assert!(plain_name(name).is_err(), "{name}");
        }
        for name in ["crate.glb", "intro note.md", "console.txt", "com10.txt"] {
            assert_eq!(plain_name(name).as_deref(), Ok(name));
        }
        let fixture = Fixture::new();
        assert_eq!(fixture.upload("../escape.txt", "x", false).0, 400);
        assert!(!fixture.tree.join("escape.txt").exists());
    }

    #[test]
    fn a_short_body_leaves_nothing_behind() {
        let fixture = Fixture::new();
        let upload = Upload {
            folder: fixture.folder(),
            name: "intro.txt".into(),
            replace: false,
            length: 100,
        };
        let refused = upload.receive(&mut Cursor::new(b"only ten b".to_vec()), None);
        assert_eq!(refused.unwrap_err().status, 400);
        assert_eq!(fixture.left(), ["app.jsonl"]);
        // Nor the assets folder it made for a project with none.
        fs::remove_dir_all(fixture.assets()).unwrap();
        let refused = upload.receive(&mut Cursor::new(b"only ten b".to_vec()), None);
        assert_eq!(refused.unwrap_err().status, 400);
        assert!(!fixture.assets().exists());
    }

    #[test]
    fn a_busy_server_and_an_unknown_folder_take_nothing() {
        let fixture = Fixture::new();
        let request = "POST /upload HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\n\r\nx";
        let mut input = Cursor::new(request.as_bytes().to_vec());
        let head = read_head(&mut input).unwrap().unwrap();
        let mut output = Vec::new();
        serve(
            &head,
            &fixture.projects,
            Some("a prompt is running"),
            &fixture.settings,
            &mut input,
            &mut output,
        )
        .unwrap();
        assert!(String::from_utf8_lossy(&output).starts_with("HTTP/1.1 409"));
        let unknown = clashes(
            &fixture.projects,
            &json!({ "folder": "/nowhere", "names": [] }),
        );
        assert!(unknown.is_err());
    }
}
