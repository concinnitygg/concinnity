use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::Arc;

use concinnity_testing::TempTree;

use super::super::delete;
use super::*;
use crate::api::agent::sessions::Sessions;
use crate::api::agent::{Made, hash_file};
use crate::api::console::settings::LiveSettings;
use crate::api::feed::Feed;
use crate::settings::ToolSettings;

const ARENA: &str = "arena.jsonl";

fn app(name: &str, includes: &[&str]) -> String {
    let mut text = format!("[\"AppConfig\",{{\"name\":\"{name}\"}}]\n");
    for path in includes {
        text.push_str(&include(path));
    }
    text
}

fn include(path: &str) -> String {
    format!("[\"Include\",{{\"path\":\"{path}\"}}]\n")
}

// A project with an app, the files agents made for it and one a person added.
struct Fixture {
    tree: TempTree,
    root: PathBuf,
    projects: Projects,
    agents: Agents,
}

impl Fixture {
    fn new() -> Self {
        let tree = TempTree::new();
        tree.write(ARENA, app("Arena", &["assets/areas/hall/hall.jsonl"]));
        tree.write(
            "assets/areas/hall/hall.jsonl",
            format!(
                "{}[\"Shader\",{{\"source\":\"assets/areas/hall/glow.hlsl\"}}]\n",
                include("assets/areas/hall/mine.jsonl")
            ),
        );
        tree.write("assets/areas/hall/glow.hlsl", "// glow\n");
        tree.write("assets/areas/hall/mine.jsonl", "[\"PointLight\",{}]\n");
        let root = tree.path().canonicalize().unwrap();
        let projects = Projects::new([root.clone()]);
        let agents = Agents::new(
            Feed::default(),
            Arc::new(LiveSettings::new(ToolSettings::default(), None)),
            projects.clone(),
            None,
            None,
            Sessions::idle(),
        );
        let fixture = Self {
            tree,
            root,
            projects,
            agents,
        };
        for path in [
            "assets/areas/hall/hall.jsonl",
            "assets/areas/hall/glow.hlsl",
        ] {
            fixture.made(path, Some("arena.jsonl"));
        }
        fixture
    }

    // List the file at `path` as an agent just left it, made for `app`.
    fn made(&self, path: &str, app: Option<&str>) {
        let hash = hash_file(&self.root.join(path)).unwrap();
        let made: Made = serde_json::from_value(json!({ "app": app, "left": [hash] })).unwrap();
        Generated::of(&self.root).change(|files| {
            files.insert(path.to_string(), made);
        });
    }

    fn listed(&self) -> Vec<String> {
        let files = Generated::of(&self.root).files().unwrap();
        files.into_keys().collect()
    }

    fn params(&self, file: &str) -> Value {
        json!({ "folder": self.root.to_string_lossy(), "file": file })
    }

    fn deletable(&self, file: &str) -> Value {
        deletable(&self.projects, &self.params(file)).unwrap()
    }

    // Delete the app in `file` with what the page was told goes with it.
    fn delete(
        &self,
        file: &str,
        seen: &Value,
        discard: impl FnMut(&Path) -> Result<(), String>,
    ) -> Result<Value, String> {
        let mut params = self.params(file);
        params["seen"] = seen["seen"].clone();
        delete(&self.projects, &self.agents, &params, discard)
    }

    fn put_back(&self) -> Value {
        put_back(&self.projects, &self.agents, &self.params("")).unwrap()["in_the_way"].clone()
    }

    // Why what waits to go back does not.
    fn stuck(&self) -> String {
        let back = put_back(&self.projects, &self.agents, &self.params("")).unwrap();
        back["failed"].as_str().unwrap().to_string()
    }

    fn has(&self, path: &str) -> bool {
        self.root.join(path).exists()
    }

    // Every file of the project, with what it holds.
    fn contents(&self) -> BTreeMap<String, String> {
        fn walk(root: &Path, dir: &Path, into: &mut BTreeMap<String, String>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(root, &path, into);
                } else {
                    into.insert(named(root, &path), std::fs::read_to_string(&path).unwrap());
                }
            }
        }
        let mut into = BTreeMap::new();
        walk(&self.root, &self.root, &mut into);
        into
    }
}

// A stand-in for the system's trash, outside the project.
struct Trash(TempTree);

impl Trash {
    fn take(&self, folder: &Path) -> Result<(), String> {
        std::fs::rename(folder, self.0.join("arena")).map_err(|e| e.to_string())
    }

    fn restore(&self, root: &Path) {
        std::fs::rename(
            self.0.join("arena"),
            root.join(".concinnity/trashing/Arena"),
        )
        .unwrap();
    }
}

#[test]
fn an_app_goes_with_what_agents_made_for_it_and_comes_back_whole() {
    let project = Fixture::new();
    let before = project.contents();
    let listed = project.listed();
    std::fs::write(
        project.root.join("assets/areas/hall/glow.hlsl"),
        "// mine\n",
    )
    .unwrap();
    let edited = project.contents();
    assert_ne!(before, edited);
    let seen = project.deletable(ARENA);
    assert_eq!(seen["files"], 2);
    assert_eq!(seen["edited"], 1);
    assert_eq!(
        seen["folders"],
        json!([{ "folder": "assets/areas/hall", "files": 2 }])
    );
    // The person's file there does not keep what only the app uses.
    let trash = Trash(TempTree::new());
    let done = project.delete(ARENA, &seen, |folder| {
        assert_eq!(folder.file_name().unwrap(), "Arena");
        // A server may stop as soon as the trash has it.
        assert_eq!(project.listed(), [""; 0]);
        trash.take(folder)
    });
    assert_eq!(done.unwrap(), json!({ "file": ARENA }));
    let left: Vec<String> = project.contents().into_keys().collect();
    assert_eq!(left, ["assets/areas/hall/mine.jsonl"]);
    assert_eq!(project.listed(), [""; 0]);
    assert_eq!(project.put_back(), json!([]));

    // Taken out of the trash, it goes back to its place.
    trash.restore(&project.root);
    assert_eq!(project.put_back(), json!([]));
    assert_eq!(project.contents(), edited);
    assert_eq!(project.listed(), listed);
    assert_eq!(project.deletable(ARENA), seen);
}

#[test]
fn files_another_app_uses_stay_with_all_they_use() {
    let project = Fixture::new();
    project
        .tree
        .write("assets/areas/hall/lone.jsonl", "[\"PointLight\",{}]\n");
    project.made("assets/areas/hall/lone.jsonl", Some("arena.jsonl"));
    let uses = app("Market", &["assets/areas/hall/hall.jsonl"]);
    for (file, by) in [
        ("market.jsonl", "Market"),
        (".concinnity/archive/market.jsonl", "Market (archived)"),
        ("assets/areas/spare.jsonl", "assets/areas/spare.jsonl"),
    ] {
        project.tree.write(file, &uses);
        let seen = project.deletable(ARENA);
        assert_eq!(seen["files"], 1, "{file}");
        assert_eq!(seen["shared"], json!([{ "by": by, "files": 2 }]));
        std::fs::remove_file(project.root.join(file)).unwrap();
    }
    assert_eq!(project.deletable(ARENA)["files"], 3);
}

#[test]
fn files_another_app_reaches_through_a_file_no_search_lists_stay() {
    let project = Fixture::new();
    for between in [
        "assets/areas/.priv/u.jsonl",
        "assets/areas/.u.jsonl",
        "assets/areas/tag/u.jsonl",
        "assets/areas/up/u.JSONL",
        "assets/areas/up/u.inc",
        "shared/u.jsonl",
    ] {
        project.tree.write("assets/areas/tag/CACHEDIR.TAG", "");
        project
            .tree
            .write("market.jsonl", app("Market", &[between]));
        // One that includes itself in turn is read once.
        let text = include("assets/areas/hall/hall.jsonl") + &include(between);
        std::fs::create_dir_all(project.root.join("assets/areas/up")).unwrap();
        std::fs::create_dir_all(project.root.join("assets/areas/.priv")).unwrap();
        std::fs::create_dir_all(project.root.join("shared")).unwrap();
        std::fs::write(project.root.join(between), text).unwrap();
        let seen = project.deletable(ARENA);
        assert_eq!(seen["files"], 0, "{between}: {seen}");
        assert_eq!(seen["shared"], json!([{ "by": "Market", "files": 2 }]));
        std::fs::remove_file(project.root.join(between)).unwrap();
    }
}

#[test]
fn what_a_deleted_app_left_goes_with_the_app_that_uses_it() {
    let project = Fixture::new();
    project.tree.write(
        "market.jsonl",
        app("Market", &["assets/areas/hall/hall.jsonl"]),
    );
    let market = "market.jsonl";
    // Made for an app that is there, or only archived, it is not another's.
    assert_eq!(project.deletable(market)["files"], 0);
    let archive = |method: fn(&Projects, &Agents, &Value) -> Result<Value, String>| {
        method(&project.projects, &project.agents, &project.params(ARENA)).unwrap();
    };
    archive(super::super::archive);
    assert_eq!(project.deletable(market)["files"], 0);
    archive(super::super::restore);
    // Deleted alone, its assets stay, for the one that uses them.
    delete(
        &project.projects,
        &project.agents,
        &project.params(ARENA),
        |file| std::fs::remove_file(file).map_err(|e| e.to_string()),
    )
    .unwrap();
    assert_eq!(project.listed().len(), 2);
    assert_eq!(project.deletable(market)["files"], 2);
    // A new app in the deleted one's file has none of them.
    project.tree.write(ARENA, app("Arena", &[]));
    assert_eq!(project.deletable(ARENA)["files"], 0);
}

#[test]
fn nothing_goes_when_what_others_use_is_not_known() {
    let project = Fixture::new();
    for (text, why) in [
        (
            include("assets/areas/gone.jsonl"),
            "includes assets/areas/gone.jsonl",
        ),
        ("[\"Prop\",\n".to_string(), "cannot be read"),
    ] {
        project.tree.write("assets/notes.jsonl", text);
        let blocked = project.deletable(ARENA);
        let blocked = blocked["blocked"].as_str().unwrap();
        assert!(blocked.contains("assets/notes.jsonl"), "{blocked}");
        assert!(blocked.contains(why), "{blocked}");
        let refused = project.delete(ARENA, &json!({ "seen": "" }), |_| Ok(()));
        assert!(refused.unwrap_err().contains(why));
    }
    assert!(project.has(ARENA));
}

#[test]
fn nothing_goes_when_the_files_are_not_those_the_person_saw() {
    let project = Fixture::new();
    let seen = project.deletable(ARENA);
    project
        .tree
        .write("assets/areas/hall/glow.hlsl", "// new\n");
    let before = project.contents();
    let changed = project
        .delete(ARENA, &seen, |_| panic!("nothing is discarded"))
        .unwrap();
    assert_eq!(changed["changed"], project.deletable(ARENA));
    assert_eq!(changed["changed"]["edited"], 1);
    assert_eq!(project.contents(), before);
}

#[test]
fn everything_goes_back_when_the_trash_refuses_it() {
    let project = Fixture::new();
    let before = project.contents();
    let seen = project.deletable(ARENA);
    let refused = project.delete(ARENA, &seen, |folder| {
        assert!(folder.join("arena.jsonl").exists());
        assert!(!project.has(ARENA));
        Err("the trash is full".to_string())
    });
    assert!(refused.unwrap_err().contains("the trash is full"));
    assert_eq!(project.contents(), before);
    assert_eq!(project.listed().len(), 2);
}

#[cfg(unix)]
#[test]
fn everything_goes_back_when_a_file_cannot_be_moved() {
    use std::os::unix::fs::PermissionsExt as _;

    let project = Fixture::new();
    let locked = project.tree.write("assets/areas/vault/vault.jsonl", "");
    project.made("assets/areas/vault/vault.jsonl", Some("arena.jsonl"));
    let before = project.contents();
    let seen = project.deletable(ARENA);
    assert_eq!(seen["files"], 3);
    let folder = locked.parent().unwrap();
    let writable = |mode| {
        std::fs::set_permissions(folder, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    writable(0o555);
    // A privileged user moves it all the same.
    let held = std::fs::write(folder.join("probe"), "").is_err();
    let refused = held.then(|| project.delete(ARENA, &seen, |_| panic!("nothing is discarded")));
    writable(0o755);
    if let Some(refused) = refused {
        let why = refused.unwrap_err();
        assert!(why.contains("assets/areas/vault/vault.jsonl"), "{why}");
        assert_eq!(project.contents(), before);
    }
}

// What a server killed partway leaves: some files moved, and one move back cut
// short once its name was taken.
#[test]
fn what_a_stopped_server_left_goes_back_unless_a_file_is_in_the_way() {
    let project = Fixture::new();
    let before = project.contents();
    let listed = project.listed();
    let seen = project.deletable(ARENA);
    let stopped = RefCell::new(None);
    let trash = Trash(TempTree::new());
    project
        .delete(ARENA, &seen, |folder| {
            *stopped.borrow_mut() = Some(folder.to_path_buf());
            trash.take(folder)
        })
        .unwrap();
    trash.restore(&project.root);
    let folder = stopped.into_inner().unwrap();
    std::fs::create_dir_all(project.root.join("assets/areas/hall")).unwrap();
    std::fs::rename(folder.join(ARENA), project.root.join(ARENA)).unwrap();
    let glow = "assets/areas/hall/glow.hlsl";
    project.tree.write(glow, "// a person's\n");
    let held = project.contents();
    assert_eq!(project.put_back(), json!([glow]));
    assert_eq!(project.contents(), held, "nothing moves");

    project.tree.write(glow, "");
    assert_eq!(project.put_back(), json!([]));
    assert_eq!(project.contents(), before);
    assert_eq!(project.listed(), listed);
    assert!(!folder.exists());
}

// A folder in `.concinnity/trashing` can come with a project from anyone.
#[test]
fn a_folder_that_came_with_a_project_puts_nothing_outside_its_assets() {
    let project = Fixture::new();
    std::fs::create_dir_all(project.root.join(".git/hooks")).unwrap();
    let planted = ".concinnity/trashing/x";
    for path in [
        ".git/hooks/pre-commit",
        ".git/hooks/pre-commit.jsonl",
        "assets/.git/config.jsonl",
        "assets/pre-commit",
        "assets/../.git/hooks/a.jsonl",
        ".concinnity/library.jsonl",
        ".concinnity/archive/.a/a.jsonl",
        "notes.md",
    ] {
        let items = json!([{ "path": path, "made": null }]).to_string();
        project
            .tree
            .write(&format!("{planted}/restore.json"), items);
        let at = format!("{planted}/{path}");
        std::fs::create_dir_all(project.root.join(&at).parent().unwrap()).unwrap();
        std::fs::create_dir_all(project.root.join(planted).join("assets")).unwrap();
        std::fs::write(project.root.join(&at), "planted\n").unwrap();
        let before = project.contents();
        let failed = project.stuck();
        assert!(failed.contains(planted), "{failed}");
        assert!(failed.contains("not a file of the project's"), "{failed}");
        assert_eq!(project.contents(), before, "{path}");
    }
    // One whose contents are damaged is named too.
    project.tree.write(&format!("{planted}/restore.json"), "[{");
    let failed = project.stuck();
    assert!(failed.contains(planted), "{failed}");
}

#[cfg(unix)]
#[test]
fn nothing_goes_to_the_trash_or_back_through_a_link() {
    use std::os::unix::fs::symlink;

    let project = Fixture::new();
    std::fs::create_dir_all(project.root.join(".git/hooks")).unwrap();
    let planted = project.root.join(".concinnity/trashing/x");
    let file = "assets/art/a.jsonl";
    let items = json!([{ "path": file, "made": null }]).to_string();
    project
        .tree
        .write(".concinnity/trashing/x/restore.json", items);

    // The way to its place is a link.
    project
        .tree
        .write(".concinnity/trashing/x/assets/art/a.jsonl", "planted\n");
    symlink("../.git/hooks", project.root.join("assets/art")).unwrap();
    assert!(project.stuck().contains("not a folder of its own"));
    assert!(!project.has(".git/hooks/a.jsonl"));

    // The way to it in the gathered folder is.
    std::fs::remove_file(project.root.join("assets/art")).unwrap();
    std::fs::remove_dir_all(planted.join("assets/art")).unwrap();
    project.tree.write(".git/hooks/a.jsonl", "kept\n");
    symlink("../../../../.git/hooks", planted.join("assets/art")).unwrap();
    assert!(project.stuck().contains("not a folder of its own"));
    assert!(project.has(".git/hooks/a.jsonl"));
    assert!(!project.has(file));
    std::fs::remove_dir_all(&planted).unwrap();

    // An app whose file is a link would not come back, so its assets stay.
    std::fs::rename(
        project.root.join(ARENA),
        project.root.join("assets/moved.jsonl"),
    )
    .unwrap();
    symlink("assets/moved.jsonl", project.root.join(ARENA)).unwrap();
    let blocked = project.deletable(ARENA);
    assert!(
        blocked["blocked"].as_str().unwrap().contains(ARENA),
        "{blocked}"
    );
}

#[test]
fn files_in_a_library_stay() {
    let project = Fixture::new();
    std::fs::create_dir_all(project.root.join("assets/areas/hall/.concinnity")).unwrap();
    let hall = project.deletable(ARENA);
    assert_eq!(
        (&hall["files"], &hall["blocked"]),
        (&json!(0), &json!(null))
    );
}
