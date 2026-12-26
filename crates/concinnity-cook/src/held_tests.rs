//! Every way a build reads a file an application names, tried on real files
//! that the application may not use: outside its project by a full path, by
//! `..` and through a link, and for an agent's build, in the project but
//! outside its assets folder or hidden in it.

use std::path::{Path, PathBuf};

use concinnity_host::store::source::{Root, Seen};
use serde_json::{Value, json};

use crate::authoring::registry::RegisteredType;
use crate::authoring::world::WorldSource;

// A project in a folder of its own, beside a folder of files that are not its.
struct Project {
    _dir: tempfile::TempDir,
    folder: PathBuf,
}

// Each file is there under every name a route asks for, so a refusal is of the
// place and not of a missing file.
const NAMES: [&str; 10] = [
    "x.png", "x.jsonl", "x.md", "x.json", "x.hlsl", "x.hdr", "x.ttf", "x.ogg", "x.gltf", "x.bin",
];

impl Project {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let top = dir.path().canonicalize().unwrap();
        let folder = top.join("project");
        for place in [
            "outer",
            "outer/palettes",
            "project/src",
            "project/assets/.hid",
            "project/assets/open",
            "project/assets/palettes/.hid",
        ] {
            let place = top.join(place);
            std::fs::create_dir_all(&place).unwrap();
            for name in NAMES {
                std::fs::write(place.join(name), "{\"args\":{\"entries\":[]}}").unwrap();
            }
        }
        #[cfg(unix)]
        for link in ["project/assets/link", "project/assets/palettes/link"] {
            std::os::unix::fs::symlink(top.join("outer"), top.join(link)).unwrap();
        }
        std::fs::write(folder.join("app.jsonl"), "").unwrap();
        Self { _dir: dir, folder }
    }

    // The project as a terminal's build reads it, or as an agent's does.
    fn root(&self, for_an_agent: bool) -> Root {
        let root = Root::at(&self.folder).with_presets(self.folder.join("assets"));
        if for_an_agent {
            root.only(Seen {
                assets: "assets".to_string(),
                files: ["app.jsonl".to_string()].into(),
            })
        } else {
            root
        }
    }

    // The folders a build may not read `name` from, each as an application
    // would name it.
    fn refused(&self, for_an_agent: bool) -> Vec<String> {
        let outer = self.folder.with_file_name("outer");
        let mut places = vec![outer.to_string_lossy().into_owned(), "../outer".to_string()];
        if cfg!(unix) {
            places.push("assets/link".to_string());
        }
        if for_an_agent {
            places.extend(["src", "assets/.hid", "assets/../src"].map(str::to_string));
        }
        places
    }
}

// What says a path was refused for where it is, in either wording.
fn is_refusal(error: &str) -> bool {
    ["content root", "may be used here", "leads out of"]
        .iter()
        .any(|said| error.contains(said))
}

// Try `read` on `name` in every place of `project`, for a terminal's build and
// for an agent's: a place a build may not read from is refused, and the open
// one is not.
fn each_place(name: &str, read: impl Fn(&str, &Root) -> Result<(), String>) {
    let project = Project::new();
    for for_an_agent in [false, true] {
        let root = project.root(for_an_agent);
        for place in project.refused(for_an_agent) {
            let path = format!("{place}/{name}");
            let error = read(&path, &root).expect_err(&path);
            assert!(
                is_refusal(&error),
                "{path} (agent: {for_an_agent}): {error}"
            );
        }
        let open = format!("assets/open/{name}");
        if let Err(error) = read(&open, &root) {
            assert!(!is_refusal(&error), "{open}: {error}");
        }
        if !for_an_agent {
            let inside = format!("src/{name}");
            if let Err(error) = read(&inside, &root) {
                assert!(!is_refusal(&error), "{inside}: {error}");
            }
        }
    }
}

fn prepare(line: &Value, root: &Root) -> Result<(), String> {
    let text = format!("{line}\n");
    let app = root.dir().join("app.jsonl");
    crate::prepare_world(WorldSource::file(&text, &app, Some(root)))
        .map(drop)
        .map_err(|errors| errors.to_string())
}

#[test]
fn an_include_reads_no_file_the_build_may_not() {
    each_place("x.jsonl", |path, root| {
        prepare(&json!(["Include", { "path": path }]), root)
    });
}

#[test]
fn a_story_reads_no_file_the_build_may_not() {
    each_place("x.md", |path, root| {
        prepare(&json!(["StoryImport", { "source": path }]), root)
    });
}

// A story's pictures and sounds are a `Texture` and an `AudioClip`, so they are
// among these.
#[test]
fn no_asset_compiles_from_a_file_the_build_may_not_read() {
    use RegisteredType as T;
    let routes = [
        (T::Texture, "x.png", json!({ "source": "" }), "/source"),
        (T::ColorLut, "x.png", json!({ "source": "" }), "/source"),
        (
            T::CubemapTexture,
            "x.hdr",
            json!({ "source": "", "face_size": 8 }),
            "/source",
        ),
        (
            T::EnvironmentMap,
            "x.hdr",
            json!({ "source": "" }),
            "/source",
        ),
        (T::AudioClip, "x.ogg", json!({ "source": "" }), "/source"),
        (
            T::Font,
            "x.ttf",
            json!({ "path": "", "size_px": 12 }),
            "/path",
        ),
        (
            T::File,
            "x.png",
            json!({ "path": "", "kind": "obj" }),
            "/path",
        ),
        (T::Shader, "x.hlsl", json!({ "fragment": "" }), "/fragment"),
        (
            T::SdfVolume,
            "x.hlsl",
            json!({ "fragment_shader": "" }),
            "/fragment_shader",
        ),
    ];
    for (ty, name, args, field) in routes {
        each_place(name, |path, root| {
            let mut args = args.clone();
            *args.pointer_mut(field).unwrap() = path.into();
            let hashed = ty.source_files(&args, Some(root));
            let compiled = ty.compile_payload(&args, Some(root));
            if compiled.as_ref().is_err_and(|e| is_refusal(&e.to_string())) {
                assert_eq!(
                    hashed,
                    Vec::<PathBuf>::new(),
                    "{} hashes {path}",
                    ty.as_str()
                );
            }
            compiled.map(drop).map_err(|e| e.to_string())
        });
    }
}

#[test]
fn a_scene_file_and_its_siblings_are_read_only_where_the_build_may() {
    each_place("x.gltf", |path, root| {
        crate::cache::expand_key(path, &json!({}), Some(root))
            .map(drop)
            .map_err(|e| e.to_string())?;
        crate::import::glb::parse_glb(path, Some(root)).map(drop)
    });
    // A file that a `.gltf` the build may read names beside it. It names nothing
    // above its own folder, so only what is in the assets folder is tried.
    let project = Project::new();
    for for_an_agent in [false, true] {
        let root = project.root(for_an_agent);
        let read = |sibling: &str| {
            let gltf = json!({
                "asset": { "version": "2.0" },
                "buffers": [{ "byteLength": 1, "uri": sibling }]
            });
            std::fs::write(project.folder.join("assets/scene.gltf"), gltf.to_string()).unwrap();
            let named =
                crate::import::gltf_source::referenced_files("assets/scene.gltf", Some(&root));
            (
                named.len(),
                crate::import::glb::parse_glb("assets/scene.gltf", Some(&root)).map(drop),
            )
        };
        let mut refused = vec!["../src/x.bin"];
        if cfg!(unix) {
            refused.push("link/x.bin");
        }
        if for_an_agent {
            refused.push(".hid/x.bin");
        }
        for sibling in refused {
            let (named, parsed) = read(sibling);
            assert!(parsed.is_err(), "{sibling} (agent: {for_an_agent})");
            assert_eq!(named, 0, "{sibling} is hashed (agent: {for_an_agent})");
        }
        let (named, parsed) = read("open/x.bin");
        assert_eq!(named, 1);
        assert!(!parsed.is_err_and(|e| is_refusal(&e)));
    }
}

#[test]
fn a_preset_is_found_only_where_the_build_may_read() {
    let project = Project::new();
    let load = |name: &str, root: &Root| {
        !crate::build_only::preset::load_preset_obj(name, "palettes", Some(root)).is_null()
    };
    for for_an_agent in [false, true] {
        let root = project.root(for_an_agent);
        let mut refused = vec!["../../../outer/palettes/x", "../../../outer/x"];
        if cfg!(unix) {
            refused.push("link/x");
        }
        if for_an_agent {
            refused.extend([".hid/x", "../../src/x"]);
        }
        for name in refused {
            assert!(!load(name, &root), "{name} (agent: {for_an_agent})");
        }
        assert!(load("x", &root));
    }
}

// The memo of what a `.gltf` names is shared by every build of a process, so a
// build that may read less is not told of what another found.
#[test]
fn what_one_build_found_is_not_handed_to_one_that_may_read_less() {
    let project = Project::new();
    let gltf = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": 1, "uri": ".hid/x.png" }]
    });
    std::fs::write(project.folder.join("assets/memo.gltf"), gltf.to_string()).unwrap();
    let named = |root: &Root| {
        crate::import::gltf_source::referenced_files("assets/memo.gltf", Some(root)).len()
    };
    assert_eq!(named(&project.root(false)), 1);
    assert_eq!(named(&project.root(true)), 0);
    assert_eq!(named(&project.root(false)), 1);
}

#[test]
fn a_path_is_checked_where_it_really_is() {
    let project = Project::new();
    let root = project.root(true);
    assert!(root.check(Path::new("assets/open/x.png")).is_ok());
    assert!(
        root.check(&project.folder.join("assets/open/x.png"))
            .is_ok()
    );
    assert!(root.check(Path::new("app.jsonl")).is_ok());
    assert!(root.check(Path::new("src/x.png")).is_err());
}
