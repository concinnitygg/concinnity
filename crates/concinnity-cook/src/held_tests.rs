//! Every way a build reads a file an application names, tried on real files
//! that the application may not use: outside its project by a full path, by
//! `..` and through a link.

use std::path::{Path, PathBuf};

use concinnity_host::store::source::Root;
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

    // The project as a build reads it.
    fn root(&self) -> Root {
        Root::at(&self.folder).with_presets(self.folder.join("assets"))
    }

    // The folders a build may not read `name` from, each as an application
    // would name it.
    fn refused(&self) -> Vec<String> {
        let outer = self.folder.with_file_name("outer");
        let mut places = vec![outer.to_string_lossy().into_owned(), "../outer".to_string()];
        if cfg!(unix) {
            places.push("assets/link".to_string());
        }
        places
    }
}

// What says a path was refused for where it is, in any wording.
fn is_refusal(error: &str) -> bool {
    ["content root", "leads out of"]
        .iter()
        .any(|said| error.contains(said))
}

// Try `read` on `name` in every place of `project`: a place a build may not
// read from is refused, and one in the project is not, hidden or not.
fn each_place(name: &str, read: impl Fn(&str, &Root) -> Result<(), String>) {
    let project = Project::new();
    let root = project.root();
    for place in project.refused() {
        let path = format!("{place}/{name}");
        let error = read(&path, &root).expect_err(&path);
        assert!(is_refusal(&error), "{path}: {error}");
    }
    for place in ["assets/open", "src", "assets/.hid"] {
        let inside = format!("{place}/{name}");
        if let Err(error) = read(&inside, &root) {
            assert!(!is_refusal(&error), "{inside}: {error}");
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
    let root = project.root();
    let read = |sibling: &str| {
        let gltf = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 1, "uri": sibling }]
        });
        std::fs::write(project.folder.join("assets/scene.gltf"), gltf.to_string()).unwrap();
        let named = crate::import::gltf_source::referenced_files("assets/scene.gltf", Some(&root));
        (
            named.len(),
            crate::import::glb::parse_glb("assets/scene.gltf", Some(&root)).map(drop),
        )
    };
    let mut refused = vec!["../src/x.bin"];
    if cfg!(unix) {
        refused.push("link/x.bin");
    }
    for sibling in refused {
        let (named, parsed) = read(sibling);
        assert!(parsed.is_err(), "{sibling}");
        assert_eq!(named, 0, "{sibling} is hashed");
    }
    for sibling in ["open/x.bin", ".hid/x.bin"] {
        let (named, parsed) = read(sibling);
        assert_eq!(named, 1, "{sibling}");
        assert!(!parsed.is_err_and(|e| is_refusal(&e)), "{sibling}");
    }
}

#[test]
fn a_preset_is_found_only_where_the_build_may_read() {
    let project = Project::new();
    let load = |name: &str, root: &Root| {
        !crate::build_only::preset::load_preset_obj(name, "palettes", Some(root)).is_null()
    };
    let root = project.root();
    let mut refused = vec!["../../../outer/palettes/x", "../../../outer/x"];
    if cfg!(unix) {
        refused.push("link/x");
    }
    for name in refused {
        assert!(!load(name, &root), "{name}");
    }
    assert!(load("x", &root));
}

#[test]
fn a_path_is_checked_where_it_really_is() {
    let project = Project::new();
    let root = project.root();
    assert!(root.check(Path::new("assets/open/x.png")).is_ok());
    assert!(
        root.check(&project.folder.join("assets/open/x.png"))
            .is_ok()
    );
    assert!(root.check(Path::new("app.jsonl")).is_ok());
    assert!(root.check(Path::new("../outer/x.png")).is_err());
}
