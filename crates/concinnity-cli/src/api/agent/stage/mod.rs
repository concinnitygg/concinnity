//! The stage a task's work is looked at on: a small world of its own with a
//! camera, a sun, a sky and a floor, which includes the task's areas as they
//! are. It holds copies of what the areas reference elsewhere in the
//! application, and is written again for each look. It
//! is kept out of the project, in the folder the tools write the project's
//! outputs to, so no agent writes it, no check reads it and no undo notes it;
//! its paths are read from the project's assets folder as any file's are. A
//! task that holds no area is looked at in the whole application instead, and
//! so is any task that asks to be.
//!
//!   deps  what the areas reference elsewhere

mod deps;

use concinnity_host::store::source::Root;
use std::collections::HashSet;
use std::ffi::OsStr;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::{entry_handles, entry_type, write_world_jsonl};
use concinnity_cook::build_only::include::{SourcedEntry, is_include};
use concinnity_host::store::atomic;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::area;
use super::claim::Claim;
use super::journal::hex;
use crate::authoring::named;
use crate::command::apps_under;
use crate::project::Layout;

// The longest name that spells its areas out; a longer one is hashed, well
// within what a file system takes.
const NAME_CHARS: usize = 128;

// The top of the floor, under anything placed at the ground's height.
const FLOOR_TOP: f32 = -0.02;

// Half the floor's width, and half its thickness.
const FLOOR_HALF: f32 = 500.0;
const FLOOR_THICK: f32 = 0.5;

/// What a look at a task opens.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Stage {
    /// The file, as a session is asked to open it: the stage's full path, or
    /// the application's from the top of the project.
    pub(super) file: String,
    /// What the task's own files declare in it, by the names the world gives.
    pub(super) names: Vec<String>,
    /// Whether it holds the task's areas alone, not the whole application.
    pub(super) alone: bool,
    /// Whether it declares a camera, as every stage of a task's areas does.
    pub(super) camera: bool,
}

/// The stage of a task holding `claim` in the project at `at`, written as
/// the project stands now, or with `whole` the application itself. Its prompt
/// is about the application in the file `app`, when it names one.
///
/// # Errors
///
/// When the task holds nothing that can be opened, or a file cannot be read or
/// written.
pub(super) fn prepare(
    at: &Layout,
    app: Option<&str>,
    claim: &Claim,
    whole: bool,
) -> Result<Stage, String> {
    let root = at.root();
    if whole {
        return application(at, app, claim);
    }
    let areas = areas(at, claim);
    if areas.is_empty() {
        // Areas since taken back leave nothing of the task's to show.
        if claim.files.is_empty() || !claim.areas.is_empty() {
            return Err("the task has nothing to look at".to_string());
        }
        return application(at, app, claim);
    }
    let file = path(root, &areas);
    write(at, app, &file, &areas).map_err(|e| format!("the stage could not be written: {e}"))?;
    let indexes: Vec<PathBuf> = areas
        .iter()
        .map(|a| root.join(area::index_of(at, a)))
        .collect();
    let held = &at.held(at.seen());
    let own = sources(held, &indexes);
    let names = names(held, &file, |path| own.contains(path));
    Ok(Stage {
        file: file.to_string_lossy().into_owned(),
        names,
        alone: true,
        camera: true,
    })
}

// The areas `claim` holds that are there now.
fn areas<'a>(at: &Layout, claim: &'a Claim) -> Vec<&'a str> {
    claim
        .areas
        .iter()
        .map(|folder| area::name_of(folder))
        .filter(|name| area::exists(at, name))
        .collect()
}

// The stage of `areas` for the project in `folder`, named after them all so
// no other set shares it.
fn path(folder: &Path, areas: &[&str]) -> PathBuf {
    let mut slug = areas.join("+");
    if slug.len() > NAME_CHARS {
        let digest = hex(&Sha256::digest(&slug)[..8]);
        slug = format!("{}+{digest}", areas.first().copied().unwrap_or_default());
    }
    crate::project::previews_of(folder).join(format!("{slug}.jsonl"))
}

// Write the stage of `areas` of the project at `at` to `stage`, with what they
// reference in the application in the file `app`, or in any when it names none.
fn write(at: &Layout, app: Option<&str>, stage: &Path, areas: &[&str]) -> io::Result<()> {
    let root = at.root();
    let indexes: Vec<PathBuf> = areas
        .iter()
        .map(|a| root.join(area::index_of(at, a)))
        .collect();
    let held = &at.held(at.seen());
    let own: Vec<SourcedEntry> = indexes
        .iter()
        .map(|index| entries(held, index))
        .collect::<io::Result<Vec<_>>>()?
        .concat();
    let needed = deps::needed(&own, &elsewhere(held, app, &indexes), root);
    if let Some(previews) = stage.parent() {
        // A link a project came with may lead the folder anywhere.
        crate::project::previews_stay(root, previews)?;
        std::fs::create_dir_all(previews)?;
    }
    let there: HashSet<RegisteredType> = own
        .iter()
        .map(|sourced| &sourced.entry)
        .chain(&needed)
        .filter_map(entry_type)
        .collect();
    let text = text(at, &there, needed, areas)?;
    // A link there is replaced, not written through.
    atomic::replace(stage, |out| out.write_all(text.as_bytes()))
}

// The stage's file: its own assets, then what the areas reference, which is
// declared ahead of what they do with it, then the areas. A part of which a
// world has only one is left to the areas when `there` has it, and so is the
// ground.
fn text(
    at: &Layout,
    there: &HashSet<RegisteredType>,
    deps: Vec<Value>,
    areas: &[&str],
) -> io::Result<String> {
    let grounded = [
        RegisteredType::Planet,
        RegisteredType::Terrain,
        RegisteredType::VoxelWorld,
    ]
    .iter()
    .any(|ty| there.contains(ty));
    let entry = |ty: RegisteredType, args: Value| json!({ "type": ty.as_str(), "args": args });
    let mut stage = vec![
        entry(
            RegisteredType::Camera3D,
            json!({ "$id": "_stage.camera", "position": [6.0, 5.0, 8.0], "yaw": 0.64, "pitch": -0.4 }),
        ),
        entry(
            RegisteredType::DirectionalLight,
            json!({ "direction": [0.4, 0.8, 0.45], "color": [1.0, 0.97, 0.92], "intensity": 3.0 }),
        ),
        entry(RegisteredType::Atmosphere, json!({})),
    ];
    stage.retain(|e| entry_type(e).is_none_or(|ty| !ty.singleton() || !there.contains(&ty)));
    if !grounded {
        stage.extend([
            entry(
                RegisteredType::ProceduralMesh,
                json!({
                    "$id": "_stage.floor_mesh",
                    "generator": "box",
                    "half_extents": [FLOOR_HALF, FLOOR_THICK, FLOOR_HALF],
                }),
            ),
            entry(
                RegisteredType::Material,
                json!({ "$id": "_stage.floor_material", "tint": [0.35, 0.35, 0.34], "roughness": 0.95 }),
            ),
            entry(
                RegisteredType::Prop,
                json!({
                    "$id": "_stage.floor",
                    "mesh": "_stage.floor_mesh",
                    "material": "_stage.floor_material",
                    "position": [0.0, FLOOR_TOP - FLOOR_THICK, 0.0],
                    "collider": { "half_extents": [FLOOR_HALF, FLOOR_THICK, FLOOR_HALF] },
                }),
            ),
        ]);
    }
    let include = |path: &str| entry(RegisteredType::Include, json!({ "path": path }));
    stage.extend(deps);
    stage.extend(areas.iter().map(|name| include(&area::index_of(at, name))));
    write_world_jsonl(&stage)
}

// The whole application, the one in the file `chosen` or the project's only
// one, with what `claim`'s files and areas declare in it.
fn application(at: &Layout, chosen: Option<&str>, claim: &Claim) -> Result<Stage, String> {
    let root = at.root();
    let app = area::application(root, chosen)?.path;
    let indexes: Vec<PathBuf> = areas(at, claim)
        .iter()
        .map(|a| root.join(area::index_of(at, a)))
        .collect();
    let held = &at.held(at.seen());
    let mut own = sources(held, &indexes);
    own.extend(claim.files.iter().map(|f| real(&root.join(f))));
    let names = names(held, &app, |path| own.contains(path));
    let camera = entries(held, &app)
        .unwrap_or_default()
        .iter()
        .any(|s| entry_type(&s.entry) == Some(RegisteredType::Camera3D));
    Ok(Stage {
        file: named(root, &app),
        names,
        alone: false,
        camera,
    })
}

// What the world of `file` declares in the files `of` says, by the names it
// gives them. Resources are named by what places them.
fn names(root: &Root, file: &Path, of: impl Fn(&Path) -> bool) -> Vec<String> {
    let sourced = entries(root, file).unwrap_or_default();
    let all: Vec<Value> = sourced.iter().map(|s| s.entry.clone()).collect();
    entry_handles(&all)
        .into_iter()
        .zip(&sourced)
        .filter(|(_, s)| of(&real(s.file.as_deref().unwrap_or(file))))
        .filter(|(_, s)| entry_type(&s.entry).is_some_and(|ty| !ty.is_resource()))
        .filter(|(_, s)| !is_include(&s.entry))
        .filter_map(|(name, _)| name)
        .collect()
}

// The application's entries that are in none of the files `indexes` include:
// the first application that includes them all, the one in the file `chosen`
// before the others, or nothing when none does.
fn elsewhere(root: &Root, chosen: Option<&str>, indexes: &[PathBuf]) -> Vec<SourcedEntry> {
    let own = sources(root, indexes);
    let mut apps = apps_under(root.dir());
    if let Some(chosen) = chosen {
        apps.sort_by_key(|app| app.path.file_name() != Some(OsStr::new(chosen)));
    }
    apps.into_iter()
        .filter_map(|app| entries(root, &app.path).ok())
        .find(|all| {
            indexes.iter().all(|index| {
                let index = real(index);
                // An empty file has no entry of its own to be seen by.
                all.iter().any(|s| includes(root.dir(), s, &index))
            })
        })
        .unwrap_or_default()
        .into_iter()
        .filter(|s| !is_include(&s.entry))
        .filter(|s| {
            !s.file
                .as_deref()
                .is_some_and(|file| own.contains(&real(file)))
        })
        .collect()
}

// Whether `sourced` is the `Include` line that names `file`.
fn includes(root: &Path, sourced: &SourcedEntry, file: &Path) -> bool {
    is_include(&sourced.entry)
        && sourced.entry["args"]["path"]
            .as_str()
            .is_some_and(|path| real(&sourced.root.as_deref().unwrap_or(root).join(path)) == file)
}

// `indexes` and every file they include.
fn sources(root: &Root, indexes: &[PathBuf]) -> HashSet<PathBuf> {
    let included = indexes
        .iter()
        .flat_map(|index| entries(root, index).unwrap_or_default())
        .filter_map(|sourced| sourced.file);
    indexes
        .iter()
        .cloned()
        .chain(included)
        .map(|path| real(&path))
        .collect()
}

// Every entry of the file at `path` and of those it includes, as an agent may
// read them from `root`.
fn entries(root: &Root, path: &Path) -> io::Result<Vec<SourcedEntry>> {
    crate::authoring::sourced(path, Some(root))
}

// `path` through any link, so one file has one name.
fn real(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(test)]
mod tests;
