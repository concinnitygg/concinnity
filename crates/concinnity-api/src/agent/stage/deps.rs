//! What an area's entries reference elsewhere in the application, and what
//! that references in turn: copied to the area's stage, so its materials,
//! meshes and prefabs look there as they do in the application. The
//! application's `Variables` come too, which behaviors use by variable name.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

use concinnity_cook::authoring::refs::{referenced_names, retarget_references};
use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::{WorldJsonlAsset, entry_id, entry_type};
use concinnity_cook::build_only::include::{SourcedEntry, rebase_files};
use serde_json::Value;

/// Copies of the entries of `elsewhere` that `own` references, closed over
/// what they reference themselves, in the order the application declares them
/// and with their file paths read from `root`. A copy lets go of what
/// [`left_out`] says a stage has no use for; one the area itself names is
/// copied whatever it is, as the area's files do not load without it. A name
/// nothing declares is left for the check to report. The application's
/// `Variables` are copied unless `own` declares its own, as a world has one.
pub(super) fn needed(own: &[SourcedEntry], elsewhere: &[SourcedEntry], root: &Path) -> Vec<Value> {
    let declared: HashSet<&str> = own.iter().filter_map(|s| entry_id(&s.entry)).collect();
    let mut by_id: HashMap<&str, usize> = HashMap::new();
    for (at, sourced) in elsewhere.iter().enumerate() {
        if let Some(id) = entry_id(&sourced.entry) {
            by_id.entry(id).or_insert(at);
        }
    }
    let find = |name: &str| {
        (!declared.contains(name))
            .then(|| by_id.get(name).copied())
            .flatten()
    };

    let mut copies: HashMap<usize, Value> = HashMap::new();
    let mut wanted: VecDeque<usize> = own
        .iter()
        .flat_map(|s| names(&s.entry))
        .filter_map(|name| find(&name))
        .collect();
    let variables = |s: &SourcedEntry| entry_type(&s.entry) == Some(RegisteredType::Variables);
    if !own.iter().any(variables) {
        wanted.extend(elsewhere.iter().position(variables));
    }
    while let Some(at) = wanted.pop_front() {
        if copies.contains_key(&at) {
            continue;
        }
        let sourced = &elsewhere[at];
        let mut entry = sourced.entry.clone();
        if let Some(from) = &sourced.root {
            rebase_files(&mut entry, from, root);
        }
        for name in names(&entry) {
            let target = find(&name).and_then(|at| entry_type(&elsewhere[at].entry));
            if let Some(ty) = target.filter(|ty| left_out(*ty)) {
                retarget_references(&mut entry, ty.as_str(), &name, None);
            }
        }
        wanted.extend(names(&entry).iter().filter_map(|name| find(name)));
        copies.insert(at, entry);
    }
    let mut copies: Vec<(usize, Value)> = copies.into_iter().collect();
    copies.sort_by_key(|(at, _)| *at);
    copies.into_iter().map(|(_, entry)| entry).collect()
}

// The names `entry` references.
fn names(entry: &Value) -> Vec<String> {
    let mut entry = entry.clone();
    // Reading one needs an id, which an anonymous entry lacks.
    if entry_id(&entry).is_none() {
        concinnity_cook::authoring::world::set_entry_id(&mut entry, "_");
    }
    WorldJsonlAsset::from_value(&entry)
        .map_or_else(|_| Vec::new(), |asset| referenced_names(&asset))
}

// Whether a stage has no use for a `ty` a copy references: the application's
// cameras and lights, what drives it, its stories and its interface.
fn left_out(ty: RegisteredType) -> bool {
    use RegisteredType as T;
    matches!(
        ty,
        T::Camera3D
            | T::CameraShot
            | T::CameraTrack
            | T::DirectionalLight
            | T::PointLight
            | T::SpotLight
            | T::RectAreaLight
            | T::Behavior
            | T::Story
            | T::StoryImport
            | T::Screen
            | T::Menu
            | T::MainMenu
            | T::Modal
            | T::Panel
            | T::GlassPanel
            | T::TextLabel
            | T::Sprite
            | T::Button
            | T::HitRegion
            | T::KeyBinding
    )
}
