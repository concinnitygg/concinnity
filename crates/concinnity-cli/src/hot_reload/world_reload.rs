//! A world-file save, brought to the running world. The save compiles in
//! memory, and a failure keeps the running world. Each changed entry goes to
//! the applier for its type; an edit any applier cannot take restarts the world
//! from the compile instead.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::WorldJsonlAsset;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::ecs::World;
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_engine::render::world_load::source_maps::ProceduralMeshSourceMap;
use concinnity_host::thread::asset_id::BuildTables;

use super::appliers::{Edit, applier};
use super::world_diff::{Change, diff};
use crate::run::Replacement;

/// What a save asks of the running world.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Plan {
    /// Nothing the running world was built from changed.
    Unchanged,
    /// Apply each entry at these positions, the same in both worlds.
    InPlace(Vec<usize>),
    /// Restart the world from the compile.
    Reload(Fallback),
}

/// Why a save restarts the world.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Fallback {
    Added(RegisteredType, String),
    Removed(RegisteredType, String),
    Unhandled(RegisteredType, String),
    Refused(RegisteredType, String, String),
    // Entries moved, so the two worlds' asset ids no longer line up.
    Moved,
    // What the running world was built from is not known.
    Untracked,
}

impl fmt::Display for Fallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Added(ty, id) => write!(f, "{} '{id}' was added", ty.as_str()),
            Self::Removed(ty, id) => write!(f, "{} '{id}' was removed", ty.as_str()),
            Self::Unhandled(ty, id) => {
                write!(f, "{} '{id}' changed and cannot apply live", ty.as_str())
            }
            Self::Refused(ty, id, why) => {
                write!(f, "{} '{id}' cannot apply live: {why}", ty.as_str())
            }
            Self::Moved => f.write_str("entries moved"),
            Self::Untracked => f.write_str("the running world's entries are unknown"),
        }
    }
}

/// Decide what the changes between `old` and `new` ask of the running world:
/// an addition or removal, or an edit no applier takes, restarts it.
pub(super) fn plan(
    changes: &[Change],
    old: &[WorldJsonlAsset],
    new: &[WorldJsonlAsset],
    handles: impl Fn(RegisteredType) -> bool,
) -> Plan {
    if changes.is_empty() {
        return Plan::Unchanged;
    }
    let mut in_place = Vec::new();
    for change in changes {
        match *change {
            Change::Added { new: n } => {
                return Plan::Reload(Fallback::Added(new[n].asset_type, new[n].id.clone()));
            }
            Change::Removed { old: o } => {
                return Plan::Reload(Fallback::Removed(old[o].asset_type, old[o].id.clone()));
            }
            Change::Changed { new: n, .. } if !handles(new[n].asset_type) => {
                return Plan::Reload(Fallback::Unhandled(new[n].asset_type, new[n].id.clone()));
            }
            Change::Changed { old: o, new: n } if o == n => in_place.push(n),
            Change::Changed { .. } => return Plan::Reload(Fallback::Moved),
        }
    }
    // Ids and resource handles follow the entries' order, so only then do
    // the compiled world's line up with the running world's.
    if !old.iter().map(|a| &a.id).eq(new.iter().map(|a| &a.id)) {
        return Plan::Reload(Fallback::Moved);
    }
    Plan::InPlace(in_place)
}

/// The expanded entries a world was built from, in asset-id order. A build
/// for a dev session leaves it in the world, and the session's reload takes it
/// from there, so what a save is diffed against is what the running world was
/// built from.
pub(crate) struct BuiltFrom(pub(crate) Vec<WorldJsonlAsset>);

/// The world file a dev session runs, and what its running world was built
/// from.
pub(super) struct WorldReload {
    path: PathBuf,
    // Entry `i` is the one the running world built the entity with asset id
    // `i` from.
    live: Option<Vec<WorldJsonlAsset>>,
}

// A save compiled in memory.
struct Compiled {
    world: World,
    assets: Vec<WorldJsonlAsset>,
    tables: Arc<BuildTables>,
}

impl WorldReload {
    pub(super) fn new(path: PathBuf) -> Self {
        Self { path, live: None }
    }

    /// Take what the running `world` was built from, when its build left it
    /// there: once at launch and again after each restart.
    pub(super) fn adopt(&mut self, world: &mut World) {
        if let Some(BuiltFrom(assets)) = world.remove_resource::<BuiltFrom>() {
            self.live = Some(assets);
        }
    }

    /// Bring the running `world` up to the file as saved. Returns the world to
    /// restart with when an edit cannot apply in place.
    pub(super) fn reload(
        &mut self,
        world: &mut World,
        mut procedural_meshes: Option<&mut ProceduralMeshSourceMap>,
    ) -> Option<Replacement> {
        let compiled = self.compile()?;
        let Some(live) = self.live.as_mut() else {
            return Some(restart(compiled, None, &Fallback::Untracked, true));
        };
        let changes = diff(live, &compiled.assets);
        let handles = |ty| applier(ty).is_some();
        let fallback = match plan(&changes, live, &compiled.assets, handles) {
            Plan::Unchanged => return None,
            Plan::Reload(fallback) => fallback,
            Plan::InPlace(changed) => {
                match apply_all(world, &compiled, live, &changed, &mut procedural_meshes) {
                    Ok(()) => {
                        tracing::info!(
                            "world reload: applied {} change(s) in place",
                            changed.len()
                        );
                        for i in changed {
                            live[i] = compiled.assets[i].clone();
                        }
                        return None;
                    }
                    Err(fallback) => fallback,
                }
            }
        };
        if touches(&changes, live, &compiled.assets, RegisteredType::Window) {
            tracing::warn!(
                "world reload: the Window changed, but the open window keeps its size, title and mode"
            );
        }
        let camera_edited = touches(&changes, live, &compiled.assets, RegisteredType::Camera3D);
        Some(restart(
            compiled,
            Some(live.clone()),
            &fallback,
            !camera_edited,
        ))
    }

    // Compile the file as saved, under name tables of its own so the running
    // world's stay the thread's. `None`, logged, when it does not compile.
    fn compile(&self) -> Option<Compiled> {
        match crate::authoring::isolated(|| crate::authoring::build_world_and_assets(&self.path)) {
            Ok(((world, assets), tables)) => Some(Compiled {
                world,
                assets,
                tables,
            }),
            Err(e) => {
                tracing::error!(
                    "world reload: could not build '{}': {e} (kept the running world)",
                    self.path.display()
                );
                None
            }
        }
    }
}

// The world to restart with from `compiled`, falling back to a rebuild of
// `previous`, the running world's entries, if it does not start. What the
// running world is built from changes only once one of them starts.
fn restart(
    compiled: Compiled,
    previous: Option<Vec<WorldJsonlAsset>>,
    fallback: &Fallback,
    keeps_camera: bool,
) -> Replacement {
    tracing::info!("world reload: {fallback}, so the world restarts");
    let mut world = compiled.world;
    world.insert_resource(BuiltFrom(compiled.assets));
    Replacement::new(world, compiled.tables, keeps_camera, previous)
}

// Apply each changed entry at `changed`, stopping at the first one refused.
fn apply_all(
    world: &mut World,
    compiled: &Compiled,
    live: &[WorldJsonlAsset],
    changed: &[usize],
    procedural_meshes: &mut Option<&mut ProceduralMeshSourceMap>,
) -> Result<(), Fallback> {
    for &i in changed {
        let new = &compiled.assets[i];
        let Some(apply) = applier(new.asset_type) else {
            return Err(Fallback::Unhandled(new.asset_type, new.id.clone()));
        };
        let mut edit = Edit {
            world: &mut *world,
            built: &compiled.world,
            id: AssetId(u32::saturating_from(i)),
            old: &live[i],
            new,
            assets: &compiled.assets,
            procedural_meshes: procedural_meshes.as_deref_mut(),
        };
        apply(&mut edit).map_err(|why| Fallback::Refused(new.asset_type, new.id.clone(), why))?;
    }
    Ok(())
}

// Whether any of `changes` is to an entry of type `ty`.
fn touches(
    changes: &[Change],
    old: &[WorldJsonlAsset],
    new: &[WorldJsonlAsset],
    ty: RegisteredType,
) -> bool {
    changes.iter().any(|change| match *change {
        Change::Added { new: n } => new[n].asset_type == ty,
        Change::Removed { old: o } => old[o].asset_type == ty,
        Change::Changed { old: o, new: n } => old[o].asset_type == ty || new[n].asset_type == ty,
    })
}

#[cfg(test)]
mod tests;
