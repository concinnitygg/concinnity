//! A world-file save, brought to the running world. The save compiles in
//! memory, and a failure keeps the running world. Each edited, added or removed
//! entry goes to the applier for its type; a change no applier can take
//! restarts the world from the compile instead.
//!
//! The compile numbers its asset ids by position, so after an addition or a
//! removal they no longer match the running world's. Each entry keeps the id
//! the running world gave it, an added one is given a new one, and the running
//! thread's name table is rewritten to match.

use std::collections::HashSet;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::WorldJsonlAsset;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::ecs::World;
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_host::thread::asset_id::{self, BuildTables};

use super::appliers::{Addition, Edit, LiveIds, Removal, Sources, adder, applier, remover};
use super::handle_order::{added_ahead, is_resource};
use super::world_diff::{Change, changes, keeps_order, pair};
use crate::run::Replacement;

/// What a save asks of the running world.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Plan {
    /// Nothing the running world was built from changed.
    Unchanged,
    /// Apply each change in place.
    InPlace(Vec<Change>),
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
    // An added resource takes the handle a loaded one of its kind had.
    AddedAhead(RegisteredType, String),
    // Entries moved, so the two worlds' resource handles may not line up.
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
            Self::AddedAhead(ty, id) => write!(
                f,
                "{} '{id}' was added ahead of a loaded one of its kind",
                ty.as_str()
            ),
            Self::Moved => f.write_str("entries moved"),
            Self::Untracked => f.write_str("the running world's entries are unknown"),
        }
    }
}

/// Decide what the changes between `old` and `new` ask of the running world,
/// given which old entry each new one continues: a change no applier takes, or
/// entries that changed order, restarts it.
pub(super) fn plan(
    changes: &[Change],
    pairs: &[Option<usize>],
    old: &[WorldJsonlAsset],
    new: &[WorldJsonlAsset],
    takes: impl Fn(RegisteredType, &Change) -> bool,
) -> Plan {
    if changes.is_empty() {
        return Plan::Unchanged;
    }
    for change in changes {
        let (ty, id) = match *change {
            Change::Removed { old: o } => (old[o].asset_type, &old[o].id),
            Change::Added { new: n } | Change::Changed { new: n, .. } => {
                (new[n].asset_type, &new[n].id)
            }
        };
        if !takes(ty, change) {
            let id = id.clone();
            return Plan::Reload(match change {
                Change::Added { .. } => Fallback::Added(ty, id),
                Change::Removed { .. } => Fallback::Removed(ty, id),
                Change::Changed { .. } => Fallback::Unhandled(ty, id),
            });
        }
    }
    // Resource handles follow the entries' order, so only then do the
    // compiled world's line up with the running world's.
    if !keeps_order(pairs) {
        return Plan::Reload(Fallback::Moved);
    }
    if let Some(n) = added_ahead(new, pairs) {
        return Plan::Reload(Fallback::AddedAhead(new[n].asset_type, new[n].id.clone()));
    }
    Plan::InPlace(changes.to_vec())
}

// Whether an applier takes `change` to an entry of type `ty`.
fn takes(ty: RegisteredType, change: &Change) -> bool {
    match change {
        Change::Added { .. } => adder(ty).is_some(),
        Change::Removed { .. } => remover(ty).is_some(),
        Change::Changed { .. } => applier(ty).is_some(),
    }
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
    live: Option<Live>,
    // Whether a save renamed the running world's entries since last asked.
    renamed: bool,
}

// The entries the running world was built from, in file order, with the asset
// id the running world knows each by.
#[derive(Debug)]
struct Live {
    assets: Vec<WorldJsonlAsset>,
    ids: Vec<AssetId>,
}

impl Live {
    // Whether each entry's name finds its running id.
    fn named(&self) -> bool {
        self.ids
            .iter()
            .zip(&self.assets)
            .all(|(&id, asset)| id.is_minted() || asset_id::lookup(&asset.id) == Some(id))
    }

    // A world fresh from a build, whose ids are the entries' positions.
    fn built(assets: Vec<WorldJsonlAsset>) -> Self {
        let ids = (0..assets.len())
            .map(|i| AssetId(u32::saturating_from(i)))
            .collect();
        Self { assets, ids }
    }
}

// A save compiled in memory.
struct Compiled {
    world: World,
    assets: Vec<WorldJsonlAsset>,
    tables: Arc<BuildTables>,
}

impl WorldReload {
    pub(super) fn new(path: PathBuf) -> Self {
        Self {
            path,
            live: None,
            renamed: false,
        }
    }

    /// Whether a save has renamed the running world's entries since the last
    /// call, so a cached copy of the name table is stale.
    pub(super) fn take_renamed(&mut self) -> bool {
        std::mem::take(&mut self.renamed)
    }

    /// Take what the running `world` was built from, when its build left it
    /// there: once at launch and again after each restart.
    pub(super) fn adopt(&mut self, world: &mut World) {
        if let Some(BuiltFrom(assets)) = world.remove_resource::<BuiltFrom>() {
            self.live = Some(Live::built(assets));
        }
    }

    /// Bring the running `world` up to the file as saved. Returns the world to
    /// restart with when a change cannot apply in place.
    pub(super) fn reload(
        &mut self,
        world: &mut World,
        mut sources: Option<Sources<'_>>,
    ) -> Option<Replacement> {
        let mut compiled = self.compile()?;
        let Some(live) = self.live.as_mut() else {
            return Some(restart(compiled, None, &Fallback::Untracked, true));
        };
        let pairs = pair(&live.assets, &compiled.assets);
        let changes = changes(&live.assets, &compiled.assets, &pairs);
        let fallback = match plan(&changes, &pairs, &live.assets, &compiled.assets, takes) {
            Plan::Unchanged => return None,
            Plan::Reload(fallback) => fallback,
            Plan::InPlace(changes) => {
                let ids = live_ids(&pairs, &live.ids, first_unnamed(&live.ids));
                match apply_all(world, &mut compiled, live, &ids, &changes, &mut sources) {
                    Ok(()) => {
                        tracing::info!(
                            "world reload: applied {} change(s) in place",
                            changes.len()
                        );
                        let next = Live {
                            assets: compiled.assets,
                            ids,
                        };
                        if !next.named() {
                            rename(&live.ids, &next);
                            self.renamed = true;
                        }
                        *live = next;
                        return None;
                    }
                    Err(fallback) => fallback,
                }
            }
        };
        if touches(
            &changes,
            &live.assets,
            &compiled.assets,
            RegisteredType::Window,
        ) {
            tracing::warn!(
                "world reload: the Window changed, but the open window keeps its size, title and mode"
            );
        }
        let camera_edited = touches(
            &changes,
            &live.assets,
            &compiled.assets,
            RegisteredType::Camera3D,
        );
        Some(restart(
            compiled,
            Some(live.assets.clone()),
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

// The running world's id for each saved entry: the one the entry it continues
// has, else the next of the ids from `first_fresh` on.
fn live_ids(pairs: &[Option<usize>], old_ids: &[AssetId], first_fresh: u32) -> Vec<AssetId> {
    let mut fresh = first_fresh;
    let mut next_fresh = || {
        let id = AssetId(fresh);
        fresh = fresh.saturating_add(1);
        id
    };
    pairs
        .iter()
        .map(|pair| pair.map_or_else(&mut next_fresh, |o| old_ids[o]))
        .collect()
}

// The first id past every name the running thread's table holds and every
// entry's id, so a new one names nothing yet.
fn first_unnamed(ids: &[AssetId]) -> u32 {
    let past_entries = ids
        .iter()
        .filter(|id| !id.is_minted())
        .map(|id| id.0.saturating_add(1))
        .max()
        .unwrap_or(0);
    u32::saturating_from(asset_id::name_table().len()).max(past_entries)
}

// Rewrite the running thread's name table for the entries in `live`, whose
// ids were `old_ids`: each entry's name now finds its running id. Names that
// were never an entry's (an instance a tool spawned) keep theirs.
fn rename(old_ids: &[AssetId], live: &Live) {
    let old_ids: HashSet<AssetId> = old_ids.iter().copied().collect();
    let mut pairs: Vec<(u32, String)> = asset_id::name_table()
        .into_iter()
        .enumerate()
        .map(|(id, name)| (u32::saturating_from(id), name))
        .filter(|(id, name)| !name.is_empty() && !old_ids.contains(&AssetId(*id)))
        .collect();
    pairs.extend(
        live.ids
            .iter()
            .zip(&live.assets)
            .filter(|(id, _)| !id.is_minted())
            .map(|(id, asset)| (id.0, asset.id.clone())),
    );
    asset_id::current_tables().assign_names(&pairs);
}

// When a change applies among the others in its save: removals, then each
// addition after what it may refer to. A material samples textures, a skinned
// mesh draws a material, a clip animates a skinned mesh, a graph plays clips,
// and anything else may draw any resource.
fn rank(change: &Change, assets: &[WorldJsonlAsset]) -> u8 {
    match *change {
        Change::Removed { .. } => 0,
        Change::Changed { .. } => 4,
        Change::Added { new: n } => match assets[n].asset_type {
            RegisteredType::Texture => 1,
            RegisteredType::SkinnedMesh => 3,
            RegisteredType::AnimationGraph => 5,
            _ if is_resource(&assets[n]) => 2,
            _ => 4,
        },
    }
}

// Apply each change in order of rank, stopping at the first one refused. `ids`
// is the running world's id for each saved entry.
fn apply_all(
    world: &mut World,
    compiled: &mut Compiled,
    live: &Live,
    ids: &[AssetId],
    changes: &[Change],
    sources: &mut Option<Sources<'_>>,
) -> Result<(), Fallback> {
    // The saved entries' ids in the compiled world are their positions.
    let built_id = |n: usize| AssetId(u32::saturating_from(n));
    let live_ids = LiveIds(ids);
    let mut queued_draws = 0;
    let mut ordered: Vec<&Change> = changes.iter().collect();
    ordered.sort_by_key(|change| rank(change, &compiled.assets));
    for change in ordered {
        match *change {
            Change::Removed { old: o } => {
                let old = &live.assets[o];
                let remove = remover(old.asset_type)
                    .ok_or_else(|| Fallback::Removed(old.asset_type, old.id.clone()))?;
                let mut removal = Removal {
                    world: &mut *world,
                    live_id: live.ids[o],
                    old,
                    assets: &compiled.assets,
                    sources: sources.as_mut().map(Sources::reborrow),
                };
                remove(&mut removal).map_err(|why| refused(old, why))?;
            }
            Change::Added { new: n } => {
                let new = &compiled.assets[n];
                let add = adder(new.asset_type)
                    .ok_or_else(|| Fallback::Added(new.asset_type, new.id.clone()))?;
                let mut addition = Addition {
                    world: &mut *world,
                    built: &mut compiled.world,
                    built_id: built_id(n),
                    live_id: ids[n],
                    live_ids,
                    assets: &compiled.assets,
                    sources: sources.as_mut().map(Sources::reborrow),
                    queued_draws: &mut queued_draws,
                };
                add(&mut addition).map_err(|why| refused(new, why))?;
            }
            Change::Changed { old: o, new: n } => {
                let new = &compiled.assets[n];
                let apply = applier(new.asset_type)
                    .ok_or_else(|| Fallback::Unhandled(new.asset_type, new.id.clone()))?;
                let mut edit = Edit {
                    world: &mut *world,
                    built: &compiled.world,
                    built_id: built_id(n),
                    live_id: live.ids[o],
                    live_ids,
                    old: &live.assets[o],
                    new,
                    assets: &compiled.assets,
                    sources: sources.as_mut().map(Sources::reborrow),
                };
                apply(&mut edit).map_err(|why| refused(new, why))?;
            }
        }
    }
    Ok(())
}

fn refused(asset: &WorldJsonlAsset, why: String) -> Fallback {
    Fallback::Refused(asset.asset_type, asset.id.clone(), why)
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
