//! Pushing a decoded asset batch through the backend, one asset kind at a
//! time. Each applier counts what reloaded and what the backend refused; a
//! refusal is logged and the asset keeps its old payload.

use concinnity_engine::gfx::render_types::{self, DrawIndex, TextureSlot};
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::backend::{
    DrawGeometryUpdate, GeometryRebuild, RenderBackend, SkinnedDrawGeometryUpdate, TextureUploads,
};
use concinnity_engine::simulation::animation::skeleton::Skeleton;

use super::decode::apply_skinned_layouts_to_entries;
use super::state::{
    AssetHotReloadState, DecodedColorLut, DecodedMesh, DecodedSkinnedMesh, DecodedTexture,
    PendingSkeletonUpdate,
};

/// What one batch reloaded and what failed.
pub(super) struct Tally {
    pub(super) reloaded: usize,
    pub(super) failed: usize,
}

impl Tally {
    pub(super) fn new(decode_failures: usize) -> Self {
        Self {
            reloaded: 0,
            failed: decode_failures,
        }
    }

    // Count `count` assets as reloaded on success; on failure log `what` with
    // the error and count them as failed.
    fn record(&mut self, count: usize, result: RenderResult<()>, what: impl FnOnce() -> String) {
        match result {
            Ok(()) => self.reloaded += count,
            Err(e) => {
                tracing::error!("asset hot-reload: {}: {e}", what());
                self.failed += count;
            }
        }
    }
}

pub(super) fn textures(
    backend: &mut dyn TextureUploads,
    textures: &[DecodedTexture],
    tally: &mut Tally,
) {
    for tex in textures {
        let result = backend.update_texture_slot(TextureSlot::from_usize(tex.slot), &tex.image);
        tally.record(1, result, || {
            format!(
                "backend rejected slot {} update for '{}'",
                tex.slot, tex.source
            )
        });
    }
}

pub(super) fn color_lut(
    backend: &mut dyn TextureUploads,
    lut: &DecodedColorLut,
    tally: &mut Tally,
) {
    let result = backend.update_color_lut(lut.size, &lut.data);
    tally.record(1, result, || {
        format!("backend rejected ColorLut update for '{}'", lut.source)
    });
}

/// The draw slots showing one mesh, and what to call it in the log.
pub(super) struct MeshSlots<'a> {
    pub(super) name: String,
    pub(super) draws: &'a [DrawIndex],
}

// Whether `mesh` no longer fits the slots it draws into, base geometry or any
// LOD, so its draws need the shared buffers rebuilt.
fn mesh_size_changed(
    backend: &dyn GeometryRebuild,
    draws: &[DrawIndex],
    mesh: &DecodedMesh,
) -> bool {
    draws.iter().any(|&draw_idx| {
        let base_changed = backend
            .draw_geometry_size(draw_idx)
            .is_some_and(|(v, i)| v != mesh.vertices.len() || i != mesh.indices.len());
        let lod_changed = backend
            .draw_lod_index_counts(draw_idx)
            .is_some_and(|counts| {
                counts.len() != mesh.lod_alternates.len()
                    || counts
                        .iter()
                        .zip(mesh.lod_alternates.iter())
                        .any(|(c, (_, idx))| *c != idx.len())
            });
        base_changed || lod_changed
    })
}

/// Static meshes: rewritten in place per draw slot while their sizes still
/// fit; the ones that no longer fit are rebuilt together in one pass.
/// `slots_of` looks an `entry_idx` up in the meshes' source map. Returns the
/// `entry_idx` of every mesh now drawing its new geometry.
pub(super) fn static_meshes<'a>(
    backend: &mut dyn GeometryRebuild,
    meshes: &[DecodedMesh],
    slots_of: impl Fn(usize) -> Option<MeshSlots<'a>>,
    tally: &mut Tally,
) -> Vec<usize> {
    let mut applied = Vec::new();
    let mut rebuild: Vec<DrawGeometryUpdate> = Vec::new();
    let mut rebuild_entries = Vec::new();
    for mesh in meshes {
        let Some(slots) = slots_of(mesh.entry_idx) else {
            tracing::warn!(
                "asset hot-reload: decoded mesh entry_idx {} out of range (source \
                 map mutated mid-pass?); skipping",
                mesh.entry_idx
            );
            tally.failed += 1;
            continue;
        };
        if mesh_size_changed(backend, slots.draws, mesh) {
            rebuild_entries.push(mesh.entry_idx);
            rebuild.extend(slots.draws.iter().map(|&draw_idx| DrawGeometryUpdate {
                draw_idx,
                vertices: mesh.vertices.clone(),
                indices: mesh.indices.clone(),
                lod_alternates: mesh.lod_alternates.clone(),
            }));
            continue;
        }
        let mut slot_failures = 0usize;
        for &draw_idx in slots.draws {
            if let Err(e) = backend.update_mesh_geometry(
                draw_idx,
                &mesh.vertices,
                &mesh.indices,
                &mesh.lod_alternates,
            ) {
                tracing::error!(
                    "asset hot-reload: backend rejected mesh update for draw {} ({}): {}",
                    draw_idx,
                    slots.name,
                    e
                );
                slot_failures += 1;
            }
        }
        if slot_failures == 0 {
            tally.reloaded += 1;
            applied.push(mesh.entry_idx);
        } else {
            tally.failed += 1;
        }
    }
    if rebuild.is_empty() {
        return applied;
    }
    let count = rebuild_entries.len();
    tracing::info!(
        "asset hot-reload: {count} mesh(es) had size changes; rebuilding shared \
         static-geometry buffers ({} draw slot(s) affected)",
        rebuild.len()
    );
    let result = backend.rebuild_static_geometry(rebuild);
    if result.is_ok() {
        applied.extend(rebuild_entries);
    }
    tally.record(count, result, || {
        format!("rebuild_static_geometry failed ({count} mesh(es) kept their old geometry)")
    });
    applied
}

// What the skinned pass found to do beyond in-place rewrites.
#[derive(Default)]
struct SkinnedPlan<'a> {
    rebuild: Vec<SkinnedDrawGeometryUpdate>,
    rebuild_entries: Vec<usize>,
    // Meshes whose joints changed, applied once the rebuild has settled.
    skeletons: Vec<&'a DecodedSkinnedMesh>,
}

// Skinned meshes: the same in-place or rebuild split as static meshes, plus
// joint changes, which queue a `SkeletonPose` refresh and, when the count
// changed, resize the slot's joint buffers. Geometry and joints change
// independently, so either or both may fire for one entry.
pub(super) fn skinned_meshes(
    state: &mut AssetHotReloadState,
    backend: &mut dyn RenderBackend,
    meshes: &[DecodedSkinnedMesh],
    tally: &mut Tally,
) {
    let mut plan = SkinnedPlan::default();
    for mesh in meshes {
        rewrite_skinned(state, backend, mesh, &mut plan, tally);
    }
    rebuild_skinned(state, backend, &mut plan, tally);
    refresh_skeletons(state, backend, &plan.skeletons, tally);
}

// Rewrite one decoded skinned mesh in place, or plan its rebuild, and plan its
// joint change.
fn rewrite_skinned<'a>(
    state: &AssetHotReloadState,
    backend: &mut dyn RenderBackend,
    mesh: &'a DecodedSkinnedMesh,
    plan: &mut SkinnedPlan<'a>,
    tally: &mut Tally,
) {
    let Some(entry) = state.skinned_meshes.entries.get(mesh.entry_idx) else {
        tracing::warn!(
            "asset hot-reload: decoded SkinnedMesh entry_idx {} out of range; skipping",
            mesh.entry_idx
        );
        tally.failed += 1;
        return;
    };
    let joints_changed = mesh.skeleton != entry.joints;
    if mesh.vertices.len() != entry.vertex_count || mesh.indices.len() != entry.index_count {
        plan.rebuild_entries.push(mesh.entry_idx);
        plan.rebuild.push(SkinnedDrawGeometryUpdate {
            skinned_index: entry.skinned_index,
            vertices: mesh.vertices.clone(),
            indices: mesh.indices.clone(),
        });
        if joints_changed {
            plan.skeletons.push(mesh);
        }
        return;
    }
    let result = backend.update_skinned_mesh_geometry(
        entry.skinned_index,
        entry.vertex_base,
        &mesh.vertices,
        &mesh.indices,
    );
    if joints_changed && result.is_ok() {
        plan.skeletons.push(mesh);
    }
    tally.record(1, result, || {
        format!(
            "backend rejected SkinnedMesh update for skinned slot {} (source '{}')",
            entry.skinned_index, entry.source
        )
    });
}

// Rebuild the planned skinned entries in one pass. On success every entry's
// layout is refreshed, since the rebuild repacks from scratch; on failure the
// joint changes of those entries are dropped, so no skeleton runs ahead of the
// geometry it poses.
fn rebuild_skinned(
    state: &mut AssetHotReloadState,
    backend: &mut dyn RenderBackend,
    plan: &mut SkinnedPlan<'_>,
    tally: &mut Tally,
) {
    if plan.rebuild.is_empty() {
        return;
    }
    tracing::info!(
        "asset hot-reload: {} SkinnedMesh entry/entries had size changes; \
         rebuilding shared skinned vertex / index buffers",
        plan.rebuild.len()
    );
    let count = plan.rebuild_entries.len();
    match backend.rebuild_skinned_geometry(std::mem::take(&mut plan.rebuild)) {
        Ok(layouts) => {
            apply_skinned_layouts_to_entries(&mut state.skinned_meshes.entries, &layouts);
            tally.reloaded += count;
        }
        Err(e) => {
            tracing::error!(
                "asset hot-reload: rebuild_skinned_geometry failed: {} \
                 ({} SkinnedMesh entry/entries kept their old geometry)",
                e,
                count
            );
            tally.failed += count;
            let failed = &plan.rebuild_entries;
            plan.skeletons.retain(|m| !failed.contains(&m.entry_idx));
        }
    }
}

// Give each slot whose joints changed its new skeleton, resizing its joint
// buffers first when the count differs. A slot the backend refuses to resize
// keeps its old skeleton, so the pose stays in step with the buffers.
fn refresh_skeletons(
    state: &mut AssetHotReloadState,
    backend: &mut dyn RenderBackend,
    meshes: &[&DecodedSkinnedMesh],
    tally: &mut Tally,
) {
    for mesh in meshes {
        let Some(entry) = state.skinned_meshes.entries.get_mut(mesh.entry_idx) else {
            continue;
        };
        let new_count = mesh.skeleton.len().min(render_types::MAX_JOINTS);
        if new_count != entry.joint_count {
            if let Err(e) = backend.update_skinned_skeleton(entry.skinned_index, new_count) {
                tracing::error!(
                    "asset hot-reload: backend rejected joint-count update for skinned slot {} \
                     (source '{}'): {} (joint_count stays at {})",
                    entry.skinned_index,
                    entry.source,
                    e,
                    entry.joint_count
                );
                tally.failed += 1;
                continue;
            }
            entry.joint_count = new_count;
        }
        tracing::info!(
            "asset hot-reload: SkinnedMesh '{}' joints changed ({new_count} joint(s)), \
             refreshing SkeletonPose",
            entry.source
        );
        entry.joints.clone_from(&mesh.skeleton);
        state.pending_skeleton_updates.push(PendingSkeletonUpdate {
            skinned_index: entry.skinned_index,
            new_skeleton: Skeleton::from_joint_defs(&mesh.skeleton),
        });
    }
}
