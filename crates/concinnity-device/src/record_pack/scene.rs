//! A frame's object and draw-arg records in the layout the cull reads: the
//! static draws, the instances, the runtime reserve, then the skinned tail.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::lod;
use concinnity_engine::gfx::render_types::{
    GpuDrawArgs, GpuObjectData, InstancedCluster, albedo_pool_index, draw_args_flags,
    normal_pool_index, pack_skinned_record,
};
use concinnity_engine::profile::ContentKind;
use concinnity_engine::render::record_pack::{
    PackView, StaticPack, object_tile_morph, pool_object_record,
};
use concinnity_engine::render::scene_state::SceneState;
use concinnity_engine::render::shader::world_pipelines::ShaderRoutes;
use concinnity_engine::render::temporal::model_history::HistoryMode;

use super::{Packed, RecordPacker};

/// Instanced-prop clusters. Every instance folds into the GPU-driven cull
/// records, so no pass walks the instances on the CPU.
#[cfg(any(backend_dx, backend_vk, backend_webgpu, test))]
pub(crate) struct InstancedState {
    /// The declared clusters, each with its per-instance transforms.
    pub(crate) clusters: Vec<InstancedCluster>,
    // Whether any cluster declares LOD alternates. False skips the per-frame
    // per-instance LOD patch: without alternates the base slice written at init
    // is right for the world's life.
    any_lod: bool,
}

#[cfg(any(backend_dx, backend_vk, backend_webgpu, test))]
impl InstancedState {
    /// The state for `clusters`.
    pub(crate) fn new(clusters: Vec<InstancedCluster>) -> Self {
        Self {
            any_lod: lod::any_cluster_has_lod(&clusters),
            clusters,
        }
    }

    /// The clusters whose instances take a LOD slice each frame, if any do.
    pub(crate) fn lod_clusters(&self) -> Option<&[InstancedCluster]> {
        self.any_lod.then_some(self.clusters.as_slice())
    }
}

/// What a frame's records are packed from: the scene, and what the backend
/// knows of it.
pub(crate) struct RecordSource<'a> {
    /// The scene's draws and the model history their records mark.
    pub(crate) state: &'a SceneState,
    /// The packer, holding its measurements across frames.
    pub(crate) packer: &'a RecordPacker,
    /// The world shaders' variant routes.
    pub(crate) routes: ShaderRoutes,
    /// The world's textures, past which the fallbacks sit.
    pub(crate) texture_count: u32,
    /// Whether see-through glass meshes leave the opaque pass for the
    /// transparent one.
    pub(crate) mesh_glass_active: bool,
}

/// Pack the frame's object and draw-arg records, indexed by record, each
/// draw's LOD picked by distance from `cam_pos`: the static draws, the
/// runtime reserve (a freed slot disabled), the skinned tail, and the instance
/// tail's LOD slices for `lod_clusters` where given. The instance tail is
/// otherwise left as it is. Returns the static packing time and what the
/// records it wrote hand to the culls.
pub(crate) fn pack_scene_records(
    source: &RecordSource<'_>,
    records: &mut [GpuObjectData],
    args: &mut [GpuDrawArgs],
    cam_pos: [f32; 3],
    history: HistoryMode,
    lod_clusters: Option<&[InstancedCluster]>,
) -> Packed {
    let state = source.state;
    let draw = &state.draw;
    let texture_count = source.texture_count;
    let mut model_history = state.model_history.borrow_mut();
    model_history.begin(history, draw.record_count());
    let view = PackView {
        cam_pos,
        mesh_glass_active: source.mesh_glass_active,
        horizon: state.horizon_occluder.and_then(|o| o.seen_from(cam_pos)),
        routes: source.routes,
    };

    let n_static = draw
        .n_objects
        .min(draw.objects.len())
        .min(records.len())
        .min(args.len());
    let Packed { timing, mut counts } = source.packer.pack(
        StaticPack {
            objects: &draw.objects[..n_static],
            records: &mut records[..n_static],
            args: &mut args[..n_static],
            history: model_history.window(),
        },
        &view,
        &|obj| pool_object_record(obj, texture_count),
    );

    // Runtime objects (streamed chunks, spawned clones), one record each in the
    // reserved region, drawn with the static prefix. They are not cullable (NaN
    // AABB), so a resident one always draws.
    let runtime_base = draw.runtime_record_base();
    let n_resident = draw.for_each_runtime_record(|k, i, obj| {
        let (Some(rec), Some(arg)) = (
            records.get_mut(runtime_base + k),
            args.get_mut(runtime_base + k),
        ) else {
            return;
        };
        *rec = pool_object_record(obj, texture_count);
        rec.tile_morph = object_tile_morph(obj);
        // `camera_distance` falls back to the model translation for a
        // non-cullable object, so the LOD pick works off a NaN AABB.
        let (index_offset, index_count) = obj.active_lod(lod::camera_distance(obj, cam_pos));
        // A clone copies its template's material, so a see-through one leaves
        // the opaque pass the way a static one does.
        let opaque_visible =
            obj.visible && !(source.mesh_glass_active && obj.material.see_through != 0);
        let packed = GpuDrawArgs {
            index_count: u32::saturating_from(index_count),
            index_offset: u32::saturating_from(index_offset),
            base_vertex: obj.base_vertex.cast_unsigned(),
            flags: draw_args_flags(opaque_visible, obj.resident, obj.cullable())
                | source.routes.draw_bits(obj)
                | model_history.draw_flags(runtime_base + k, i),
        };
        counts.add_record(ContentKind::Static, &packed);
        *arg = packed;
    });
    // The unused reserve draws nothing: the cull skips a record whose ENABLED
    // flag is clear without reading its stale object record.
    let reserve_end = (runtime_base + draw.n_runtime).min(args.len());
    for arg in args
        .get_mut(runtime_base + n_resident..reserve_end)
        .unwrap_or_default()
    {
        *arg = bytemuck::Zeroable::zeroed();
    }

    // Skinned objects in the reserved tail: cullable by a padded bind-pose
    // AABB, drawn over the deformed buffer, so `base_vertex = 0`.
    let skinned_base = draw.skinned_record_base();
    let skinned = state.skinned.draw_objects.iter().take(draw.n_skinned);
    let skinned_records = records.get_mut(skinned_base..).unwrap_or_default();
    let skinned_args = args.get_mut(skinned_base..).unwrap_or_default();
    for (k, (obj, (rec, arg))) in skinned
        .zip(skinned_records.iter_mut().zip(skinned_args.iter_mut()))
        .enumerate()
    {
        let albedo = albedo_pool_index(obj.texture_slot, texture_count);
        let normal = normal_pool_index(obj.normal_map_slot, texture_count);
        *rec = pack_skinned_record(obj, albedo, normal);
        let (index_offset, index_count) =
            obj.active_lod(lod::skinned_camera_distance(obj, cam_pos));
        let packed = GpuDrawArgs {
            index_count: u32::saturating_from(index_count),
            index_offset: u32::saturating_from(index_offset),
            base_vertex: 0,
            flags: draw_args_flags(obj.visible, true, true)
                | model_history.skinned_flags(skinned_base + k, k),
        };
        counts.add_record(ContentKind::Skinned, &packed);
        *arg = packed;
    }

    // Each instance's active LOD slice, for clusters that declare alternates.
    if let Some(clusters) = lod_clusters {
        let instance_base = draw.n_objects;
        lod::for_each_instance_lod(clusters, cam_pos, |record, index_offset, index_count| {
            if let Some(arg) = args.get_mut(instance_base + record) {
                counts.add_instance(index_count);
                *arg = GpuDrawArgs {
                    index_count: u32::saturating_from(index_count),
                    index_offset: u32::saturating_from(index_offset),
                    base_vertex: 0,
                    flags: draw_args_flags(true, true, true),
                };
            }
        });
    }
    Packed { timing, counts }
}

#[cfg(test)]
mod tests {
    use super::super::tests::object;
    use super::*;
    use concinnity_engine::gfx::render_types::{
        DrawObject, LightUniforms, LodSlice, MaterialUniforms, SkinnedDrawObject,
    };
    use concinnity_engine::profile::{ContentCount, ContentCounts};
    use concinnity_engine::render::decal::DecalSet;
    use concinnity_engine::render::environment::volumetric_fog::SceneFog;
    use concinnity_engine::render::light::state::LightState;
    use concinnity_engine::render::material_params::MaterialParamTable;
    use concinnity_engine::render::scene_state::DrawList;

    // Stale bytes in a record, which a pack overwrites or disables.
    const STALE: GpuDrawArgs = GpuDrawArgs {
        index_count: 9,
        index_offset: 9,
        base_vertex: 9,
        flags: u32::MAX,
    };

    // A scene of `objects` and `instances` instances, with a runtime reserve.
    fn scene(objects: Vec<DrawObject>, instances: usize) -> SceneState {
        SceneState::new(
            DrawList::with_runtime_reserve(objects, instances, 2),
            [0.0; 4],
            LightState::new(LightUniforms::DEFAULT, &[], 1),
            MaterialParamTable::new(Vec::new(), 1),
            SceneFog::default(),
            DecalSet::new(0, 1),
        )
    }

    // `state`'s records packed over stale ones, with `lod_clusters`.
    fn pack(state: &SceneState, lod_clusters: Option<&[InstancedCluster]>) -> Vec<GpuDrawArgs> {
        pack_with(state, lod_clusters, false)
    }

    // What packing `state`'s records hands to the culls.
    fn counts(state: &SceneState, lod_clusters: Option<&[InstancedCluster]>) -> ContentCounts {
        pack_counted(state, lod_clusters, false).1
    }

    // As `pack`, with see-through glass drawn apart where `mesh_glass_active`.
    fn pack_with(
        state: &SceneState,
        lod_clusters: Option<&[InstancedCluster]>,
        mesh_glass_active: bool,
    ) -> Vec<GpuDrawArgs> {
        pack_counted(state, lod_clusters, mesh_glass_active).0
    }

    // As `pack_with`, with the counts the pack returned.
    fn pack_counted(
        state: &SceneState,
        lod_clusters: Option<&[InstancedCluster]>,
        mesh_glass_active: bool,
    ) -> (Vec<GpuDrawArgs>, ContentCounts) {
        let n = state.draw.record_count();
        let mut records = vec![bytemuck::Zeroable::zeroed(); n];
        let mut args = vec![STALE; n];
        let packer = RecordPacker::default();
        let source = RecordSource {
            state,
            packer: &packer,
            routes: ShaderRoutes::default(),
            texture_count: 8,
            mesh_glass_active,
        };
        let packed = pack_scene_records(
            &source,
            &mut records,
            &mut args,
            [0.0; 3],
            HistoryMode::Track,
            lod_clusters,
        );
        (args, packed.counts)
    }

    // One instance at the origin of a cluster with a LOD alternate.
    fn lod_cluster() -> InstancedCluster {
        InstancedCluster {
            vertex_offset: 0,
            vertex_count: 3,
            index_offset: 900,
            index_count: 3,
            texture_slot: 0,
            normal_map_slot: 0,
            material: MaterialUniforms::DEFAULT,
            cluster_bb_min: [-1.0; 3],
            cluster_bb_max: [1.0; 3],
            local_bb_min: [-1.0; 3],
            local_bb_max: [1.0; 3],
            cull_distance: 0.0,
            instances: vec![concinnity_engine::transform::IDENTITY],
            lod_alternates: vec![LodSlice {
                index_offset: 903,
                index_count: 1,
                switch_distance: 100.0,
            }],
        }
    }

    // The static draws pack in place, a resident runtime object takes the
    // reserve's first slot enabled, the rest of the reserve is disabled
    // however stale its bytes were, and a skinned object draws from the start
    // of the deformed buffer past the reserve.
    #[test]
    fn a_frame_packs_every_region_and_disables_the_unused_reserve() {
        let mut state = scene(vec![object(1), object(2)], 0);
        let mut runtime = object(3);
        runtime.index_count = 6;
        runtime.visible = true;
        state.draw.objects.push(runtime);
        state.skinned.draw_objects.push(SkinnedDrawObject {
            vertex_base: 0,
            vertex_count: 10,
            index_offset: 0,
            index_count: 30,
            model: concinnity_engine::transform::IDENTITY,
            texture_slot: 5,
            normal_map_slot: 2,
            material: MaterialUniforms::DEFAULT,
            visible: true,
            joint_count: 4,
            local_bb_min: [-1.0; 3],
            local_bb_max: [1.0; 3],
            lod_alternates: Vec::new(),
        });
        state.draw.n_skinned = 1;
        let args = pack(&state, None);
        assert_eq!((args[0].index_count, args[1].index_count), (3, 3));
        let base = state.draw.runtime_record_base();
        assert_eq!(args[base].index_count, 6);
        assert_ne!(args[base].flags, 0, "a resident runtime object is enabled");
        let skinned = state.draw.skinned_record_base();
        for arg in &args[base + 1..skinned] {
            assert_eq!((arg.index_count, arg.flags), (0, 0));
        }
        assert_eq!(args[skinned].base_vertex, 0);
        assert_ne!(args[skinned].flags, 0);
        // The enabled records are counted by kind, the disabled reserve not.
        let counts = counts(&state, None);
        let at = |kind: ContentKind| (counts.main[kind as usize], counts.shadow[kind as usize]);
        let both = |draws, triangles| {
            let count = ContentCount::new(draws, triangles);
            (count, count)
        };
        assert_eq!(at(ContentKind::Static), both(3, 4));
        assert_eq!(at(ContentKind::Skinned), both(1, 10));
    }

    // A see-through runtime clone leaves the opaque pass while see-through
    // glass draws in the transparent one, and stays in it otherwise.
    #[test]
    fn a_see_through_clone_leaves_the_opaque_pass_with_glass_on() {
        let mut state = scene(vec![object(1)], 0);
        let mut glass = object(2);
        glass.visible = true;
        glass.material.see_through = 1;
        state.draw.objects.push(glass);
        let base = state.draw.runtime_record_base();
        let with_glass = pack_with(&state, None, true)[base].flags;
        let without = pack_with(&state, None, false)[base].flags;
        assert_eq!(with_glass & draw_args_flags(true, true, false), 0);
        assert_ne!(without & draw_args_flags(true, true, false), 0);
    }

    // The instance tail takes its LOD slices only when the clusters are given;
    // otherwise it keeps what it held.
    #[test]
    fn instance_lods_are_written_only_for_the_clusters_given() {
        let state = scene(vec![object(1)], 1);
        let clusters = [lod_cluster()];
        let patched = pack(&state, Some(&clusters));
        assert_eq!((patched[1].index_offset, patched[1].index_count), (900, 3));
        let kept = pack(&state, None);
        assert_eq!(kept[1].index_offset, STALE.index_offset);
        // An instance is counted only where its LOD slice is written.
        let instanced = |c: ContentCounts| c.main[ContentKind::Instanced as usize];
        assert_eq!(
            instanced(counts(&state, Some(&clusters))),
            ContentCount::new(1, 1)
        );
        assert_eq!(instanced(counts(&state, None)), ContentCount::default());
    }

    #[test]
    fn only_clusters_with_alternates_take_lod_slices() {
        let mut plain = lod_cluster();
        plain.lod_alternates.clear();
        assert!(InstancedState::new(vec![plain]).lod_clusters().is_none());
        assert!(
            InstancedState::new(vec![lod_cluster()])
                .lod_clusters()
                .is_some()
        );
    }
}
