use alloc::vec;

use super::*;
use crate::components::{CharacterCapsule, SkeletonPose, SkinnedMesh};
use crate::ecs::asset_id::AssetId;
use crate::ecs::{MaterialHandle, SkinnedMeshHandle};
use crate::gfx::mesh_payload::MorphDelta;
use crate::gfx::render_types::SkinnedIndex;
use crate::render::backend::recording::{Call, RecordingBackend};
use crate::render::live_preview::test_support::Fixture;
use crate::test_support::skinned_vertex as vertex;

const MOVED: [[f32; 4]; 4] = [[3.0; 4]; 4];

fn geometry(handle: u32, max_instances: u32) -> SkinnedGeometry {
    SkinnedGeometry {
        handle: SkinnedMeshHandle::new(handle),
        name_id: AssetId(100 + handle),
        mesh: SkinnedMesh {
            max_instances,
            skin_index: handle,
            ..Default::default()
        },
        vertices: vec![vertex([0.0; 3]); 3],
        indices: vec![0, 1, 2],
        joint_defs: vec![crate::components::SkeletonJoint::default()],
        morphs: PayloadMorphs::default(),
        lod_alternates: vec![(5.0, vec![0, 1, 2])],
    }
}

fn morphs(vertices: usize) -> PayloadMorphs {
    let delta = MorphDelta {
        position: [0.0, 1.0, 0.0],
        normal: [0.0; 3],
    };
    PayloadMorphs::from_dense(vec!["raise".into()], vertices, &vec![delta; vertices]).unwrap()
}

// A world that loaded no skinned mesh, and a renderer with a scene.
fn empty() -> (Fixture, RecordingBackend) {
    let mut world = World::new();
    world.insert_resource(SkinnedRoom::reserving(Vec::new()));
    world.insert_resource(SkinnedMeshNameIndex::default());
    world.insert_resource(SkinnedMeshSkinIndex::default());
    world.insert_resource(SkinnedMeshMorphNames::default());
    let fx = Fixture::new(world);
    let backend = RecordingBackend::transplant(Arc::clone(&fx.calls), None).with_scene();
    (fx, backend)
}

fn add(fx: &mut Fixture, backend: &mut RecordingBackend, mesh: &SkinnedGeometry) {
    let mut prepared = prepare(&fx.world, mesh).expect("there is room");
    prepared.append(backend).expect("the backend takes it");
    prepared.admit(&mut fx.world, mesh);
}

#[test]
fn an_added_mesh_lands_past_the_running_ones_and_keeps_their_poses() {
    let (mut fx, mut backend) = empty();
    add(&mut fx, &mut backend, &geometry(0, 0));
    let scene = backend.scene_mut().unwrap();
    scene.skinned.update_pose(SkinnedIndex(0), &[MOVED]);

    add(&mut fx, &mut backend, &geometry(1, 1));
    let (_, indices) = crate::render::backend::GeometryBuffers::read_skinned_geometry(&mut backend)
        .expect("uploaded");
    let skinned = &backend.scene().unwrap().skinned;
    assert_eq!(skinned.joint_matrices[0], [MOVED], "the running pose stays");
    let layout: Vec<_> = skinned
        .draw_objects
        .iter()
        .map(|o| {
            (
                o.vertex_base,
                o.index_offset,
                o.lod_alternates[0].index_offset,
                o.visible,
            )
        })
        .collect();
    assert_eq!(
        layout,
        [(0, 0, 3, true), (3, 6, 9, true), (6, 12, 15, false)]
    );
    assert_eq!(indices[6..9], [3, 4, 5], "rebased onto its own vertices");

    let mut poses: Vec<_> = fx
        .world
        .query::<SkeletonPose>()
        .map(|p| (p.mesh_id.0, p.skinned_index))
        .collect();
    poses.sort_unstable();
    assert_eq!(poses, [(0, SkinnedIndex(0)), (1, SkinnedIndex(1))]);
    let names = fx.world.resource::<SkinnedMeshNameIndex>().unwrap();
    assert_eq!(names.get(AssetId(101)), Some(SkinnedMeshHandle::new(1)));
    assert_eq!(
        fx.world.resource::<SkinnedMeshSkinIndex>().unwrap().0,
        [0, 1]
    );
    let copy = ActiveRenderQueues::with(fx.world.context().resources, |queues| {
        queues.slots.claim_skinned(SkinnedIndex(1))
    });
    assert_eq!(copy.flatten(), Some(SkinnedIndex(2)), "its copy can spawn");
}

// A later edit to its file writes the region the mesh holds in the shared
// buffers, past the running meshes.
#[test]
fn an_added_mesh_from_a_file_is_tracked_at_its_own_region() {
    let (mut fx, mut backend) = empty();
    add(&mut fx, &mut backend, &geometry(0, 1));
    let mut filed = geometry(1, 0);
    filed.mesh.source = "tail.glb".into();
    let mut prepared = prepare(&fx.world, &filed).expect("there is room");
    prepared.append(&mut backend).expect("the backend takes it");
    let map = crate::render::world_load::source_maps::skinned_mesh_source_map(
        core::slice::from_ref(&filed),
        prepared.assembly(),
    );
    let tracked: Vec<_> = map
        .entries
        .iter()
        .map(|e| (e.source.as_str(), e.skinned_index, e.vertex_base))
        .collect();
    assert_eq!(tracked, [("tail.glb", SkinnedIndex(2), 6)]);
}

#[test]
fn running_morph_targets_go_up_again_unless_a_reload_resized_their_mesh() {
    for (resized, uploads) in [(false, 2), (true, 1)] {
        let (mut fx, mut backend) = empty();
        let mut morphed = geometry(0, 0);
        morphed.morphs = morphs(3);
        add(&mut fx, &mut backend, &morphed);
        if resized {
            backend.scene_mut().unwrap().skinned.draw_objects[0].vertex_count = 2;
        }
        add(&mut fx, &mut backend, &geometry(1, 0));
        let calls = &fx.calls.lock().calls;
        let seen = calls
            .iter()
            .filter(|c| matches!(c, Call::UploadSkinnedMorphs))
            .count();
        assert_eq!(seen, uploads, "resized: {resized}");
    }
}

#[test]
fn a_mesh_the_running_world_cannot_take_is_refused_untouched() {
    let (mut fx, _) = empty();
    let refused = |fx: &Fixture, mesh: &SkinnedGeometry| prepare(&fx.world, mesh).err();
    let reserve = u32::try_from(SKINNED_HEADROOM).unwrap();
    assert_eq!(refused(&fx, &geometry(0, reserve - 1)), None);
    assert_eq!(
        refused(&fx, &geometry(0, reserve)),
        Some(AddError::NoRoom),
        "the mesh takes a slot beside its copies"
    );
    assert_eq!(refused(&fx, &geometry(1, 0)), Some(AddError::HandleTaken));

    let mut hollow = geometry(0, 0);
    hollow.indices.clear();
    assert_eq!(refused(&fx, &hollow), Some(AddError::Empty));
    let mut rigged = geometry(0, 0);
    rigged.mesh.capsule = Some(CharacterCapsule {
        half_height: 0.9,
        radius: 0.3,
    });
    assert_eq!(refused(&fx, &rigged), Some(AddError::Capsule));
    let mut painted = geometry(0, 0);
    painted.mesh.material = Some(MaterialHandle::new(7));
    assert!(matches!(
        refused(&fx, &painted),
        Some(AddError::Material(_))
    ));

    fx.world.remove_resource::<SkinnedRoom>();
    assert_eq!(refused(&fx, &geometry(0, 0)), Some(AddError::NoRenderer));
    assert_eq!(fx.world.query::<SkeletonPose>().count(), 0);
}
