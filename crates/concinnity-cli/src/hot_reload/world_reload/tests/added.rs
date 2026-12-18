//! Local lights, skinned meshes with their animation, and behaviors a save
//! adds to the running world.

use concinnity_engine::components::{PointLight, SkeletonPose};
use concinnity_engine::protocol::FrameTime;
use concinnity_engine::render::live_preview::lights::{LIGHT_HEADROOM, LightTableRoom};
use concinnity_engine::render::live_preview::skinned::SkinnedRoom;
use concinnity_engine::simulation::animation::skinned_mesh_map::{
    SkinnedMeshMorphNames, SkinnedMeshNameIndex, SkinnedMeshSkinIndex,
};

use super::*;

// A world like `running_with_renderer`, whose renderer reserved room for lights
// and skinned meshes and keeps the skinned set it is sent.
fn running_with_room(path: &Path) -> (World, WorldReload, SharedRecording) {
    let (mut world, reload, _) = running_with_renderer(path);
    let (calls, backend) = recording_backend();
    world.insert_resource(ActiveRenderBackend::new(ThreadBound::new(Box::new(
        backend.with_scene(),
    ))));
    world.insert_resource(LightTableRoom(LIGHT_HEADROOM));
    world.insert_resource(SkinnedRoom::reserving(Vec::new()));
    world.insert_resource(SkinnedMeshNameIndex::default());
    world.insert_resource(SkinnedMeshSkinIndex::default());
    world.insert_resource(SkinnedMeshMorphNames::default());
    (world, reload, calls)
}

fn lamp() -> serde_json::Value {
    json!(["PointLight", {"$id": "lamp", "position": [0.0, 2.0, 0.0]}])
}

#[test]
fn an_added_light_joins_the_running_world_while_there_is_room() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), prop_at(1.0)]);
    let (mut world, mut reload, _) = running_with_room(&path);

    write(&path, &[box_mesh(), lamp(), prop_at(1.0)]);
    assert!(reload.reload(&mut world, None).is_none());
    let lit = world.get_by_id::<PointLight>(live_id(&reload, "lamp"));
    assert_eq!(lit.map(|l| l.position), Some([0.0, 2.0, 0.0]));

    world.remove_resource::<LightTableRoom>();
    let second = json!(["PointLight", {"$id": "second"}]);
    write(&path, &[box_mesh(), lamp(), prop_at(1.0), second]);
    assert!(reload.reload(&mut world, None).is_some(), "no room is left");
}

fn tail() -> serde_json::Value {
    json!(["SkinnedMesh", {
        "$id": "tail",
        "material": "fur",
        "vertices": [
            {"pos": [0, 0, 0]},
            {"pos": [1, 0, 0]},
            {"pos": [0, 1, 0]}
        ],
        "indices": [0, 1, 2],
        "skeleton": [{"name": "root"}]
    }])
}

fn wag(id: &str, height: f32) -> serde_json::Value {
    json!(["Animation", {
        "$id": id,
        "target": "tail",
        "duration": 1.0,
        "tracks": [{"joint": 0, "keyframes": [{"time": 0.0, "translation": [0.0, height, 0.0]}]}]
    }])
}

// Listed against the order they apply in (the graph, its clip, the mesh the
// clip moves, then the mesh's material), and ahead of the running entries, so
// the save numbers every entry differently from the running world.
#[test]
fn a_skinned_mesh_added_with_its_animation_plays_in_place() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), prop_at(1.0)]);
    let (mut world, mut reload, calls) = running_with_room(&path);

    let graph = json!(["AnimationGraph", {
        "$id": "moves",
        "target": "tail",
        "parameters": [{"name": "pace"}],
        "states": [{"name": "idle", "blend": {
            "kind": "blend1d", "parameter": "pace", "points": [{"value": 0.0, "clip": "wag"}]
        }}]
    }]);
    let fur = json!(["Material", {"$id": "fur"}]);
    write(
        &path,
        &[
            graph,
            wag("wag", 4.0),
            tail(),
            fur,
            box_mesh(),
            prop_at(1.0),
        ],
    );
    assert!(reload.reload(&mut world, None).is_none());
    assert!(calls.lock().saw(&Call::UploadSkinned {
        vertices: 3,
        draws: 1
    }));
    assert!(world.entity_of(live_id(&reload, "tail")).is_some());

    world.insert_resource(FrameTime {
        dt: 0.1,
        ..Default::default()
    });
    world.step();
    let lifted: Vec<f32> = world
        .query::<SkeletonPose>()
        .map(|p| p.joint_matrices[0][3][1])
        .collect();
    assert_eq!(lifted, [4.0], "the graph plays the clip");
}

#[test]
fn a_clip_for_a_mesh_the_running_world_lacks_restarts_the_world() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    let fur = json!(["Material", {"$id": "fur"}]);
    write(&path, &[fur.clone(), tail(), prop_at(1.0), box_mesh()]);
    let (mut world, mut reload, _) = running_with_room(&path);
    write(
        &path,
        &[fur, tail(), prop_at(1.0), box_mesh(), wag("wag", 1.0)],
    );
    assert!(reload.reload(&mut world, None).is_some());
}

#[test]
fn an_added_behavior_runs_in_a_world_that_declared_none() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), crate_at(1.0)]);
    let (mut world, mut reload) = running_with_draws(&path);

    let state =
        json!(["Variables", {"$id": "state", "vars": [{"name": "far", "value": {"float": 9.0}}]}]);
    let shove = json!(["Behavior", {"$id": "shove", "on": "tick", "do": [
        {"set_transform": {
            "entity": {"named": "crate"},
            "position": {"vec": [{"var": "far"}, {"float": 0.0}, {"float": 0.0}]}
        }}
    ]}]);
    write(&path, &[state, shove, box_mesh(), crate_at(1.0)]);
    assert!(reload.reload(&mut world, None).is_none());
    world.step();
    assert_eq!(crate_position(&world, &reload), [9.0, 0.0, 0.0]);
}

#[test]
fn an_added_behavior_with_a_sound_restarts_a_world_that_queued_no_clips() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), prop_at(1.0)]);
    let (mut world, mut reload) = running_with_draws(&path);
    let wav = tree.path().join("bell.wav");
    std::fs::write(&wav, concinnity_testing::fixtures::wav::silence(8000, 10)).unwrap();
    let bell = json!(["AudioClip", {"$id": "bell", "source": wav.to_str().unwrap()}]);
    let ring =
        json!(["Behavior", {"$id": "ring", "on": "start", "do": [{"sound": {"clip": "bell"}}]}]);
    write(&path, &[box_mesh(), prop_at(1.0), bell, ring]);
    assert!(reload.reload(&mut world, None).is_some());
}
