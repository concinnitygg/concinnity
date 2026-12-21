use std::path::Path;

use concinnity_engine::components::{
    ModelRenderer, PropInstance, RenderHandle, Story, StoryReload, Transform,
};
use concinnity_engine::ecs::{EventCursor, Ref};
use concinnity_engine::gfx::render_types::DrawIndex;
use concinnity_engine::launch::LaunchRequest;
use concinnity_engine::render::backend::DeviceCapabilities;
use concinnity_engine::render::backend::recording::{Call, SharedRecording, recording_backend};
use concinnity_engine::render::frame::ops::RenderOps;
use concinnity_engine::render::frame::queues::{
    ActiveDeviceCaps, ActiveRenderQueues, RenderQueues,
};
use concinnity_engine::render::live_preview::draw;
use concinnity_engine::render::live_preview::texture::TexturePoolSlots;
use concinnity_engine::render::material_params::MaterialParamRows;
use concinnity_engine::render::slots::render_slots::RenderSlots;
use concinnity_engine::render::world_load::source_maps::TextureNameSlots;
use concinnity_engine::resource::{MaterialTable, TextureTable};
use concinnity_host::thread::ThreadBound;
use concinnity_runtime::ActiveRenderBackend;
use serde_json::json;

use super::*;

mod added;

fn asset(id: &str, ty: RegisteredType) -> WorldJsonlAsset {
    with_args(id, ty, json!({}))
}

fn with_args(id: &str, ty: RegisteredType, args: serde_json::Value) -> WorldJsonlAsset {
    WorldJsonlAsset {
        id: id.to_string(),
        asset_type: ty,
        args,
    }
}

// Every change to a Prop applies live; nothing else does.
fn live_types(ty: RegisteredType, _: &Change) -> bool {
    ty == RegisteredType::Prop
}

fn planned(old: &[WorldJsonlAsset], new: &[WorldJsonlAsset]) -> Plan {
    let pairs = pair(old, new);
    plan(&changes(old, new, &pairs), &pairs, old, new, live_types)
}

// plan

#[test]
fn no_changes_plan_nothing() {
    let world = [asset("a", RegisteredType::Prop)];
    assert_eq!(planned(&world, &world), Plan::Unchanged);
}

#[test]
fn an_edit_every_applier_takes_applies_in_place() {
    let old = [
        asset("cam", RegisteredType::Camera3D),
        asset("a", RegisteredType::Prop),
    ];
    let new = [
        asset("cam", RegisteredType::Camera3D),
        with_args("a", RegisteredType::Prop, json!({"scale": 2})),
    ];
    assert_eq!(
        planned(&old, &new),
        Plan::InPlace(vec![Change::Changed { old: 1, new: 1 }])
    );
}

#[test]
fn a_prop_added_or_removed_anywhere_applies_in_place() {
    let p = |x: i32| with_args(&format!("Prop#{x}"), RegisteredType::Prop, json!({"x": x}));
    let old = [p(1), p(2), p(3)];
    for (new, change) in [
        (vec![p(0), p(1), p(2), p(3)], Change::Added { new: 0 }),
        (vec![p(1), p(9), p(2), p(3)], Change::Added { new: 1 }),
        (vec![p(1), p(2), p(3), p(4)], Change::Added { new: 3 }),
    ] {
        assert_eq!(planned(&old, &new), Plan::InPlace(vec![change]));
        assert_eq!(
            planned(&new, &old),
            Plan::InPlace(vec![match change {
                Change::Added { new } => Change::Removed { old: new },
                other => other,
            }])
        );
    }
}

#[test]
fn an_addition_or_removal_no_applier_takes_reloads_naming_its_type() {
    let old = [asset("a", RegisteredType::Prop)];
    let new = [
        asset("a", RegisteredType::Prop),
        asset("lamp", RegisteredType::PointLight),
    ];
    assert_eq!(
        planned(&old, &new),
        Plan::Reload(Fallback::Added(
            RegisteredType::PointLight,
            "lamp".to_string()
        ))
    );
    assert_eq!(
        planned(&new, &old),
        Plan::Reload(Fallback::Removed(
            RegisteredType::PointLight,
            "lamp".to_string()
        ))
    );
}

#[test]
fn an_edit_no_applier_takes_reloads_naming_its_type() {
    let old = [
        asset("a", RegisteredType::Prop),
        asset("cam", RegisteredType::Camera3D),
    ];
    let new = [
        with_args("a", RegisteredType::Prop, json!({"x": 1})),
        with_args("cam", RegisteredType::Camera3D, json!({"x": 1})),
    ];
    let reload = planned(&old, &new);
    assert_eq!(
        reload,
        Plan::Reload(Fallback::Unhandled(
            RegisteredType::Camera3D,
            "cam".to_string()
        ))
    );
    let Plan::Reload(fallback) = reload else {
        unreachable!()
    };
    assert!(
        fallback.to_string().starts_with("Camera3D 'cam'"),
        "{fallback}"
    );
}

#[test]
fn an_edit_after_entries_moved_reloads() {
    let old = [
        asset("a", RegisteredType::Prop),
        asset("b", RegisteredType::Prop),
    ];
    let new = [
        asset("b", RegisteredType::Prop),
        with_args("a", RegisteredType::Prop, json!({"x": 1})),
    ];
    assert_eq!(planned(&old, &new), Plan::Reload(Fallback::Moved));
}

#[test]
fn a_camera_edit_is_told_apart_from_the_rest() {
    let old = [
        asset("cam", RegisteredType::Camera3D),
        asset("a", RegisteredType::Prop),
    ];
    let new = [
        asset("cam", RegisteredType::Camera3D),
        asset("b", RegisteredType::Prop),
    ];
    let cam = RegisteredType::Camera3D;
    assert!(touches(
        &[Change::Changed { old: 0, new: 0 }],
        &old,
        &new,
        cam
    ));
    assert!(touches(&[Change::Removed { old: 0 }], &old, &new, cam));
    assert!(!touches(&[Change::Added { new: 1 }], &old, &new, cam));
}

// An entry keeps the id of the entry it continues; each added one takes the
// next fresh id.
#[test]
fn live_ids_keep_continued_ids_and_number_added_ones() {
    let old = [AssetId(0), AssetId(5), AssetId(9)];
    let ids = live_ids(&[None, Some(2), None, Some(0)], &old, 10);
    assert_eq!(ids, [AssetId(10), AssetId(9), AssetId(11), AssetId(0)]);
}

// WorldReload, over worlds compiled from a file

fn write(path: &Path, lines: &[serde_json::Value]) {
    let text: String = lines
        .iter()
        .flat_map(|l| [l.to_string(), "\n".to_string()])
        .collect();
    std::fs::write(path, text).unwrap();
}

// Write the source file `name` in the open project, where a line names it
// from: a build reads no file outside its root.
fn in_project(name: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
    let path = crate::project::content_root().unwrap().join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

fn crate_at(x: f32) -> serde_json::Value {
    json!(["Prop", {"$id": "crate", "mesh": "box", "position": [x, 0.0, 0.0]}])
}

fn box_mesh() -> serde_json::Value {
    json!(["ProceduralMesh", {"$id": "box", "generator": "box"}])
}

// The world `path` builds, started without a window, and a reload tracking it
// from what the build left in it.
fn running(path: &Path) -> (World, WorldReload) {
    let (mut world, assets) = crate::authoring::build_world_and_assets(path).unwrap();
    world.insert_resource(BuiltFrom(assets));
    world.insert_resource(LaunchRequest {
        dev_loop: true,
        ..Default::default()
    });
    world
        .start(concinnity_engine::schedule::HEADLESS_SYSTEMS)
        .unwrap();
    let mut reload = WorldReload::new(path.to_path_buf());
    reload.adopt(&mut world);
    (world, reload)
}

// The running world's id for the entry `id`.
fn live_id(reload: &WorldReload, id: &str) -> AssetId {
    let live = reload.live.as_ref().expect("tracked");
    let i = live.assets.iter().position(|a| a.id == id).unwrap();
    live.ids[i]
}

fn crate_position(world: &World, reload: &WorldReload) -> [f32; 3] {
    let entity = world.entity_of(live_id(reload, "crate")).unwrap();
    world.get::<Transform>(entity).unwrap().position
}

#[test]
fn a_transform_edit_applies_in_place() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), crate_at(0.0)]);
    let (mut world, mut reload) = running(&path);

    write(&path, &[box_mesh(), crate_at(3.0)]);
    assert!(reload.reload(&mut world, None).is_none());
    assert_eq!(crate_position(&world, &reload), [3.0, 0.0, 0.0]);
}

#[test]
fn an_unchanged_save_does_nothing_and_a_broken_one_keeps_the_world() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), crate_at(1.0)]);
    let (mut world, mut reload) = running(&path);

    assert!(reload.reload(&mut world, None).is_none());
    std::fs::write(&path, "[\"Prop\", {\"mesh\": \n").unwrap();
    assert!(reload.reload(&mut world, None).is_none());
    write(&path, &[box_mesh(), crate_at(1.0)]);
    assert!(reload.reload(&mut world, None).is_none());
    assert_eq!(crate_position(&world, &reload), [1.0, 0.0, 0.0]);
}

#[test]
fn an_added_entry_restarts_the_world_and_tracks_the_new_one() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), crate_at(0.0)]);
    let (mut world, mut reload) = running(&path);

    let eye = json!(["Camera3D", {"$id": "eye"}]);
    write(&path, &[box_mesh(), crate_at(0.0), eye]);
    assert!(reload.reload(&mut world, None).is_some());
    // Until the new world runs, saves still compare against the old one.
    let replacement = reload.reload(&mut world, None).expect("still a restart");
    let mut restarted = replacement.into_world();
    reload.adopt(&mut restarted);
    assert!(reload.reload(&mut restarted, None).is_none());
}

#[test]
fn a_world_whose_build_left_nothing_restarts_on_any_save() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), crate_at(0.0)]);
    let (mut world, _) = crate::authoring::build_world_and_assets(&path).unwrap();
    let mut reload = WorldReload::new(path);
    reload.adopt(&mut world);
    assert!(reload.reload(&mut world, None).is_some());
}

#[test]
fn an_edit_after_lines_moved_restarts_the_world() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), crate_at(0.0)]);
    let (mut world, mut reload) = running(&path);

    write(&path, &[crate_at(0.0), box_mesh()]);
    assert!(reload.reload(&mut world, None).is_none(), "nothing changed");
    write(&path, &[crate_at(2.0), box_mesh()]);
    assert!(reload.reload(&mut world, None).is_some());
}

#[test]
fn an_edit_its_applier_refuses_restarts_the_world() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    let steel = json!(["Material", {"$id": "steel", "roughness": 0.2}]);
    let with = |material: Option<&str>| json!(["Prop", {"$id": "crate", "mesh": "box", "material": material}]);
    write(&path, &[box_mesh(), steel.clone(), with(None)]);
    let (mut world, mut reload) = running(&path);

    // A world with no renderer cannot rewrite the prop's draws.
    write(&path, &[box_mesh(), steel, with(Some("steel"))]);
    assert!(reload.reload(&mut world, None).is_some());
}

// A story's dialogue edit swaps in its graph and keeps the running world;
// a broken edit keeps the story that runs.
#[test]
fn a_story_edit_applies_in_place() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let page = |text: &str| format!("---\ntitle: Tale\n---\n\n# start\n\n{text}\n");
    let md = in_project("tale.md", page("Hello there."));
    let path = tree.path().join("world.jsonl");
    write(
        &path,
        &[json!(["StoryImport", {"$id": "tale", "source": "tale.md"}])],
    );
    let (mut world, mut reload) = running(&path);
    let mut cursor = EventCursor::default();
    let mut sent = |world: &World| -> Vec<String> {
        world
            .events::<StoryReload>()
            .map_or_else(Vec::new, |events| {
                events
                    .read(&mut cursor)
                    .map(|e| e.story.nodes[0].pages[0].text.clone())
                    .collect()
            })
    };

    std::fs::write(&md, page("Hello again.")).unwrap();
    assert!(reload.reload(&mut world, None).is_none());
    assert_eq!(sent(&world), ["Hello again."]);

    std::fs::write(&md, "---\ntitle: Broken\n").unwrap();
    assert!(reload.reload(&mut world, None).is_none());
    std::fs::write(&md, page("Hello again.")).unwrap();
    assert!(reload.reload(&mut world, None).is_none());
    assert!(sent(&world).is_empty());
}

// Adding and removing props, over a running world given draws

fn prop_at(x: f32) -> serde_json::Value {
    json!(["Prop", {"mesh": "box", "position": [x, 0.0, 0.0]}])
}

fn props_at(xs: &[f32]) -> Vec<serde_json::Value> {
    std::iter::once(box_mesh())
        .chain(xs.iter().map(|&x| prop_at(x)))
        .collect()
}

// A running world whose props each own one draw slot, with a renderer to
// record into.
fn running_with_draws(path: &Path) -> (World, WorldReload) {
    let (mut world, reload) = running(path);
    let props: Vec<_> = world
        .query_with_entity::<PropInstance>()
        .map(|(entity, _)| entity)
        .collect();
    for (i, &entity) in props.iter().enumerate() {
        world.insert(
            entity,
            RenderHandle {
                draws: [DrawIndex(u32::saturating_from(i))].into(),
            },
        );
    }
    world.insert_resource(ActiveRenderQueues::new(RenderQueues {
        ops: RenderOps::default(),
        slots: RenderSlots::new(props.len(), true, &[]),
    }));
    world.insert_resource(ActiveDeviceCaps(DeviceCapabilities::ALL));
    (world, reload)
}

// Where each running prop sits along x, in order.
fn prop_xs(world: &World) -> Vec<f32> {
    let mut xs: Vec<f32> = world
        .query_with_entity::<PropInstance>()
        .filter_map(|(entity, _)| world.get::<Transform>(entity))
        .map(|t| t.position[0])
        .collect();
    xs.sort_by(f32::total_cmp);
    xs
}

// The running world's id for each tracked entry, with the entry's x.
fn ids_by_x(reload: &WorldReload) -> Vec<(f64, AssetId)> {
    let live = reload.live.as_ref().expect("tracked");
    live.assets
        .iter()
        .zip(&live.ids)
        .filter_map(|(a, &id)| Some((a.args.get("position")?[0].as_f64()?, id)))
        .collect()
}

fn replayed(world: &mut World) -> Vec<Call> {
    let (calls, mut backend) = recording_backend();
    ActiveRenderQueues::with(world.context().resources, |queues| {
        queues.ops.replay(&mut backend);
    })
    .expect("the queue is parked");
    calls.lock().calls.clone()
}

#[test]
fn a_prop_added_at_the_start_middle_or_end_applies_in_place() {
    crate::test_support::isolate_state_dir();
    for added in [
        vec![0.5, 1.0, 2.0, 3.0],
        vec![1.0, 1.5, 2.0, 3.0],
        vec![1.0, 2.0, 3.0, 4.0],
    ] {
        let tree = concinnity_testing::TempTree::new();
        let path = tree.path().join("world.jsonl");
        write(&path, &props_at(&[1.0, 2.0, 3.0]));
        let (mut world, mut reload) = running_with_draws(&path);
        let before = ids_by_x(&reload);

        write(&path, &props_at(&added));
        assert!(reload.reload(&mut world, None).is_none(), "{added:?}");
        assert_eq!(prop_xs(&world), added);
        let after = ids_by_x(&reload);
        for kept in &before {
            assert!(after.contains(kept), "{kept:?} keeps its id: {after:?}");
        }
        assert!(
            replayed(&mut world)
                .iter()
                .any(|c| matches!(c, Call::CloneStaticDrawObject { .. })),
            "the new prop draws from a copy"
        );
    }
}

#[test]
fn a_prop_removed_at_the_start_middle_or_end_applies_in_place() {
    crate::test_support::isolate_state_dir();
    for (kept, slot) in [([2.0, 3.0], 0), ([1.0, 3.0], 1), ([1.0, 2.0], 2)] {
        let tree = concinnity_testing::TempTree::new();
        let path = tree.path().join("world.jsonl");
        write(&path, &props_at(&[1.0, 2.0, 3.0]));
        let (mut world, mut reload) = running_with_draws(&path);
        let before = ids_by_x(&reload);

        write(&path, &props_at(&kept));
        assert!(reload.reload(&mut world, None).is_none(), "{kept:?}");
        assert_eq!(prop_xs(&world), kept);
        let after = ids_by_x(&reload);
        assert!(after.iter().all(|id| before.contains(id)), "{after:?}");
        assert_eq!(
            replayed(&mut world),
            [Call::RetireDrawObject(DrawIndex(slot))]
        );
    }
}

// The edited prop's position in the file moved, but its id did not.
#[test]
fn an_edit_after_a_removal_applies_in_place() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    let lines = |crate_x: f32, extra: bool| {
        let mut lines = vec![box_mesh()];
        if extra {
            lines.push(prop_at(9.0));
        }
        lines.push(crate_at(crate_x));
        lines
    };
    write(&path, &lines(0.0, true));
    let (mut world, mut reload) = running_with_draws(&path);
    let id = live_id(&reload, "crate");

    write(&path, &lines(0.0, false));
    assert!(reload.reload(&mut world, None).is_none());
    write(&path, &lines(4.0, false));
    assert!(reload.reload(&mut world, None).is_none());
    assert_eq!(crate_position(&world, &reload), [4.0, 0.0, 0.0]);
    assert_eq!(live_id(&reload, "crate"), id);

    // Both in one save.
    write(&path, &lines(4.0, true));
    assert!(reload.reload(&mut world, None).is_none());
    write(&path, &lines(6.0, false));
    assert!(reload.reload(&mut world, None).is_none());
    assert_eq!(crate_position(&world, &reload), [6.0, 0.0, 0.0]);
    assert_eq!(live_id(&reload, "crate"), id);
}

// An anonymous line edited next to a removed one is still an edit of its
// own entry, not of the removed one.
#[test]
fn an_edit_beside_a_removal_in_one_save_applies_in_place() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &props_at(&[1.0, 2.0, 3.0]));
    let (mut world, mut reload) = running_with_draws(&path);
    let third = ids_by_x(&reload)[2].1;

    write(&path, &props_at(&[2.0, 5.0]));
    assert!(reload.reload(&mut world, None).is_none());
    assert_eq!(prop_xs(&world), [2.0, 5.0]);
    assert_eq!(ids_by_x(&reload)[1], (5.0, third));
}

#[test]
fn a_named_prop_added_live_is_known_by_its_name() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), prop_at(1.0)]);
    let (mut world, mut reload) = running_with_draws(&path);

    write(&path, &[box_mesh(), prop_at(1.0), crate_at(2.0)]);
    assert!(reload.reload(&mut world, None).is_none());
    let id = live_id(&reload, "crate");
    assert_eq!(asset_id::lookup("crate"), Some(id));
    write(&path, &[box_mesh(), prop_at(1.0), crate_at(3.0)]);
    assert!(reload.reload(&mut world, None).is_none());
    assert_eq!(crate_position(&world, &reload), [3.0, 0.0, 0.0]);
}

// A world like `running_with_draws`, with a renderer parked to take the meshes
// and materials a save adds, and what that renderer is asked.
fn running_with_renderer(path: &Path) -> (World, WorldReload, SharedRecording) {
    let (mut world, reload) = running_with_draws(path);
    let (calls, backend) = recording_backend();
    world.insert_resource(ActiveRenderBackend::new(ThreadBound::new(Box::new(
        backend,
    ))));
    world.insert_resource(MaterialParamRows(8));
    (world, reload, calls)
}

fn ball_mesh() -> serde_json::Value {
    json!(["ProceduralMesh", {"$id": "ball", "generator": "sphere"}])
}

fn on_ball() -> serde_json::Value {
    json!(["Prop", {"mesh": "ball"}])
}

#[test]
fn a_prop_on_a_mesh_no_prop_draws_applies_in_place() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    // A new mesh, and one the running world loaded that no prop draws.
    for before in [
        vec![box_mesh(), prop_at(1.0)],
        vec![box_mesh(), ball_mesh(), prop_at(1.0)],
    ] {
        write(&path, &before);
        let (mut world, mut reload, calls) = running_with_renderer(&path);
        write(&path, &[box_mesh(), ball_mesh(), prop_at(1.0), on_ball()]);
        assert!(reload.reload(&mut world, None).is_none());

        assert!(
            calls
                .lock()
                .calls
                .iter()
                .any(|c| matches!(c, Call::PlaceLiveMesh { vertices, .. } if *vertices > 0)),
            "the ball's geometry is placed"
        );
        assert!(
            replayed(&mut world)
                .iter()
                .any(|c| matches!(c, Call::AddMeshDraw { .. })),
            "the new prop draws it"
        );
        assert_eq!(prop_xs(&world).len(), 2);
    }
}

#[test]
fn a_second_prop_on_a_mesh_added_live_copies_the_first() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), prop_at(1.0)]);
    let (mut world, mut reload, _) = running_with_renderer(&path);
    write(&path, &[box_mesh(), ball_mesh(), prop_at(1.0), on_ball()]);
    assert!(reload.reload(&mut world, None).is_none());
    replayed(&mut world);

    let second = json!(["Prop", {"mesh": "ball", "position": [5.0, 0.0, 0.0]}]);
    write(
        &path,
        &[box_mesh(), ball_mesh(), prop_at(1.0), on_ball(), second],
    );
    assert!(reload.reload(&mut world, None).is_none());
    assert!(
        replayed(&mut world)
            .iter()
            .any(|c| matches!(c, Call::CloneStaticDrawObject { .. }))
    );
}

#[test]
fn an_added_material_is_loaded_past_the_running_ones() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    let steel = json!(["Material", {"$id": "steel", "roughness": 0.4}]);
    let glass =
        json!(["Material", {"$id": "glass", "roughness": 0.1, "params": [1, 2, 0, 0, 0, 0, 0, 0]}]);
    let glassy = json!(["Prop", {"mesh": "box", "material": "glass", "position": [2.0, 0.0, 0.0]}]);
    write(&path, &[steel.clone(), box_mesh(), prop_at(1.0)]);
    let (mut world, mut reload, _) = running_with_renderer(&path);
    let loaded = world
        .resource::<MaterialTable>()
        .map_or(0, MaterialTable::len);

    write(&path, &[steel, box_mesh(), prop_at(1.0), glass, glassy]);
    assert!(reload.reload(&mut world, None).is_none());
    assert_eq!(
        world.resource::<MaterialTable>().map(MaterialTable::len),
        Some(loaded + 1)
    );
    let glass = live_id(&reload, "glass");
    let handle = draw::material_handle(&world, glass).expect("glass is loaded");
    assert_eq!(handle.index(), loaded);
    let calls = replayed(&mut world);
    assert!(calls.iter().any(|c| matches!(
        c,
        Call::SetMaterialParams { row, params } if *row as usize == loaded + 1 && params[1].to_bits() == 2.0_f32.to_bits()
    )));
    assert!(
        calls
            .iter()
            .any(|c| matches!(c, Call::SetDrawMaterial { .. })),
        "the new prop draws with it"
    );
}

#[test]
fn a_resource_added_ahead_of_a_loaded_one_restarts_the_world() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), prop_at(1.0)]);
    let (mut world, mut reload, _) = running_with_renderer(&path);
    write(&path, &[ball_mesh(), box_mesh(), prop_at(1.0), on_ball()]);
    assert!(reload.reload(&mut world, None).is_some());
}

#[test]
fn a_material_the_renderer_has_no_row_for_restarts_the_world() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), prop_at(1.0)]);
    let (mut world, mut reload, _) = running_with_renderer(&path);
    world.remove_resource::<MaterialParamRows>();
    write(
        &path,
        &[
            box_mesh(),
            prop_at(1.0),
            json!(["Material", {"$id": "glass"}]),
        ],
    );
    assert!(reload.reload(&mut world, None).is_some());
}

#[test]
fn without_a_renderer_an_added_prop_restarts_the_world() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &props_at(&[1.0]));
    let (mut world, mut reload) = running(&path);
    write(&path, &props_at(&[1.0, 2.0]));
    assert!(reload.reload(&mut world, None).is_some());
}

// A story edited after a prop was inserted above it names the running world's
// scaffold, not the ids the save compiled to.
#[test]
fn a_story_edited_after_an_insert_names_the_running_scaffold() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let page = |text: &str| format!("---\ntitle: Tale\n---\n\n# start\n\n{text}\n");
    let md = in_project("tale.md", page("Hello there."));
    let path = tree.path().join("world.jsonl");
    let story = json!(["StoryImport", {"$id": "tale", "source": "tale.md"}]);
    write(&path, &[box_mesh(), prop_at(1.0), story.clone()]);
    let (mut world, mut reload) = running_with_draws(&path);
    let screen = |story: &Story| story.scaffold.screen.map(Ref::id);
    let running = screen(world.query::<Story>().next().unwrap());
    assert!(running.is_some());

    write(&path, &[box_mesh(), prop_at(0.5), prop_at(1.0), story]);
    assert!(reload.reload(&mut world, None).is_none());
    std::fs::write(&md, page("Hello again.")).unwrap();
    assert!(reload.reload(&mut world, None).is_none());
    let mut cursor = EventCursor::default();
    let sent: Vec<_> = world
        .events::<StoryReload>()
        .unwrap()
        .read(&mut cursor)
        .map(|e| screen(&e.story))
        .collect();
    assert_eq!(sent, [running]);
}

// After an addition or a removal, each entry's name finds its running id, and
// the renamed table is reported once.
#[test]
fn names_follow_the_running_ids() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), prop_at(1.0), crate_at(2.0)]);
    let (mut world, mut reload) = running_with_draws(&path);
    let crate_id = live_id(&reload, "crate");

    write(&path, &[box_mesh(), prop_at(1.0), crate_at(3.0)]);
    assert!(reload.reload(&mut world, None).is_none());
    assert!(!reload.take_renamed(), "an edit renames nothing");

    write(&path, &[box_mesh(), crate_at(3.0), prop_at(4.0)]);
    assert!(reload.reload(&mut world, None).is_none());
    assert!(reload.take_renamed());
    assert!(!reload.take_renamed());
    assert_eq!(asset_id::lookup("crate"), Some(crate_id));
    let live = reload.live.as_ref().unwrap();
    for (asset, &id) in live.assets.iter().zip(&live.ids) {
        assert_eq!(asset_id::lookup(&asset.id), Some(id), "{}", asset.id);
    }
}

// A model prop inserted ahead of its Model entry draws the running model.
#[test]
fn a_model_prop_added_ahead_of_its_model_takes_the_running_model() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    let model = json!(["Model", {"$id": "kit", "meshes": [{"mesh": "box"}]}]);
    let on_kit = |x: f32| json!(["Prop", {"model": "kit", "position": [x, 0.0, 0.0]}]);
    write(&path, &[box_mesh(), on_kit(1.0), model.clone()]);
    let (mut world, mut reload) = running_with_draws(&path);
    let kit = live_id(&reload, "kit");

    write(&path, &[box_mesh(), on_kit(0.5), on_kit(1.0), model]);
    assert!(reload.reload(&mut world, None).is_none());
    assert_ne!(
        live_id(&reload, "kit").0,
        3,
        "the save compiled kit elsewhere"
    );
    let models: Vec<_> = world
        .query::<ModelRenderer>()
        .map(|renderer| renderer.model)
        .collect();
    assert_eq!(models, [kit, kit]);
}

// A prop on a model no running prop draws places each of the model's meshes
// and draws them, one draw per sub-mesh.
#[test]
fn a_prop_on_a_new_model_applies_in_place() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), prop_at(1.0)]);
    let (mut world, mut reload, calls) = running_with_renderer(&path);
    let model = json!(["Model", {"$id": "kit", "meshes": [
        {"mesh": "box"},
        {"mesh": "ball", "material": "steel"},
    ]}]);
    let steel = json!(["Material", {"$id": "steel", "roughness": 0.4}]);
    let on_kit = json!(["Prop", {"model": "kit", "position": [3.0, 0.0, 0.0]}]);
    write(
        &path,
        &[box_mesh(), prop_at(1.0), on_kit, model, ball_mesh(), steel],
    );
    assert!(reload.reload(&mut world, None).is_none());

    let placed = calls
        .lock()
        .calls
        .iter()
        .filter(|c| matches!(c, Call::PlaceLiveMesh { .. }))
        .count();
    assert_eq!(placed, 2, "each sub-mesh's geometry is placed");
    let draws = replayed(&mut world)
        .iter()
        .filter(|c| matches!(c, Call::AddMeshDraw { .. }))
        .count();
    assert_eq!(draws, 2, "one draw per sub-mesh");
    let kit = live_id(&reload, "kit");
    let models: Vec<_> = world
        .query::<ModelRenderer>()
        .map(|renderer| renderer.model)
        .collect();
    assert_eq!(models, [kit]);
}

fn brick() -> serde_json::Value {
    json!(["Texture", {"$id": "brick", "generator": "brick", "resolution": 16}])
}

// An added texture goes to the pool slot past the loaded ones, ahead of the
// material that samples it, even one declared before it.
#[test]
fn an_added_texture_is_sent_to_a_reserved_slot() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), prop_at(1.0)]);
    let (mut world, mut reload, calls) = running_with_renderer(&path);
    let loaded = world
        .resource::<TextureTable>()
        .map_or(0, TextureTable::len);
    world.insert_resource(TexturePoolSlots(loaded + 4));

    let wall = json!(["Material", {"$id": "wall", "albedo": "brick"}]);
    let walled = json!(["Prop", {"mesh": "box", "material": "wall", "position": [2.0, 0.0, 0.0]}]);
    write(&path, &[box_mesh(), prop_at(1.0), wall, brick(), walled]);
    assert!(reload.reload(&mut world, None).is_none());

    assert!(
        calls.lock().calls.iter().any(|c| matches!(
            c,
            Call::UpdateTextureSlot { slot, .. } if slot.index() == loaded
        )),
        "the image goes to the first reserved slot"
    );
    assert_eq!(
        world.resource::<TextureTable>().map(TextureTable::len),
        Some(loaded + 1)
    );
    let wall = live_id(&reload, "wall");
    assert!(
        draw::material(&world, wall).is_some(),
        "the material samples it"
    );
}

#[test]
fn a_texture_with_no_slot_left_restarts_the_world() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    write(&path, &[box_mesh(), prop_at(1.0)]);
    let (mut world, mut reload, calls) = running_with_renderer(&path);
    write(&path, &[box_mesh(), prop_at(1.0), brick()]);
    assert!(reload.reload(&mut world, None).is_some());
    assert!(
        !calls
            .lock()
            .calls
            .iter()
            .any(|c| matches!(c, Call::UpdateTextureSlot { .. })),
        "no image is sent"
    );
}

// A file-backed texture added live joins the watcher's catalog at its slot, so
// an edit to its file reloads it, and its name resolves for the render verbs.
#[test]
fn an_added_texture_is_registered_for_later_edits() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    in_project(
        "moss.png",
        concinnity_testing::fixtures::png::solid(4, 4, [40, 120, 40, 255]),
    );
    write(&path, &[box_mesh(), prop_at(1.0)]);
    let (mut world, mut reload, _) = running_with_renderer(&path);
    let loaded = world
        .resource::<TextureTable>()
        .map_or(0, TextureTable::len);
    world.insert_resource(TexturePoolSlots(loaded + 4));
    world.insert_resource(TextureNameSlots::default());

    let moss = json!(["Texture", {"$id": "moss", "source": "moss.png"}]);
    let mossy = json!(["Material", {"$id": "mossy", "albedo": "moss"}]);
    write(&path, &[box_mesh(), prop_at(1.0), moss, mossy]);
    let (mut files, mut skinned, mut procedural, mut textures) = Default::default();
    let sources = Sources {
        files: &mut files,
        skinned: &mut skinned,
        procedural: &mut procedural,
        textures: &mut textures,
    };
    assert!(reload.reload(&mut world, Some(sources)).is_none());

    let entries: Vec<_> = textures
        .entries
        .iter()
        .map(|e| (e.source.as_str(), e.slot))
        .collect();
    assert_eq!(entries.len(), 1);
    assert!(entries[0].0.ends_with("moss.png"), "{entries:?}");
    assert_eq!(entries[0].1, loaded);
    let names = world.resource::<TextureNameSlots>().unwrap();
    assert_eq!(names.0.get(&live_id(&reload, "moss")), Some(&loaded));
}
