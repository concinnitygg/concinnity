use std::path::Path;

use concinnity_engine::components::{StoryReload, Transform};
use concinnity_engine::ecs::EventCursor;
use serde_json::json;

use super::*;

fn asset(id: &str, ty: RegisteredType) -> WorldJsonlAsset {
    WorldJsonlAsset {
        id: id.to_string(),
        asset_type: ty,
        args: json!({}),
    }
}

fn live_types(ty: RegisteredType) -> bool {
    ty == RegisteredType::Prop
}

// plan

#[test]
fn no_changes_plan_nothing() {
    let world = [asset("a", RegisteredType::Prop)];
    assert_eq!(plan(&[], &world, &world, live_types), Plan::Unchanged);
}

#[test]
fn an_edit_every_applier_takes_applies_in_place() {
    let world = [
        asset("cam", RegisteredType::Camera3D),
        asset("a", RegisteredType::Prop),
    ];
    let changes = [Change::Changed { old: 1, new: 1 }];
    assert_eq!(
        plan(&changes, &world, &world, live_types),
        Plan::InPlace(vec![1])
    );
}

#[test]
fn an_addition_or_removal_reloads_naming_its_type() {
    let old = [asset("a", RegisteredType::Prop)];
    let new = [
        asset("a", RegisteredType::Prop),
        asset("lamp", RegisteredType::PointLight),
    ];
    assert_eq!(
        plan(&[Change::Added { new: 1 }], &old, &new, live_types),
        Plan::Reload(Fallback::Added(
            RegisteredType::PointLight,
            "lamp".to_string()
        ))
    );
    assert_eq!(
        plan(&[Change::Removed { old: 1 }], &new, &old, live_types),
        Plan::Reload(Fallback::Removed(
            RegisteredType::PointLight,
            "lamp".to_string()
        ))
    );
}

#[test]
fn an_edit_no_applier_takes_reloads_naming_its_type() {
    let world = [
        asset("a", RegisteredType::Prop),
        asset("cam", RegisteredType::Camera3D),
    ];
    let changes = [
        Change::Changed { old: 0, new: 0 },
        Change::Changed { old: 1, new: 1 },
    ];
    let reload = plan(&changes, &world, &world, live_types);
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
        asset("a", RegisteredType::Prop),
    ];
    let moved = Plan::Reload(Fallback::Moved);
    assert_eq!(
        plan(
            &[Change::Changed { old: 0, new: 1 }],
            &old,
            &new,
            live_types
        ),
        moved
    );
    let same = [
        asset("a", RegisteredType::Prop),
        asset("b", RegisteredType::Prop),
    ];
    assert_eq!(
        plan(
            &[Change::Changed { old: 1, new: 1 }],
            &same,
            &new,
            live_types
        ),
        moved
    );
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

// WorldReload, over worlds compiled from a file

fn write(path: &Path, lines: &[serde_json::Value]) {
    let text: String = lines
        .iter()
        .flat_map(|l| [l.to_string(), "\n".to_string()])
        .collect();
    std::fs::write(path, text).unwrap();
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
    world
        .start(concinnity_engine::schedule::HEADLESS_SYSTEMS)
        .unwrap();
    let mut reload = WorldReload::new(path.to_path_buf());
    reload.adopt(&mut world);
    (world, reload)
}

fn crate_position(world: &World, reload: &WorldReload) -> [f32; 3] {
    let live = reload.live.as_ref().expect("tracked");
    let i = live.iter().position(|a| a.id == "crate").unwrap();
    let entity = world.entity_of(AssetId(u32::saturating_from(i))).unwrap();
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

    let lamp = json!(["PointLight", {"$id": "lamp"}]);
    write(&path, &[box_mesh(), crate_at(0.0), lamp]);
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
    let md = tree.write("tale.md", page("Hello there."));
    let path = tree.path().join("world.jsonl");
    write(
        &path,
        &[json!(["StoryImport", {"$id": "tale", "source": md.to_str().unwrap()}])],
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
