use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::{
    DirectionalLight, ProceduralMesh, RenderHandle, Story, StoryReload, Transform, VolumetricFog,
};
use concinnity_engine::ecs::EventCursor;
use concinnity_engine::gfx::render_types::DrawIndex;
use concinnity_engine::render::backend::DeviceCapabilities;
use concinnity_engine::render::backend::recording::{Call, recording_backend};
use concinnity_engine::render::environment::volumetric_fog::{PushedFogSettings, resolve_asset};
use concinnity_engine::render::frame::ops::RenderOps;
use concinnity_engine::render::frame::queues::{
    ActiveDeviceCaps, ActiveRenderQueues, RenderQueues,
};
use concinnity_engine::render::live_preview::draw;
use concinnity_engine::render::slots::render_slots::RenderSlots;
use concinnity_engine::render::world_load::source_maps::{
    MeshSourceMap, ProceduralMeshSourceEntry, ProceduralMeshSourceMap, SkinnedMeshSourceMap,
    TextureSourceMap,
};
use concinnity_engine::resource::MaterialTable;
use concinnity_engine::settings::system::{SettingsSlot, SettingsState};
use serde_json::json;

use super::*;
use crate::hot_reload::tests::RecordingBackend;

#[test]
fn each_live_type_routes_to_its_applier() {
    for ty in [
        RegisteredType::Prop,
        RegisteredType::Material,
        RegisteredType::DirectionalLight,
        RegisteredType::VolumetricFog,
        RegisteredType::ProceduralMesh,
        RegisteredType::Story,
    ] {
        assert!(applier(ty).is_some(), "{}", ty.as_str());
    }
    for ty in [RegisteredType::Camera3D, RegisteredType::PointLight] {
        assert!(applier(ty).is_none(), "{}", ty.as_str());
    }
    assert!(adder(RegisteredType::Prop).is_some() && remover(RegisteredType::Prop).is_some());
    for ty in [
        RegisteredType::Material,
        RegisteredType::ProceduralMesh,
        RegisteredType::Mesh,
        RegisteredType::File,
        RegisteredType::Texture,
        RegisteredType::Model,
        RegisteredType::PointLight,
        RegisteredType::SpotLight,
        RegisteredType::RectAreaLight,
        RegisteredType::SkinnedMesh,
        RegisteredType::Animation,
        RegisteredType::AnimationGraph,
        RegisteredType::Behavior,
        RegisteredType::Variables,
    ] {
        assert!(
            adder(ty).is_some() && remover(ty).is_none(),
            "{}",
            ty.as_str()
        );
    }
    assert!(applier(RegisteredType::Mesh).is_none());
}

#[test]
fn changed_fields_lists_every_differing_key_once() {
    let old = json!({"position": [0, 0, 0], "scale": [1, 1, 1], "mesh": "box"});
    let new = json!({"position": [1, 0, 0], "mesh": "box", "cull_distance": 5});
    assert_eq!(
        changed_fields(&old, &new),
        ["cull_distance", "position", "scale"]
    );
    assert!(changed_fields(&old, &old).is_empty());
}

fn entry(id: &str, ty: RegisteredType, args: serde_json::Value) -> WorldJsonlAsset {
    WorldJsonlAsset {
        id: id.to_string(),
        asset_type: ty,
        args,
    }
}

// Apply `new` over `old` with `apply`, against the running `world` and the
// saved `built`, where the entry has the same id in both.
fn apply_edit(
    apply: Apply,
    world: &mut World,
    built: &World,
    id: AssetId,
    old: &WorldJsonlAsset,
    new: &WorldJsonlAsset,
) -> Result<(), String> {
    let assets = std::slice::from_ref(new);
    apply(&mut Edit {
        world,
        built,
        built_id: id,
        live_id: id,
        live_ids: LiveIds(&[]),
        old,
        new,
        assets,
        sources: None,
    })
}

fn story(title: &str) -> Story {
    Story {
        title: title.to_string(),
        nodes: Vec::new(),
        text_speed: 0.0,
        scaffold: concinnity_engine::components::StoryScaffold::default(),
        save_key: String::new(),
    }
}

#[test]
fn an_edited_story_reaches_the_story_system() {
    let mut built = World::new();
    built.push_identified(AssetId(0), story("Edited"));
    let mut world = World::new();
    let old = entry("tale", RegisteredType::Story, json!({"title": "Tale"}));
    let new = entry("tale", RegisteredType::Story, json!({"title": "Edited"}));
    apply_edit(stories::apply, &mut world, &built, AssetId(0), &old, &new).unwrap();

    let mut cursor = EventCursor::default();
    let events = world
        .events::<StoryReload>()
        .expect("a StoryReload was sent");
    let titles: Vec<_> = events
        .read(&mut cursor)
        .map(|e| e.story.title.clone())
        .collect();
    assert_eq!(titles, ["Edited"]);
}

#[test]
fn a_world_without_a_renderer_refuses_light_and_fog_edits() {
    let mut built = World::new();
    built.push_identified(AssetId(0), DirectionalLight::default());
    let mut world = World::new();
    world.push_identified(AssetId(0), DirectionalLight::default());
    let light = entry("sun", RegisteredType::DirectionalLight, json!({}));
    assert!(
        apply_edit(
            lights::directional,
            &mut world,
            &built,
            AssetId(0),
            &light,
            &light
        )
        .is_err()
    );

    let mut built = World::new();
    built.push_identified(
        AssetId(0),
        VolumetricFog {
            enabled: true,
            ..Default::default()
        },
    );
    let fog = entry(
        "fog",
        RegisteredType::VolumetricFog,
        json!({"enabled": true}),
    );
    assert!(apply_edit(lights::fog, &mut world, &built, AssetId(0), &fog, &fog).is_err());
}

#[test]
fn a_prop_edit_beyond_its_transform_material_and_cutoff_is_refused() {
    let world_built = World::new();
    let mut world = World::new();
    let old = entry("crate", RegisteredType::Prop, json!({"mesh": "box"}));
    let new = entry("crate", RegisteredType::Prop, json!({"mesh": "ball"}));
    let refused = apply_edit(
        props::apply,
        &mut world,
        &world_built,
        AssetId(0),
        &old,
        &new,
    );
    assert_eq!(refused, Err("its `mesh` changed".to_string()));
}

// ProceduralMesh

fn box_args(half: f32) -> serde_json::Value {
    json!({"generator": "box", "half_extents": [half, half, half]})
}

fn one_mesh() -> ProceduralMeshSourceMap {
    let mut map = ProceduralMeshSourceMap::new();
    map.entries.push(ProceduralMeshSourceEntry {
        name: "box_mesh".to_string(),
        args: ProceduralMesh::default(),
        draw_indices: vec![DrawIndex(0), DrawIndex(1)],
    });
    map
}

#[test]
fn a_regenerated_mesh_is_rewritten_in_every_draw() {
    let mut backend = RecordingBackend::default();
    meshes::regenerate(&one_mesh(), 0, &box_args(1.0), &mut backend).unwrap();
    assert_eq!(backend.mesh_updates, [DrawIndex(0), DrawIndex(1)]);
    assert!(backend.static_rebuild_change_counts.is_empty());
}

#[test]
fn a_regenerated_mesh_that_no_longer_fits_rebuilds_the_shared_buffers() {
    let mut backend = RecordingBackend::default();
    backend.geometry_sizes.insert(DrawIndex(0), (1, 1));
    meshes::regenerate(&one_mesh(), 0, &box_args(1.0), &mut backend).unwrap();
    assert!(backend.mesh_updates.is_empty());
    assert_eq!(backend.static_rebuild_change_counts, [2]);
}

#[test]
fn a_regenerated_mesh_the_renderer_refuses_is_reported() {
    let mut rejecting = RecordingBackend::default();
    rejecting.fail_mesh_updates = true;
    assert!(meshes::regenerate(&one_mesh(), 0, &box_args(1.0), &mut rejecting).is_err());

    let mut failing = RecordingBackend::default();
    failing.fail_static_rebuild = true;
    failing.geometry_sizes.insert(DrawIndex(0), (1, 1));
    assert!(meshes::regenerate(&one_mesh(), 0, &box_args(1.0), &mut failing).is_err());
}

#[test]
fn a_mesh_no_draw_shows_has_nothing_to_regenerate() {
    let mut map = one_mesh();
    let mut files = MeshSourceMap::default();
    let built = World::new();
    let mut world = World::new();
    let mesh = entry("unseen", RegisteredType::ProceduralMesh, box_args(1.0));
    let assets = std::slice::from_ref(&mesh);
    let result = meshes::apply(&mut Edit {
        world: &mut world,
        built: &built,
        built_id: AssetId(0),
        live_id: AssetId(0),
        live_ids: LiveIds(&[]),
        old: &mesh,
        new: &mesh,
        assets,
        sources: Some(Sources {
            files: &mut files,
            skinned: &mut SkinnedMeshSourceMap::new(),
            procedural: &mut map,
            textures: &mut TextureSourceMap::new(),
        }),
    });
    assert!(result.is_ok());
}

// A running world with a renderer: the recording surfaces graphics init parks
// on a device that rewrites draws in place, the settings state lighting edits
// go through, and the fog it last pushed.
fn with_renderer(world: &mut World) {
    world.insert_resource(ActiveRenderQueues::new(RenderQueues {
        ops: RenderOps::default(),
        slots: RenderSlots::new(0, true, &[]),
    }));
    world.insert_resource(ActiveDeviceCaps(DeviceCapabilities::ALL));
    world.insert_resource(SettingsSlot::new(SettingsState::for_tests()));
    world.insert_resource(PushedFogSettings(None));
}

// Replay what `world` recorded for its renderer, returning the calls.
fn replayed(world: &mut World) -> Vec<Call> {
    let (calls, mut backend) = recording_backend();
    ActiveRenderQueues::with(world.context().resources, |queues| {
        queues.ops.replay(&mut backend);
    })
    .expect("the queue is parked");
    calls.lock().calls.clone()
}

fn sun(intensity: f32) -> DirectionalLight {
    DirectionalLight {
        intensity,
        ..DirectionalLight::default()
    }
}

#[test]
fn a_light_edit_reaches_the_renderer_with_every_light() {
    let mut built = World::new();
    built.push_identified(AssetId(0), sun(4.0));
    let mut world = World::new();
    world.push_identified(AssetId(0), sun(1.0));
    world.push_identified(AssetId(1), sun(2.0));
    with_renderer(&mut world);
    let light = entry("sun", RegisteredType::DirectionalLight, json!({}));
    apply_edit(
        lights::directional,
        &mut world,
        &built,
        AssetId(0),
        &light,
        &light,
    )
    .unwrap();

    assert_eq!(
        world
            .get_by_id::<DirectionalLight>(AssetId(0))
            .map(|l| l.intensity),
        Some(4.0)
    );
    let pushed: Vec<_> = replayed(&mut world)
        .into_iter()
        .filter_map(|call| match call {
            Call::UpdateDirectionalLights(lights) => Some(lights.len()),
            _ => None,
        })
        .collect();
    assert_eq!(pushed, [2]);
}

fn fog(density: f32) -> VolumetricFog {
    VolumetricFog {
        enabled: true,
        density,
        ..VolumetricFog::default()
    }
}

#[test]
fn a_fog_edit_is_pushed_once_and_an_unchanged_one_is_skipped() {
    let mut built = World::new();
    built.push_identified(AssetId(0), fog(0.5));
    let mut world = World::new();
    world.push_identified(AssetId(0), fog(0.1));
    with_renderer(&mut world);
    let entry = entry("fog", RegisteredType::VolumetricFog, json!({}));
    let push = |world: &mut World| {
        apply_edit(lights::fog, world, &built, AssetId(0), &entry, &entry).unwrap();
        replayed(world)
            .into_iter()
            .filter(|call| matches!(call, Call::UpdateFogSettings(Some(_))))
            .count()
    };

    assert_eq!(push(&mut world), 1);
    let pushed = world.resource::<PushedFogSettings>().and_then(|p| p.0);
    assert_eq!(pushed, resolve_asset(&fog(0.5)));
    assert_eq!(push(&mut world), 0, "the renderer already draws it");
}

#[test]
fn a_material_edit_rewrites_its_row_and_every_draw_of_it() {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    let save = |roughness: f32| {
        let lines = [
            json!(["ProceduralMesh", {"$id": "box", "generator": "box"}]),
            json!(["Material", {"$id": "steel", "roughness": roughness}]),
            json!(["Prop", {"$id": "crate", "mesh": "box", "material": "steel"}]),
        ];
        let text: String = lines
            .iter()
            .flat_map(|l| [l.to_string(), "\n".to_string()])
            .collect();
        std::fs::write(&path, text).unwrap();
        crate::authoring::build_world_and_assets(&path).unwrap()
    };
    let (mut world, old) = save(0.2);
    world
        .start(concinnity_engine::schedule::HEADLESS_SYSTEMS)
        .unwrap();
    let (built, new) = save(0.7);
    let at = |id: &str| {
        AssetId(u32::saturating_from(
            old.iter().position(|a| a.id == id).unwrap(),
        ))
    };
    let (steel, prop) = (at("steel"), at("crate"));
    let entity = world.entity_of(prop).unwrap();
    world.insert(
        entity,
        RenderHandle {
            draws: [DrawIndex(4)].into(),
        },
    );
    with_renderer(&mut world);
    let i = usize::saturating_from(steel.0);
    materials::apply(&mut Edit {
        world: &mut world,
        built: &built,
        built_id: steel,
        live_id: steel,
        live_ids: LiveIds(&[]),
        old: &old[i],
        new: &new[i],
        assets: &new,
        sources: None,
    })
    .unwrap();

    let handle = draw::material_handle(&built, steel).unwrap().index();
    let row = |world: &World| {
        world
            .resource::<MaterialTable>()
            .and_then(|table| table.data_bytes(handle))
            .map(<[u8]>::to_vec)
    };
    assert_eq!(row(&world), row(&built));
    assert!(replayed(&mut world).iter().any(|call| matches!(
        call,
        Call::SetDrawMaterial {
            draw_idx: DrawIndex(4),
            ..
        }
    )));
}

// A prop another entry names stays, since removing it alone would leave the
// reference dangling.
#[test]
fn a_prop_another_entry_names_is_not_removed() {
    let mut world = World::new();
    let entity = world.push_identified(AssetId(0), Transform::default());
    let gone = entry("crate", RegisteredType::Prop, json!({}));
    let assets = [entry(
        "Prop#0",
        RegisteredType::Prop,
        json!({"parent": "crate"}),
    )];
    let refused = props::remove(&mut Removal {
        world: &mut world,
        live_id: AssetId(0),
        old: &gone,
        assets: &assets,
        sources: None,
    });
    assert_eq!(refused, Err("Prop 'Prop#0' names it".to_string()));
    assert!(world.get::<Transform>(entity).is_some());
}

#[test]
fn a_removed_prop_leaves_the_mesh_draw_lists() {
    let mut world = World::new();
    with_renderer(&mut world);
    let entity = world.push_identified(AssetId(0), Transform::default());
    world.insert(
        entity,
        RenderHandle {
            draws: [DrawIndex(0)].into(),
        },
    );
    let mut files = MeshSourceMap::default();
    let mut procedural = one_mesh();
    let gone = entry("Prop#0", RegisteredType::Prop, json!({}));
    props::remove(&mut Removal {
        world: &mut world,
        live_id: AssetId(0),
        old: &gone,
        assets: &[],
        sources: Some(Sources {
            files: &mut files,
            skinned: &mut SkinnedMeshSourceMap::new(),
            procedural: &mut procedural,
            textures: &mut TextureSourceMap::new(),
        }),
    })
    .unwrap();
    assert!(world.entity_of(AssetId(0)).is_none());
    assert!(!procedural.entries[0].draw_indices.contains(&DrawIndex(0)));
}
