use alloc::vec;

use super::super::test_support::Fixture;
use super::*;
use crate::components::{Children, Material, Model};
use crate::ecs::{MaterialHandle, MeshHandle, Ref};
use crate::render::backend::DeviceCapabilities;
use crate::render::backend::recording::Call;
use crate::render::frame::queues::ActiveDeviceCaps;
use crate::resource::{MaterialNames, MaterialTable, ResourceEntry, TextureTable};

fn entry(m: &Material) -> ResourceEntry {
    ResourceEntry {
        payload: None,
        baked: Vec::new(),
        data_bytes: postcard::to_allocvec(m).expect("serializes"),
    }
}

const STEEL: MaterialHandle = MaterialHandle::new(0);
const GLASS: MaterialHandle = MaterialHandle::new(1);
const PANE: MaterialHandle = MaterialHandle::new(2);
const BOX: MeshHandle = MeshHandle::new(0);

// Three materials, the second transparent and the third see-through glass, and
// a texture pool for them.
fn world_with(caps: DeviceCapabilities) -> World {
    let mut world = World::new();
    world.insert_resource(ActiveDeviceCaps(caps));
    world.insert_resource(MaterialTable(vec![
        entry(&Material::default()),
        entry(&Material {
            transparent: true,
            ..Default::default()
        }),
        entry(&Material {
            transparent: true,
            see_through: true,
            ..Default::default()
        }),
    ]));
    world.insert_resource(MaterialNames(vec![10, 20, 30]));
    world.insert_resource(TextureTable(vec![ResourceEntry::default()]));
    world
}

fn fixture() -> Fixture {
    Fixture::new(world_with(DeviceCapabilities::ALL))
}

fn box_prop(material: Option<MaterialHandle>, x: f32) -> Prop {
    Prop {
        mesh: Some(BOX),
        material,
        position: [x, 0.0, 0.0],
        ..Default::default()
    }
}

// A placed prop drawing `prop`'s mesh from the slots starting at `first`.
fn placed(world: &mut World, prop: &Prop, first: u32) -> Entity {
    let entity = world.spawn();
    decompose::place(&mut world.context(), entity, prop);
    world.insert(
        entity,
        RenderHandle {
            draws: [DrawIndex(first), DrawIndex(first + 1)].into(),
        },
    );
    entity
}

#[test]
fn the_template_shows_the_same_mesh_and_is_drawn() {
    let mut world = World::new();
    let other = Prop {
        mesh: Some(MeshHandle::new(1)),
        ..Default::default()
    };
    placed(&mut world, &other, 0);
    let hidden = placed(&mut world, &box_prop(None, 0.0), 2);
    world.insert(hidden, Hidden);
    let shown = placed(&mut world, &box_prop(Some(STEEL), 0.0), 4);
    assert_eq!(template(&world, &box_prop(None, 1.0)), Some(shown));
    assert_eq!(
        template(&world, &Prop::default()),
        None,
        "a prop with no mesh"
    );
}

#[test]
fn a_model_template_shows_the_same_model() {
    let mut world = World::new();
    let chair = Prop {
        model: Some(Ref::<Model>::new(AssetId(7))),
        ..Default::default()
    };
    let entity = placed(&mut world, &chair, 0);
    assert_eq!(template(&world, &chair), Some(entity));
    let table = Prop {
        model: Some(Ref::<Model>::new(AssetId(8))),
        ..Default::default()
    };
    assert_eq!(template(&world, &table), None);
}

// The copy draws from new slots cloned off the template's, at its own
// transform, and is placed and identified like a loaded prop.
#[test]
fn an_added_prop_copies_the_template_draws() {
    let mut f = fixture();
    let template = placed(&mut f.world, &box_prop(None, 0.0), 3);
    let prop = box_prop(None, 5.0);
    let (id, entity) = add_prop(&mut f.world, &prop, template, Some(AssetId(42))).unwrap();
    assert_eq!(id, AssetId(42));
    assert_eq!(f.world.entity_of(id), Some(entity));
    assert_eq!(
        f.world.get::<Transform>(entity).map(|t| t.position),
        Some([5.0, 0.0, 0.0])
    );
    assert!(f.world.get::<PropInstance>(entity).is_some());
    let clone = |src, new_idx| Call::CloneStaticDrawObject {
        src: DrawIndex(src),
        new_idx: DrawIndex(new_idx),
    };
    assert_eq!(f.replay(), vec![clone(3, 0), clone(4, 1)]);
    assert_eq!(
        f.world
            .get::<RenderHandle>(entity)
            .map(|h| h.draws.to_vec()),
        Some(vec![DrawIndex(0), DrawIndex(1)])
    );
}

#[test]
fn an_added_prop_without_an_id_is_minted_one() {
    let mut f = fixture();
    let template = placed(&mut f.world, &box_prop(None, 0.0), 3);
    let (id, entity) = add_prop(&mut f.world, &box_prop(None, 1.0), template, None).unwrap();
    assert!(id.is_minted());
    assert_eq!(f.world.entity_of(id), Some(entity));
}

// The copies take the prop's own material and cutoff after the clone.
#[test]
fn an_added_prop_rewrites_its_material_and_cutoff_onto_the_copies() {
    let mut f = fixture();
    let template = placed(&mut f.world, &box_prop(None, 0.0), 3);
    let prop = Prop {
        cull_distance: 30.0,
        ..box_prop(Some(STEEL), 1.0)
    };
    let (_, entity) = add_prop(&mut f.world, &prop, template, None).unwrap();
    let calls = f.replay();
    assert_eq!(calls.len(), 6, "{calls:?}");
    assert!(matches!(calls[2], Call::SetDrawMaterial { draw_idx, .. } if draw_idx == DrawIndex(0)));
    assert_eq!(calls[5], Call::SetDrawCullDistance(DrawIndex(1), 30.0));
    assert_eq!(
        f.world.get::<MeshRenderer>(entity).and_then(|r| r.material),
        Some(STEEL)
    );
}

#[test]
fn a_refused_prop_touches_nothing() {
    let mut f = fixture();
    let template = placed(&mut f.world, &box_prop(None, 0.0), 3);
    let entities = f.world.query::<PropInstance>().count();
    let parented = Prop {
        parent: Some(Ref::new(AssetId(1))),
        ..box_prop(None, 0.0)
    };
    let cases = [
        (box_prop(Some(GLASS), 0.0), PlacementError::OtherPass),
        (
            box_prop(Some(MaterialHandle::new(9)), 0.0),
            PlacementError::UnknownMaterial,
        ),
        (parented, PlacementError::Parented),
    ];
    for (prop, error) in cases {
        assert_eq!(add_prop(&mut f.world, &prop, template, None), Err(error));
    }
    assert_eq!(
        add_prop(
            &mut f.world,
            &box_prop(None, 0.0),
            template,
            Some(AssetId(5))
        )
        .map(|(id, _)| id),
        Ok(AssetId(5))
    );
    f.replay();
    f.clear();
    assert_eq!(
        add_prop(
            &mut f.world,
            &box_prop(None, 0.0),
            template,
            Some(AssetId(5))
        ),
        Err(PlacementError::IdTaken)
    );
    assert!(f.replay().is_empty());
    assert_eq!(f.world.query::<PropInstance>().count(), entities + 1);
}

// A backend that bakes its draws can still clone them, but not rewrite them.
#[test]
fn a_backend_that_bakes_its_draws_takes_only_exact_copies() {
    let mut f = Fixture::new(world_with(DeviceCapabilities {
        rewrites_draws: false,
        ..DeviceCapabilities::ALL
    }));
    let template = placed(&mut f.world, &box_prop(None, 0.0), 3);
    assert_eq!(
        add_prop(&mut f.world, &box_prop(Some(STEEL), 0.0), template, None),
        Err(PlacementError::CannotRewrite)
    );
    assert!(add_prop(&mut f.world, &box_prop(None, 2.0), template, None).is_ok());
}

#[test]
fn a_world_without_a_renderer_adds_nothing() {
    let mut world = world_with(DeviceCapabilities::ALL);
    let template = placed(&mut world, &box_prop(None, 0.0), 3);
    assert_eq!(
        add_prop(&mut world, &box_prop(None, 0.0), template, None),
        Err(PlacementError::NoRenderer)
    );
}

fn placed_mesh() -> PlacedMesh {
    PlacedMesh {
        vertex_offset: 0,
        vertex_count: 3,
        index_offset: 0,
        index_count: 3,
        lod_alternates: Vec::new(),
        bounds: None,
    }
}

fn part(material: Option<MaterialHandle>) -> DrawnPart {
    DrawnPart {
        mesh: placed_mesh(),
        material,
    }
}

// A prop drawing a mesh placed for it gets one draw of its own, under its
// material's Shader bucket, and is placed and identified like a copy.
#[test]
fn a_prop_drawing_a_placed_mesh_gets_a_draw_of_its_own() {
    let mut f = fixture();
    let prop = box_prop(Some(GLASS), 4.0);
    let (id, entity) =
        add_prop_drawing(&mut f.world, &prop, &[part(Some(GLASS))], Some(AssetId(7)))
            .expect("added");
    assert_eq!(id, AssetId(7));
    assert_eq!(f.world.entity_of(id), Some(entity));
    assert_eq!(
        f.world.get::<MeshRenderer>(entity).map(|r| r.material),
        Some(Some(GLASS))
    );
    let draws = f
        .world
        .get::<RenderHandle>(entity)
        .expect("drawn")
        .draws
        .clone();
    assert_eq!(draws.len(), 1);
    assert_eq!(
        f.replay(),
        vec![Call::AddMeshDraw {
            new_idx: draws[0],
            shader_bucket: 0,
        }]
    );
}

// A prop drawing a model gets a draw per sub-mesh, each under its own material.
#[test]
fn a_prop_drawing_a_model_gets_a_draw_per_part() {
    let mut f = fixture();
    let prop = Prop {
        model: Some(Ref::new(AssetId(2))),
        mesh: None,
        ..Default::default()
    };
    let (_, entity) = add_prop_drawing(&mut f.world, &prop, &[part(Some(STEEL)), part(None)], None)
        .expect("added");
    assert_eq!(
        f.world.get::<ModelRenderer>(entity).map(|r| r.model),
        Some(AssetId(2))
    );
    let draws = f
        .world
        .get::<RenderHandle>(entity)
        .expect("drawn")
        .draws
        .clone();
    assert_eq!(draws.len(), 2);
    assert_eq!(
        f.replay(),
        draws
            .iter()
            .map(|&new_idx| Call::AddMeshDraw {
                new_idx,
                shader_bucket: 0,
            })
            .collect::<Vec<_>>()
    );
}

#[test]
fn a_prop_drawing_a_placed_mesh_is_refused_what_a_copy_is() {
    let mut f = fixture();
    let parented = Prop {
        parent: Some(Ref::new(AssetId(1))),
        ..box_prop(None, 0.0)
    };
    let plain = box_prop(None, 0.0);
    for (prop, material, why) in [
        (&parented, None, PlacementError::Parented),
        (
            &plain,
            Some(MaterialHandle::new(9)),
            PlacementError::UnknownMaterial,
        ),
        (&plain, Some(PANE), PlacementError::OtherPass),
    ] {
        assert_eq!(check_drawing(&f.world, prop, [material], None), Err(why));
        assert_eq!(
            add_prop_drawing(&mut f.world, prop, &[part(material)], None),
            Err(why)
        );
    }
    // One refused part refuses the whole prop.
    assert_eq!(
        add_prop_drawing(&mut f.world, &plain, &[part(None), part(Some(PANE))], None),
        Err(PlacementError::OtherPass)
    );
    assert!(f.replay().is_empty());
    let mut bare = World::new();
    assert_eq!(
        add_prop_drawing(&mut bare, &plain, &[part(None)], None),
        Err(PlacementError::NoRenderer)
    );
}

#[test]
fn a_removed_prop_retires_its_subtree_draws() {
    let mut f = fixture();
    let parent = placed(&mut f.world, &box_prop(None, 0.0), 3);
    let child = placed(&mut f.world, &box_prop(None, 0.0), 7);
    f.world.insert(parent, Children([child].into()));
    let mut retired = remove(&mut f.world, parent).unwrap();
    retired.sort_unstable();
    let slots = [3, 4, 7, 8].map(DrawIndex);
    assert_eq!(retired, slots);
    let mut calls = f.replay();
    calls.sort_by_key(|c| alloc::format!("{c:?}"));
    assert_eq!(calls, slots.map(Call::RetireDrawObject));
    assert!(f.world.get::<Transform>(parent).is_none());
    assert!(f.world.get::<Transform>(child).is_none());
}

#[test]
fn without_a_renderer_only_a_prop_with_no_draws_is_removed() {
    let mut world = World::new();
    let drawn = placed(&mut world, &box_prop(None, 0.0), 3);
    assert_eq!(remove(&mut world, drawn), Err(PlacementError::NoRenderer));
    assert!(world.get::<Transform>(drawn).is_some());
    let bare = world.spawn();
    decompose::place(&mut world.context(), bare, &Prop::default());
    assert_eq!(remove(&mut world, bare), Ok(Vec::new()));
    assert!(world.get::<Transform>(bare).is_none());
}
