//! Live reassignment of a placement's draw slots. A Prop's `material` and
//! `cull_distance` are read once at init: the draw list bakes the material into
//! the GPU draw object and the entity keeps only the handle, so an editor
//! changing either has nothing in the ECS the renderer re-reads. Each function
//! here records the backend call and keeps the entity's renderer component in
//! step, so the running world and its draws agree on what is bound.
//!
//! What a rebuild would show is the standard. A material the world never loaded,
//! a placement drawn from a Model (whose sub-meshes carry their own materials),
//! and a backend that bakes per-object material state at build time are all
//! refused here rather than reported as applied.

use alloc::vec::Vec;
use concinnity_core::math::SaturatingFrom;

use crate::components::{MeshRenderer, ModelRenderer, RenderHandle};
use crate::ecs::asset_id::AssetId;
use crate::ecs::{Entity, MaterialHandle, World};
use crate::gfx::render_types::DrawIndex;
use crate::render::frame::queues::ActiveDeviceCaps;
use crate::render::material_entry::{self, MaterialEntry};
use crate::resource::{MaterialNames, MaterialTable, TextureTable};

use super::{has_queue, with_ops};

/// One draw slot's material as the backend holds it: the GPU uniforms plus the
/// texture-pool slots they sample, and the handle the entity records.
#[derive(Clone, Copy)]
pub struct DrawMaterial {
    // `None` for a placement with no material of its own, which draws the
    // default and is what the entity's renderer then records.
    handle: Option<MaterialHandle>,
    entry: MaterialEntry,
}

impl DrawMaterial {
    /// The handle a placement drawing this material records.
    pub fn handle(&self) -> Option<MaterialHandle> {
        self.handle
    }

    /// What a draw of this material binds.
    pub(super) fn entry(&self) -> MaterialEntry {
        self.entry
    }

    /// Whether swapping this material for `other` is only a per-draw rewrite.
    /// The shader bucket picks the pipeline a draw renders under, whether its
    /// ground shades from the canopy block picks between that bucket and its
    /// Shader's grass variants, and the transparency flags decide at init which
    /// pass draws it; all are baked into structures no per-draw call rebuilds
    /// (the cull's bucket regions hold only the records that can route to
    /// them), so a swap that moves any needs the world rebuilt.
    pub fn swappable_with(&self, other: &Self) -> bool {
        self.entry.shader_bucket == other.entry.shader_bucket
            && self.entry.uniforms.far_field.shades_ground()
                == other.entry.uniforms.far_field.shades_ground()
            && self.entry.uniforms.transparent == other.entry.uniforms.transparent
            && self.entry.uniforms.see_through == other.entry.uniforms.see_through
    }

    /// Whether a draw added at runtime can take this material: it draws in no
    /// pass the backends gather draws for at startup (see-through glass) and
    /// does not shade its ground from the canopy block.
    pub fn plain_pass(&self) -> bool {
        self.entry.uniforms.see_through == 0 && !self.entry.uniforms.far_field.shades_ground()
    }
}

/// Whether the running world can take a draw change: it has a graphics context
/// to record into, and its backend rewrites built draw slots in place.
pub fn is_available(world: &World) -> bool {
    has_queue(world)
        && world
            .resource::<ActiveDeviceCaps>()
            .is_some_and(|caps| caps.0.rewrites_draws)
}

/// The material the `Material` asset interned as `name` resolves to in the
/// running world. `None` when the world loaded no material under that name
/// (only a dev session records their identities, see [`MaterialNames`]) or its
/// record does not decode.
pub fn material(world: &World, name: AssetId) -> Option<DrawMaterial> {
    by_handle(world, material_handle(world, name)?)
}

/// The handle the `Material` asset interned as `name` loaded under, when the
/// running world records material identities.
pub fn material_handle(world: &World, name: AssetId) -> Option<MaterialHandle> {
    let handle = world
        .resource::<MaterialNames>()?
        .0
        .iter()
        .position(|&id| id == name.0)?;
    Some(MaterialHandle::new(u32::saturating_from(handle)))
}

/// The material `entity`'s draw slots currently render with. `None` for an
/// entity the renderer draws from a Model: its materials come from the model's
/// sub-meshes, which the placement's own `material` never reaches.
pub fn drawn_material(world: &World, entity: Entity) -> Option<DrawMaterial> {
    material_of(world, world.get::<MeshRenderer>(entity)?.material)
}

/// The material a mesh placement naming `handle` draws with: the one at that
/// handle, or the default for none. `None` when the handle does not decode.
pub fn material_of(world: &World, handle: Option<MaterialHandle>) -> Option<DrawMaterial> {
    match handle {
        Some(handle) => by_handle(world, handle),
        None => Some(DrawMaterial {
            handle: None,
            entry: MaterialEntry::UNTEXTURED,
        }),
    }
}

/// Bind `material` to every draw slot `entity` owns, and record it on the
/// entity so the world it was drawn from agrees. `false` when the world has
/// nothing to record into or the entity owns no draws.
pub fn apply_material(world: &mut World, entity: Entity, material: DrawMaterial) -> bool {
    let draws = draws_of(world, entity);
    // Asked before the entity is touched: a refused change leaves the world
    // exactly as it was, so the caller's rebuild is what applies it.
    if draws.is_empty() || !is_available(world) {
        return false;
    }
    if let Some(renderer) = world.get_mut::<MeshRenderer>(entity) {
        renderer.material = material.handle;
    }
    let entry = material.entry;
    with_ops(world, |ops| {
        for draw in draws {
            ops.record(move |backend| {
                backend.set_draw_material(
                    draw,
                    entry.uniforms,
                    entry.albedo_slot,
                    entry.normal_map_slot,
                );
            });
        }
    })
    .is_some()
}

/// Set the view-distance cutoff of every draw slot `entity` owns. Unlike a
/// material, this reaches a model-backed placement too: the cutoff is the
/// placement's own, applied to each of its sub-mesh draws.
pub fn apply_cull_distance(world: &mut World, entity: Entity, cull_distance: f32) -> bool {
    let draws = draws_of(world, entity);
    if draws.is_empty() || !is_available(world) {
        return false;
    }
    if let Some(renderer) = world.get_mut::<MeshRenderer>(entity) {
        renderer.cull_distance = cull_distance;
    } else if let Some(renderer) = world.get_mut::<ModelRenderer>(entity) {
        renderer.cull_distance = cull_distance;
    }
    with_ops(world, |ops| {
        for draw in draws {
            ops.record(move |backend| {
                backend.set_draw_cull_distance(draw, cull_distance);
            });
        }
    })
    .is_some()
}

// The material at `handle`, decoded from the running world's table by the same
// translation the draw list ran at init.
fn by_handle(world: &World, handle: MaterialHandle) -> Option<DrawMaterial> {
    let mat = world
        .resource::<MaterialTable>()?
        .material(handle.index())?;
    let textures = world
        .resource::<TextureTable>()
        .map_or(0, TextureTable::len);
    Some(DrawMaterial {
        handle: Some(handle),
        entry: material_entry::of(handle, &mat, textures).ok()?,
    })
}

// The backend draw slots the entity owns; empty for an entity the renderer
// never gave one (nothing drawable, or a world with no graphics).
fn draws_of(world: &World, entity: Entity) -> Vec<DrawIndex> {
    world
        .get::<RenderHandle>(entity)
        .map_or_default(|h| h.draws.to_vec())
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::super::test_support::Fixture;
    use super::*;
    use crate::components::Material;
    use crate::ecs::{ShaderHandle, TextureHandle};
    use crate::gfx::render_types;
    use crate::render::backend::DeviceCapabilities;
    use crate::render::backend::recording::Call;
    use crate::resource::ResourceEntry;

    fn entry(m: &Material) -> ResourceEntry {
        ResourceEntry {
            payload: None,
            baked: Vec::new(),
            data_bytes: postcard::to_allocvec(m).expect("serializes"),
        }
    }

    // Two materials: "steel" at handle 0 and "glass" at handle 1, the latter
    // transparent so a swap between them is not a per-draw rewrite.
    fn fixture_with(caps: DeviceCapabilities) -> Fixture {
        let steel = Material {
            roughness: 0.5,
            albedo: Some(TextureHandle::new(1)),
            ..Default::default()
        };
        let glass = Material {
            transparent: true,
            ..Default::default()
        };
        let mut world = World::new();
        world.insert_resource(ActiveDeviceCaps(caps));
        world.insert_resource(MaterialTable(vec![entry(&steel), entry(&glass)]));
        world.insert_resource(MaterialNames(vec![10, 20]));
        world.insert_resource(TextureTable(vec![
            ResourceEntry::default(),
            ResourceEntry::default(),
        ]));
        Fixture::new(world)
    }

    fn fixture() -> Fixture {
        fixture_with(DeviceCapabilities::ALL)
    }

    // Give `entity` two draw slots.
    fn placed(f: &mut Fixture, entity: Entity, first: u32) -> Entity {
        f.world.insert(
            entity,
            RenderHandle {
                draws: [DrawIndex(first), DrawIndex(first + 1)].into(),
            },
        );
        entity
    }

    fn prop(f: &mut Fixture, material: Option<MaterialHandle>) -> Entity {
        let entity = f.world.push(MeshRenderer {
            material,
            cull_distance: 10.0,
            ..Default::default()
        });
        placed(f, entity, 3)
    }

    // A world with no renderer takes nothing, and says so rather than
    // pretending: that is the signal the caller rebuilds on.
    #[test]
    fn a_world_without_a_renderer_takes_nothing() {
        let mut world = World::new();
        let entity = world.push(MeshRenderer::default());
        assert!(!is_available(&world));
        assert!(material(&world, AssetId(10)).is_none());
        assert!(!apply_cull_distance(&mut world, entity, 5.0));
    }

    // A backend that bakes per-object material state at build time would keep
    // drawing the old material, so the seam is closed there.
    #[test]
    fn a_backend_that_bakes_its_draws_takes_nothing() {
        let mut f = fixture_with(DeviceCapabilities {
            rewrites_draws: false,
            ..DeviceCapabilities::ALL
        });
        let entity = prop(&mut f, None);
        assert!(!is_available(&f.world));
        let steel = material(&f.world, AssetId(10)).expect("the table still decodes");
        assert!(!apply_material(&mut f.world, entity, steel));
        assert!(f.replay().is_empty());
        assert!(
            f.world
                .get::<MeshRenderer>(entity)
                .and_then(|r| r.material)
                .is_none(),
            "a refused change leaves the entity as it was"
        );
    }

    // A named material decodes to the entry its args describe; a name the
    // world never loaded resolves to nothing.
    #[test]
    fn a_named_material_resolves_through_the_running_world() {
        let f = fixture();
        let steel = material(&f.world, AssetId(10)).expect("steel is loaded");
        assert_eq!(steel.entry.uniforms.roughness, 0.5);
        assert_eq!(steel.entry.albedo_slot, 1);
        assert_eq!(steel.handle, Some(MaterialHandle::new(0)));
        assert!(material(&f.world, AssetId(99)).is_none());
    }

    // The swap reaches every draw slot the placement owns, and the entity
    // records the new handle so the next edit compares against it.
    #[test]
    fn a_material_swap_reaches_every_draw_slot() {
        let mut f = fixture();
        let entity = prop(&mut f, None);
        let steel = material(&f.world, AssetId(10)).expect("steel is loaded");
        assert!(apply_material(&mut f.world, entity, steel));
        let draw = |i| Call::SetDrawMaterial {
            draw_idx: DrawIndex(i),
            texture_slot: 1,
            normal_map_slot: render_types::NO_NORMAL_MAP_SLOT,
        };
        assert_eq!(f.replay(), vec![draw(3), draw(4)]);
        assert_eq!(
            f.world.get::<MeshRenderer>(entity).and_then(|r| r.material),
            Some(MaterialHandle::new(0))
        );
    }

    #[test]
    fn a_cull_distance_change_reaches_every_draw_slot() {
        let mut f = fixture();
        let entity = prop(&mut f, None);
        assert!(apply_cull_distance(&mut f.world, entity, 40.0));
        assert_eq!(
            f.replay(),
            vec![
                Call::SetDrawCullDistance(DrawIndex(3), 40.0),
                Call::SetDrawCullDistance(DrawIndex(4), 40.0),
            ]
        );
        assert_eq!(
            f.world.get::<MeshRenderer>(entity).map(|r| r.cull_distance),
            Some(40.0)
        );
    }

    // The cutoff is the placement's own, so a model-backed one carries it to
    // every sub-mesh draw even though its materials are out of reach.
    #[test]
    fn a_model_backed_placement_takes_the_cull_distance() {
        let mut f = fixture();
        let model = f.world.push(ModelRenderer {
            cull_distance: 10.0,
            ..Default::default()
        });
        let entity = placed(&mut f, model, 5);
        assert!(apply_cull_distance(&mut f.world, entity, 25.0));
        assert_eq!(
            f.replay(),
            vec![
                Call::SetDrawCullDistance(DrawIndex(5), 25.0),
                Call::SetDrawCullDistance(DrawIndex(6), 25.0),
            ]
        );
        assert_eq!(
            f.world
                .get::<ModelRenderer>(entity)
                .map(|r| r.cull_distance),
            Some(25.0)
        );
    }

    // An entity the renderer gave no draw slots has nothing to bind to.
    #[test]
    fn an_entity_with_no_draws_takes_nothing() {
        let mut f = fixture();
        let entity = f.world.push(MeshRenderer::default());
        let steel = material(&f.world, AssetId(10)).expect("steel is loaded");
        assert!(!apply_material(&mut f.world, entity, steel));
        assert!(f.replay().is_empty());
    }

    // What the placement draws with now: its own material, or the default when
    // it names none. A model-backed placement has no per-placement material at
    // all.
    #[test]
    fn the_drawn_material_follows_the_renderer() {
        let mut f = fixture();
        let bare = prop(&mut f, None);
        assert!(
            drawn_material(&f.world, bare)
                .expect("a mesh placement always draws with something")
                .handle
                .is_none()
        );
        let glassy = prop(&mut f, Some(MaterialHandle::new(1)));
        assert_eq!(
            drawn_material(&f.world, glassy).expect("glass").handle,
            Some(MaterialHandle::new(1))
        );
        let model_backed = f.world.push(ModelRenderer::default());
        assert!(drawn_material(&f.world, model_backed).is_none());
    }

    // A swap that moves the shader bucket or the transparency flags changes
    // structures built at init, which no per-draw call rebuilds.
    #[test]
    fn a_swap_across_pass_or_pipeline_is_not_expressible() {
        let f = fixture();
        let steel = material(&f.world, AssetId(10)).expect("steel");
        let glass = material(&f.world, AssetId(20)).expect("glass");
        assert!(steel.swappable_with(&steel));
        assert!(
            !steel.swappable_with(&glass),
            "opaque to transparent moves the pass"
        );

        let mut shaded = steel;
        shaded.entry.shader_bucket = 2;
        assert!(!steel.swappable_with(&shaded), "the pipeline moves");
    }

    // A swap onto or off a ground shading from the canopy block moves the draw
    // between its Shader's bucket and the Shader's grass variants, under the
    // default Shader and a world one alike; between two such grounds it stays.
    #[test]
    fn a_swap_across_the_grass_variants_is_not_expressible() {
        use crate::gfx::render_types::FarFieldTint;
        let f = fixture();
        let steel = material(&f.world, AssetId(10)).expect("steel");
        for bucket in [0, 2] {
            let mut plain = steel;
            plain.entry.shader_bucket = bucket;
            let mut ground = plain;
            ground.entry.uniforms.far_field = FarFieldTint::of(1 << 8);
            let mut covers = plain;
            covers.entry.uniforms.far_field = FarFieldTint::of(1 << 16);
            assert!(
                !plain.swappable_with(&ground),
                "bucket {bucket}: onto the variants"
            );
            assert!(!ground.swappable_with(&plain), "bucket {bucket}: off them");
            assert!(
                ground.swappable_with(&covers),
                "bucket {bucket}: within them"
            );
        }
    }

    // A material whose texture reference points past the pool is a corrupt
    // build; nothing is bound rather than a garbage slot.
    #[test]
    fn a_material_referencing_a_missing_texture_declines() {
        let mut f = fixture();
        let broken = Material {
            albedo: Some(TextureHandle::new(9)),
            ..Default::default()
        };
        f.world.insert_resource(MaterialTable(vec![entry(&broken)]));
        f.world.insert_resource(MaterialNames(vec![10]));
        assert!(material(&f.world, AssetId(10)).is_none());
    }

    // The shader bucket travels with the material, so the swappability check
    // reads what the world compiled rather than a default.
    #[test]
    fn the_shader_reference_travels_with_the_material() {
        let mut f = fixture();
        let shaded = Material {
            shader: Some(ShaderHandle::new(3)),
            ..Default::default()
        };
        f.world.insert_resource(MaterialTable(vec![entry(&shaded)]));
        f.world.insert_resource(MaterialNames(vec![10]));
        let found = material(&f.world, AssetId(10)).expect("decodes");
        assert_eq!(found.entry.shader_bucket, 3);
    }
}
