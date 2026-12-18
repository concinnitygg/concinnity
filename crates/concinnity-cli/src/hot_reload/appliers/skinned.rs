//! An added `SkinnedMesh` joins the skinned set the renderer draws, in the
//! slots it reserved for live edits. An added `Animation` or `AnimationGraph`
//! goes to the animation system, which plays it on a mesh already running or
//! one added beside it.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::{Animation, AnimationGraph};
use concinnity_engine::ecs::{AssetFields, ComponentSlot, SkinnedMeshHandle};
use concinnity_engine::render::live_preview::skinned;
use concinnity_engine::render::world_load::skinned::decode_skinned_mesh;
use concinnity_engine::render::world_load::source_maps::skinned_mesh_source_map;
use concinnity_engine::simulation::animation::skinned_mesh_map::SkinnedMeshSkinIndex;
use concinnity_engine::simulation::animation::{AnimationSystem, install_added};

use super::Addition;
use crate::hot_reload::handle_order;

pub(super) fn add_mesh(add: &mut Addition<'_>) -> Result<(), String> {
    let handle = handle_order::handle_of(add.assets, usize::saturating_from(add.built_id.0))
        .ok_or("the saved world did not load it")?;
    let handle = SkinnedMeshHandle::new(u32::saturating_from(handle));
    let mut geometry = decode_skinned_mesh(&mut add.built.context(), handle)?;
    geometry.name_id = add.live_id;
    let mut prepared = skinned::prepare(add.world, &geometry).map_err(|e| e.to_string())?;
    let backend = crate::api::handoff::render_handoff(add.world)
        .backend
        .ok_or("no renderer to draw it")?;
    prepared
        .append(backend)
        .map_err(|e| format!("the renderer did not take it: {e}"))?;
    if let Some(sources) = add.sources.as_mut() {
        let geometry = std::slice::from_ref(&geometry);
        sources.track_skinned(skinned_mesh_source_map(geometry, prepared.assembly()));
    }
    prepared.admit(add.world, &geometry);
    // The animation verbs name a mesh through the system's own index.
    install_added(add.world);
    Ok(())
}

pub(super) fn add_clip(add: &mut Addition<'_>) -> Result<(), String> {
    let clip: Animation = add.component()?;
    let target = clip.target;
    play(add, target, clip)
}

pub(super) fn add_graph(add: &mut Addition<'_>) -> Result<(), String> {
    let graph: AnimationGraph = add.component()?;
    let target = graph.target;
    play(add, target, graph)
}

// Give `component`, which animates `target`, to the running animation system.
fn play<C: ComponentSlot + AssetFields>(
    add: &mut Addition<'_>,
    target: Option<SkinnedMeshHandle>,
    component: C,
) -> Result<(), String> {
    let target = target.ok_or("it animates no mesh")?;
    let running = add
        .world
        .resource::<SkinnedMeshSkinIndex>()
        .is_some_and(|skins| target.index() < skins.0.len());
    if !running {
        return Err("the running world has no such mesh".to_string());
    }
    if add.world.system::<AnimationSystem>().is_none() {
        return Err("the running world plays no animations".to_string());
    }
    add.world.push_identified(add.live_id, component);
    install_added(add.world);
    Ok(())
}
