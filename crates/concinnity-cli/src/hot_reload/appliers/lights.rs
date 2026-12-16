//! Edited `DirectionalLight` and `VolumetricFog` entries, which the renderer
//! packed at load and takes again whole.

use concinnity_engine::components::{DirectionalLight, VolumetricFog};
use concinnity_engine::ecs::World;
use concinnity_engine::render::environment::volumetric_fog::{PushedFogSettings, resolve_asset};
use concinnity_engine::settings::live_lighting;

use super::Edit;

pub(super) fn directional(edit: &mut Edit<'_>) -> Result<(), String> {
    if !live_lighting::is_available(edit.world) {
        return Err("the renderer cannot take new lights".to_string());
    }
    let light: DirectionalLight = edit
        .live_ids
        .component(edit.built, edit.built_id)
        .ok_or("the saved world has no such light")?;
    *edit
        .world
        .get_mut_by_id::<DirectionalLight>(edit.live_id)
        .ok_or("the running world has no such light")? = light;
    let lights: Vec<DirectionalLight> = edit.world.query::<DirectionalLight>().copied().collect();
    if live_lighting::apply_directional_lights(edit.world, &lights) {
        Ok(())
    } else {
        Err("the renderer did not take the lights".to_string())
    }
}

// The first declared fog is the one the renderer draws.
pub(super) fn fog(edit: &mut Edit<'_>) -> Result<(), String> {
    let fog = edit.built.query::<VolumetricFog>().next();
    let settings = fog.and_then(resolve_asset);
    if pushed_fog(edit.world).is_some_and(|pushed| pushed.0 == settings) {
        return Ok(());
    }
    if !live_lighting::apply_fog(edit.world, fog) {
        return Err("the renderer cannot take it without a restart".to_string());
    }
    if let Some(pushed) = pushed_fog(edit.world) {
        pushed.0 = settings;
    }
    Ok(())
}

// The fog settings last sent to the renderer.
fn pushed_fog(world: &mut World) -> Option<&mut PushedFogSettings> {
    crate::api::handoff::render_handoff(world).fog
}
