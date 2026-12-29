//! An added `PointLight`, `SpotLight` or `RectAreaLight`, which takes the room
//! the renderer's light tables reserved for lights added live.

use concinnity_engine::render::live_preview::lights::{self, LocalLight};

use super::Addition;

pub(super) fn add_point(add: &mut Addition<'_>) -> Result<(), String> {
    let light = LocalLight::Point(add.component()?);
    push(add, light)
}

pub(super) fn add_spot(add: &mut Addition<'_>) -> Result<(), String> {
    let light = LocalLight::Spot(add.component()?);
    push(add, light)
}

pub(super) fn add_area(add: &mut Addition<'_>) -> Result<(), String> {
    let light = LocalLight::Area(add.component()?);
    push(add, light)
}

fn push(add: &mut Addition<'_>, light: LocalLight) -> Result<(), String> {
    lights::add(add.world, add.live_id, light).map_err(|e| e.to_string())
}
