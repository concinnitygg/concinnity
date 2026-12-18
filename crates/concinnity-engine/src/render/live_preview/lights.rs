//! Local lights added to a running world. The renderer's light tables are
//! sized at init, so one added live lands in the room they reserved, and the
//! world's whole set is packed and sent again.

use core::fmt;

use crate::components::{PointLight, RectAreaLight, SpotLight};
use crate::ecs::World;
use crate::ecs::asset_id::AssetId;
use crate::render::backend::RenderBackend;
use crate::render::frame::extract::lights::gather_lights_with;
use crate::render::light::capacity::LightCapacity;

use super::{frame_moved, has_queue, with_ops};

/// The lights a world that takes live edits reserves room for past its own.
/// Fewer when the tables would otherwise outgrow what the shaders address.
pub const LIGHT_HEADROOM: LightCapacity = LightCapacity {
    local: 64,
    area: 8,
    spot_slices: 4,
};

/// The room the renderer's light tables have, published by graphics init for a
/// world that takes live edits, so a light added live knows whether it fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LightTableRoom(pub LightCapacity);

impl LightTableRoom {
    /// The room in the tables `backend` built, whatever init asked it for, or
    /// `None` when it draws no scene to light.
    pub fn built(backend: &dyn RenderBackend) -> Option<Self> {
        backend.scene().map(|scene| Self(scene.lights.capacity()))
    }
}

/// A light the clustered forward pass reads.
#[derive(Debug, Clone)]
pub enum LocalLight {
    /// A point light.
    Point(PointLight),
    /// A spot light.
    Spot(SpotLight),
    /// A rectangular area light.
    Area(RectAreaLight),
}

/// Why a light cannot be added live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddError {
    /// The world has no renderer that takes live edits.
    NoRenderer,
    /// The light tables have no room left for it.
    NoRoom,
    /// The world moved to another simulated frame, so the light's authored
    /// position is not where the running world would put it.
    FrameMoved,
}

impl fmt::Display for AddError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoRenderer => "no renderer to light with it",
            Self::NoRoom => "the renderer has no room left for it",
            Self::FrameMoved => "the running world's frame has moved since it started",
        })
    }
}

/// Add `light` to the running world as the asset `id`. A refused light leaves
/// the world untouched.
///
/// # Errors
///
/// Returns why the light cannot be added live.
pub fn add(world: &mut World, id: AssetId, light: LocalLight) -> Result<(), AddError> {
    let room = world.resource::<LightTableRoom>().map(|room| room.0);
    let Some(room) = room.filter(|_| has_queue(world)) else {
        return Err(AddError::NoRenderer);
    };
    if frame_moved(world) {
        return Err(AddError::FrameMoved);
    }
    // The ambient scale rides the uniforms but is not part of what is sent.
    let (data, uniforms) = gather_lights_with(&world.context(), 0.0, Some(&light));
    if !room.holds(&data) {
        return Err(AddError::NoRoom);
    }
    with_ops(world, |ops| {
        ops.record_with(move |backend, out| {
            if let Err(e) = backend.set_local_lights(&data, &uniforms) {
                tracing::error!("adding a local light: {e}");
                out.note(&e);
            }
        });
    })
    .ok_or(AddError::NoRenderer)?;
    match light {
        LocalLight::Point(light) => world.push_identified(id, light),
        LocalLight::Spot(light) => world.push_identified(id, light),
        LocalLight::Area(light) => world.push_identified(id, light),
    };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment::planet::FrameRebases;
    use crate::render::live_preview::test_support::Fixture;

    fn lit(room: LightCapacity) -> Fixture {
        let mut world = World::new();
        world.push(PointLight::default());
        world.insert_resource(LightTableRoom(room));
        Fixture::new(world)
    }

    fn room(local: usize, spot_slices: usize) -> LightCapacity {
        LightCapacity {
            local,
            area: 0,
            spot_slices,
        }
    }

    #[test]
    fn an_added_light_joins_the_world_while_the_tables_have_room() {
        let mut fx = lit(room(2, 0));
        let point = || LocalLight::Point(PointLight::default());
        assert_eq!(add(&mut fx.world, AssetId(7), point()), Ok(()));
        assert!(fx.world.get_by_id::<PointLight>(AssetId(7)).is_some());

        assert_eq!(
            add(&mut fx.world, AssetId(8), point()),
            Err(AddError::NoRoom)
        );
        assert_eq!(fx.world.query::<PointLight>().count(), 2, "left as it was");
    }

    // The tables a backend built decide, not what init asked it to reserve.
    #[test]
    fn a_backend_with_less_room_than_the_headroom_refuses_the_light() {
        let (_, backend) = crate::render::backend::recording::recording_backend();
        assert_eq!(LightTableRoom::built(&backend), None, "no scene to light");
        let built = LightTableRoom::built(&backend.with_scene()).expect("a scene");
        assert!(built.0.local < LIGHT_HEADROOM.local);
        let mut fx = lit(built.0);
        assert_eq!(
            add(
                &mut fx.world,
                AssetId(7),
                LocalLight::Point(PointLight::default())
            ),
            Err(AddError::NoRoom)
        );
        assert_eq!(fx.world.query::<PointLight>().count(), 1, "left as it was");
    }

    #[test]
    fn a_shadowed_spot_needs_a_slice_and_an_area_light_a_row() {
        let mut fx = lit(room(8, 0));
        let shadowed = SpotLight {
            cast_shadows: true,
            ..Default::default()
        };
        let plain = SpotLight {
            cast_shadows: false,
            ..Default::default()
        };
        assert_eq!(
            add(&mut fx.world, AssetId(1), LocalLight::Spot(shadowed)),
            Err(AddError::NoRoom)
        );
        assert_eq!(
            add(&mut fx.world, AssetId(1), LocalLight::Spot(plain)),
            Ok(())
        );
        let area = LocalLight::Area(RectAreaLight::default());
        assert_eq!(add(&mut fx.world, AssetId(2), area), Err(AddError::NoRoom));
    }

    #[test]
    fn a_world_without_a_renderer_or_in_a_moved_frame_takes_no_light() {
        let light = || LocalLight::Point(PointLight::default());
        assert_eq!(
            add(&mut World::new(), AssetId(1), light()),
            Err(AddError::NoRenderer)
        );
        let mut fx = lit(room(8, 0));
        let mut rebases = FrameRebases::default();
        rebases.push(crate::environment::planet::Rebase::IDENTITY);
        fx.world.insert_resource(rebases);
        assert_eq!(
            add(&mut fx.world, AssetId(1), light()),
            Err(AddError::FrameMoved)
        );
    }
}
