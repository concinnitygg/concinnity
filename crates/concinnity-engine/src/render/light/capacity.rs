//! How many lights the tables a backend sizes at init hold.

use super::lights::LightData;
use crate::gfx::render_types::{MAX_AREA_LIGHTS, MAX_LOCAL_LIGHTS, MAX_SHADOWED_SPOTS};

/// The lights a backend's light tables have room for, which a set replacing
/// the one it was built with must fit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LightCapacity {
    /// Local lights of every kind.
    pub local: usize,
    /// Rectangular area lights.
    pub area: usize,
    /// Spot shadow map slices.
    pub spot_slices: usize,
}

impl LightCapacity {
    /// Room for exactly the lights in `data`.
    pub fn of(data: &LightData) -> Self {
        Self {
            local: data.lights.len(),
            area: data.area_lights.len(),
            spot_slices: data.spot_shadows.len(),
        }
    }

    /// This capacity with room for `more`, up to the most lights the shaders
    /// address.
    #[must_use]
    pub fn grown_by(self, more: Self) -> Self {
        Self {
            local: (self.local + more.local).min(MAX_LOCAL_LIGHTS),
            area: (self.area + more.area).min(MAX_AREA_LIGHTS),
            spot_slices: (self.spot_slices + more.spot_slices).min(MAX_SHADOWED_SPOTS),
        }
    }

    /// Whether the tables have room for `data`.
    pub fn holds(&self, data: &LightData) -> bool {
        data.lights.len() <= self.local
            && data.area_lights.len() <= self.area
            && data.spot_shadows.len() <= self.spot_slices
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::{PointLight, RectAreaLight, SpotLight};
    use crate::render::light::lights::build_light_data;
    use alloc::vec;

    #[test]
    fn a_capacity_holds_its_own_lights_and_no_more_of_any_kind() {
        let point = PointLight::default();
        let spot = SpotLight {
            cast_shadows: true,
            ..Default::default()
        };
        let area = RectAreaLight::default();
        let own = build_light_data(
            core::slice::from_ref(&point),
            core::slice::from_ref(&spot),
            core::slice::from_ref(&area),
        );
        let capacity = LightCapacity::of(&own);
        assert!(capacity.holds(&own));

        let one = LightCapacity {
            local: 1,
            ..Default::default()
        };
        let spots = vec![spot; 2];
        let areas = vec![area; 2];
        let more_spots = build_light_data(&[], &spots, &areas[..1]);
        assert!(!capacity.grown_by(one).holds(&more_spots), "no slice");
        let more_areas = build_light_data(&[], &spots[..1], &areas);
        assert!(!capacity.grown_by(one).holds(&more_areas), "no area row");
        let points = vec![point; 4];
        let more_points = build_light_data(&points, &[], &[]);
        assert!(!capacity.holds(&more_points), "no local row");
        assert!(capacity.grown_by(one).holds(&more_points));
    }

    #[test]
    fn headroom_stops_at_what_the_shaders_address() {
        let most = LightCapacity {
            local: usize::MAX / 2,
            area: MAX_AREA_LIGHTS,
            spot_slices: MAX_SHADOWED_SPOTS - 1,
        };
        let grown = most.grown_by(LightCapacity {
            local: 4,
            area: 4,
            spot_slices: 4,
        });
        assert_eq!(
            grown,
            LightCapacity {
                local: MAX_LOCAL_LIGHTS,
                area: MAX_AREA_LIGHTS,
                spot_slices: MAX_SHADOWED_SPOTS,
            }
        );
    }
}
