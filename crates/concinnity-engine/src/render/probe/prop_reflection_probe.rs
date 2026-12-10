// Prop reflection-probe schema.

use crate::components::Prop;
use crate::ecs::Ref;

/// A reflection probe that rides on a [Prop](#prop) and is captured every
/// frame, so a mirror-like prop such as a chrome ball reflects its surroundings
/// wherever it goes.
///
/// The capture leaves out the prop itself and draws the opaque scene within
/// `capture_distance`, 200 m by default (`null` for all of it). It is skipped
/// where ray-traced reflections are on. A larger reflector seen up close may
/// want a `resolution` of 256.
///
/// ```json
/// ["PropReflectionProbe", { "prop": "car", "resolution": 256, "capture_distance": 400.0 }]
/// ```
///
/// A world uses at most one.
#[derive(
    Debug,
    Clone,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct PropReflectionProbe {
    /// The [Prop](#prop) the probe rides on and reflects in.
    pub prop: Option<Ref<Prop>>,
    /// Edge of each cube face, in texels: a power of two from 16 to 512.
    /// Another value is rounded to the nearest power of two in that range.
    #[asset(default = 128)]
    pub resolution: u32,
    /// How far the capture reaches, in meters: an object lying wholly farther
    /// than this from the prop along the axis a cube face looks down is left
    /// out of that face, and the sky shows in its place. `null` captures
    /// without limit.
    #[asset(default = Some(200.0))]
    pub capture_distance: Option<f32>,
}

/// Smallest face edge a prop probe captures at.
pub(crate) const MIN_PROP_PROBE_RESOLUTION: u32 = 16;

/// Largest face edge a prop probe captures at: the cube array's own.
pub(crate) const MAX_PROP_PROBE_RESOLUTION: u32 = 512;

/// `resolution` as the power of two in range nearest to it.
pub(crate) fn prop_probe_resolution(resolution: u32) -> u32 {
    let clamped = resolution.clamp(MIN_PROP_PROBE_RESOLUTION, MAX_PROP_PROBE_RESOLUTION);
    let up = clamped.next_power_of_two();
    let down = up >> 1;
    if up - clamped <= clamped - down {
        up
    } else {
        down
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_capture_small_faces_nearby() {
        let bare: PropReflectionProbe = crate::test_support::from_json("{}");
        assert!(bare.prop.is_none());
        assert_eq!(bare.resolution, 128);
        assert_eq!(bare.capture_distance, Some(200.0));
        let unlimited: PropReflectionProbe =
            crate::test_support::from_json(r#"{"capture_distance": null}"#);
        assert_eq!(unlimited.capture_distance, None);
    }

    #[test]
    fn the_resolution_rounds_to_a_power_of_two_in_range() {
        assert_eq!(prop_probe_resolution(128), 128);
        assert_eq!(prop_probe_resolution(100), 128);
        assert_eq!(prop_probe_resolution(90), 64);
        assert_eq!(prop_probe_resolution(96), 128);
        assert_eq!(prop_probe_resolution(0), MIN_PROP_PROBE_RESOLUTION);
        assert_eq!(prop_probe_resolution(4096), MAX_PROP_PROBE_RESOLUTION);
    }

    #[test]
    fn validation_rounds_the_resolution_and_floors_the_distance() {
        let probe = crate::components::validate::prop_reflection_probe(PropReflectionProbe {
            resolution: 200,
            capture_distance: Some(-3.0),
            ..Default::default()
        });
        assert_eq!(probe.resolution, 256);
        assert_eq!(probe.capture_distance, Some(0.0));
    }
}
