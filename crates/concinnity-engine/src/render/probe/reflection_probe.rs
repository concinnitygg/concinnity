// Reflection-probe schema.

/// A localized reflection probe. The renderer captures the scene into a cubemap
/// from `position` and uses it for reflections on glossy surfaces inside the
/// influence box (`position` plus or minus `half_extents`), parallax-corrected
/// to that box.
///
/// Place several across a level, each with a tight box around a distinct space.
/// Overlapping boxes cross-fade. A world with no `ReflectionProbe` gets a few
/// automatic ones: one in each enclosed room found, then a small grid over the
/// rest of the scene.
///
/// A probe also lights the matte surfaces inside its box with the soft light it
/// captured, in place of the sky's. A closed room gets dark, and its lamps,
/// glowing surfaces and sun patches light the walls around them. Fit the box to
/// the room's inner walls: one much larger lights what is next door too. The
/// light reaches `blend_distance` past the box, so where the walls are thinner
/// than that, set `blend_distance` to their thickness, or the ground just outside
/// takes some of the room's light. A large or uneven room wants several probes
/// with overlapping boxes. Set `diffuse` to `false` for a probe that should only
/// give reflections. The automatic probes give reflections alone, so place a
/// probe in each room that needs its own light.
///
/// The light is captured once, when the world loads. In a world whose
/// [`SkyRotation`](#skyrotation) turns, every probe leaves it to the sky. Where
/// the sun, a lamp or a wall moves in another way, the old light stays, so set
/// `diffuse` to `false` there.
///
/// ```rust
/// # use concinnity_engine::components::ReflectionProbe;
/// ReflectionProbe {
///     position: [0.0, 1.7, 0.0],
///     half_extents: [8.0, 4.0, 8.0],
///     ..Default::default()
/// };
/// ```
///
/// `capture_distance` limits how far a probe captures, which suits a room.
/// `blend_distance` widens the fade past the box, for neighbors that meet in
/// open space. `sky_fallback` off keeps the probe's capture, not the sky, for
/// surfaces far past an enclosed space's box.
///
/// ```rust
/// # use concinnity_engine::components::ReflectionProbe;
/// // A 6 m room that captures nothing past 10 m and never falls back to the sky.
/// ReflectionProbe {
///     position: [0.0, 1.5, 0.0],
///     half_extents: [3.0, 1.5, 3.0],
///     capture_distance: Some(10.0),
///     sky_fallback: false,
///     ..Default::default()
/// };
/// ```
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
pub struct ReflectionProbe {
    /// World-space capture point the cubemap is rendered from. Put it at roughly
    /// eye height in open space (not inside geometry) for the area it serves.
    #[asset(default = [0.0, 1.7, 0.0])]
    pub position: [f32; 3],
    /// Half-size of the influence box around `position`, per axis. A surface
    /// inside `position` plus or minus `half_extents` may select this probe, and
    /// the box is the parallax-correction volume. Make it span the local space
    /// the probe represents (e.g. a room's walls).
    #[asset(default = [10.0, 5.0, 10.0])]
    pub half_extents: [f32; 3],
    /// How far the capture reaches, in world units: an object lying wholly
    /// farther than this from `position` along the axis a cube face looks down
    /// is left out of that face, so the capture covers a cube of this half-size
    /// around `position`. An object that straddles the distance is captured
    /// whole, never cut, and the sky shows wherever an object was left out.
    /// `null` (the default) captures without limit.
    pub capture_distance: Option<f32>,
    /// How far past the influence box the probe's influence reaches, in
    /// meters, the same on every axis. A surface fades from this probe's
    /// reflection into its neighbors' over that distance either side of the box
    /// surface. `null` (the default) is a fifth of the box's smallest
    /// half-extent.
    pub blend_distance: Option<f32>,
    /// Whether a surface outside every probe's influence, for which this is
    /// the nearest probe, fades from this capture to the sky with distance
    /// from the box. `false` keeps this capture at any distance, for probes
    /// covering enclosed spaces the sky cannot reach.
    #[asset(default = true)]
    pub sky_fallback: bool,
    /// Whether the probe lights the matte surfaces inside its box, in place of
    /// the sky's soft light. `false` leaves them the sky's and gives
    /// reflections alone.
    #[asset(default = true)]
    pub diffuse: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_capture_distance_is_unlimited_unless_set() {
        let bare: ReflectionProbe = crate::test_support::from_json("{}");
        assert_eq!(bare.capture_distance, None);
        let set: ReflectionProbe = crate::test_support::from_json(r#"{"capture_distance":12.5}"#);
        assert_eq!(set.capture_distance, Some(12.5));
        assert_eq!(
            crate::components::validate::reflection_probe(set).capture_distance,
            Some(12.5)
        );
    }

    #[test]
    fn the_blend_distance_is_derived_from_the_box_unless_set() {
        let bare: ReflectionProbe = crate::test_support::from_json("{}");
        assert_eq!(bare.blend_distance, None);
        let set: ReflectionProbe = crate::test_support::from_json(r#"{"blend_distance":1.5}"#);
        assert_eq!(set.blend_distance, Some(1.5));
    }

    #[test]
    fn the_sky_fallback_is_on_unless_turned_off() {
        let bare: ReflectionProbe = crate::test_support::from_json("{}");
        assert!(bare.sky_fallback);
        assert!(ReflectionProbe::default().sky_fallback);
        let off: ReflectionProbe = crate::test_support::from_json(r#"{"sky_fallback":false}"#);
        assert!(!off.sky_fallback);
        assert!(!crate::components::validate::reflection_probe(off).sky_fallback);
    }

    #[test]
    fn a_probe_gives_soft_light_unless_turned_off() {
        let soft = |json| {
            let probe: ReflectionProbe = crate::test_support::from_json(json);
            crate::render::probe::capture::ProbePlacement::from(&probe).soft_light
        };
        assert!(soft("{}"));
        assert!(!soft(r#"{"diffuse":false}"#));
    }

    #[test]
    fn a_negative_blend_distance_does_not_blend() {
        let probe = ReflectionProbe {
            blend_distance: Some(-2.0),
            ..Default::default()
        };
        let probe = crate::components::validate::reflection_probe(probe);
        assert_eq!(probe.blend_distance, Some(0.0));
    }

    #[test]
    fn a_negative_capture_distance_captures_nothing() {
        let probe = ReflectionProbe {
            capture_distance: Some(-4.0),
            ..Default::default()
        };
        let probe = crate::components::validate::reflection_probe(probe);
        assert_eq!(probe.capture_distance, Some(0.0));
    }
}
