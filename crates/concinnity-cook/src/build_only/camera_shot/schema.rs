//! Camera-shot preset schema.

/// A reusable [`Camera3D`](#camera3d) preset: reference it from a
/// [Scene](#scene)'s `camera_shot`, or use it standalone.
///
/// Used standalone, it expands into a [`Camera3D`](#camera3d) with the same
/// parameters.
///
/// **Examples**
///
/// With Scenes: camera switches per scene (declared on each Scene):
///
/// From library preset (standalone, replaces Camera3D):
///
/// ```rust
/// # use concinnity_cook::authoring::registry::build_only::CameraShot;
/// CameraShot {
///     fov_y_degrees: 80.0,
///     position: [0.0, 1.75, 8.0],
///     yaw: 3.14,
///     ..Default::default()
/// };
/// ```
#[derive(
    Debug, Clone, serde::Serialize, serde::Deserialize, concinnity_engine::ecs::AssetFields,
)]
#[serde(default)]
pub struct CameraShot {
    /// Name of a built-in or file-backed preset (e.g. "`shot_eye_level`").
    /// Preset values are used as defaults; any inline fields override them.
    pub preset: String,
    /// Vertical field of view in degrees.
    pub fov_y_degrees: f32,
    /// Near clip plane distance in world units.
    pub near: f32,
    /// How far the camera sees in world units; `null` for no limit.
    pub view_distance: Option<f32>,
    /// World-space camera position.
    pub position: [f32; 3],
    /// Yaw rotation in radians (Y-axis, applied first). `0` looks toward -Z,
    /// and a positive yaw turns left from there, toward -X.
    pub yaw: f32,
    /// Pitch rotation in radians (X-axis, applied second).
    pub pitch: f32,
}

impl Default for CameraShot {
    fn default() -> Self {
        Self {
            preset: String::new(),
            fov_y_degrees: 75.0,
            near: 0.05,
            view_distance: None,
            position: [0.0, 0.0, 0.0],
            yaw: 0.0,
            pitch: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_the_camera_they_configure() {
        // A shot overwrites a Camera3D's framing, so an unset field has to mean
        // the same thing on both.
        let s = CameraShot::default();
        assert!(s.preset.is_empty());
        assert_eq!(s.fov_y_degrees, 75.0);
        assert_eq!((s.near, s.view_distance), (0.05, None));
        assert_eq!(s.position, [0.0, 0.0, 0.0]);
        assert_eq!((s.yaw, s.pitch), (0.0, 0.0));
    }

    #[test]
    fn a_named_preset_parses_and_round_trips_through_postcard() {
        let s: CameraShot = serde_json::from_str(
            r#"{"preset":"establishing","fov_y_degrees":40,"position":[0,3,8],"yaw":1.5}"#,
        )
        .unwrap();
        assert_eq!(s.preset, "establishing");
        assert_eq!(s.fov_y_degrees, 40.0);
        assert_eq!(s.position, [0.0, 3.0, 8.0]);
        assert_eq!(s.yaw, 1.5);

        let bytes = postcard::to_allocvec(&s).unwrap();
        let back: CameraShot = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back.preset, "establishing");
        assert_eq!(back.view_distance, None);
    }
}
