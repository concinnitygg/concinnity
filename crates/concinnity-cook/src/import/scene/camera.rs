// The Camera3D a scene import emits: the one the file authored, or else one
// framed to the scene's bounds.

use concinnity_core::math::{heading_of, vec3};
use concinnity_engine::transform::Mat4;
use std::f32::consts::FRAC_PI_2;

use super::bounds::Bounds;
use super::graph::{SceneCamera, axis};

// Seconds the camera takes to fly across the scene's bounding sphere.
const CROSSING_SECONDS: f32 = 20.0;

// How near to straight up or down a camera looks. Closer, its yaw is undefined.
const PITCH_LIMIT: f32 = FRAC_PI_2 - 0.001;

pub(super) fn camera_name(prefix: &str) -> String {
    format!("{prefix}_cam")
}

// `camera` standing at `world`, with a fly speed scaled to the scene's `bounds`.
pub(super) fn authored_camera(
    prefix: &str,
    camera: &SceneCamera,
    world: &Mat4,
    bounds: Option<Bounds>,
) -> serde_json::Value {
    let (yaw, pitch) = aim(world);
    let mut args = serde_json::json!({
        "$id": camera_name(prefix),
        "fov_y_degrees": camera.fov_y_degrees,
        "near": camera.near,
        "yaw": yaw,
        "pitch": pitch,
        "position": axis(world, 3),
    });
    if let Some(distance) = camera.view_distance {
        args["view_distance"] = distance.into();
    }
    if let Some(radius) = bounds.and_then(radius) {
        args["controller"] = controller(radius);
    }
    serde_json::json!({ "type": "Camera3D", "args": args })
}

// Whether a camera standing at `world` is tilted to one side, which yaw and
// pitch cannot express.
pub(super) fn is_rolled(world: &Mat4) -> bool {
    let right = vec3::normalize_or(axis(world, 0), f32::MIN_POSITIVE, [1.0, 0.0, 0.0]);
    let up = vec3::normalize_or(axis(world, 1), f32::MIN_POSITIVE, [0.0, 1.0, 0.0]);
    let upside_down = up[1] < -1.0e-2;
    right[1].abs() > 1.0e-2 || upside_down
}

// The yaw and pitch, in radians, of a view down the -Z of `world`.
fn aim(world: &Mat4) -> (f32, f32) {
    let back = vec3::normalize_or(axis(world, 2), f32::MIN_POSITIVE, [0.0, 0.0, 1.0]);
    let forward = back.map(|v| -v);
    let pitch = forward[1].clamp(-1.0, 1.0).asin();
    // Looking straight up or down, the top of the frame says which way it faces.
    let facing = if pitch.abs() > PITCH_LIMIT {
        axis(world, 1).map(|v| -v * forward[1])
    } else {
        forward
    };
    (heading_of(facing), pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT))
}

fn controller(radius: f32) -> serde_json::Value {
    serde_json::json!({ "move_speed": 2.0 * radius / CROSSING_SECONDS })
}

// Radius of the sphere around `bounds`, or `None` when they hold nothing.
fn radius((min, max): Bounds) -> Option<f32> {
    let radius = 0.5 * vec3::length(vec3::sub(max, min));
    (radius.is_finite() && radius > 0.0).then_some(radius)
}

// Build a Camera3D framed to look at the center of `bounds` from slightly above
// and in front. Returns `None` for a degenerate (empty) scene: there is
// nothing to frame, so the runtime falls back to whatever Camera3D the world
// authored (or none at all).
//
// FOV is fixed at 60 degrees vertical and the orbit distance fits the bounding
// sphere at that FOV, with a 1.4x margin so the scene doesn't touch the frame
// edges. Works for any scale: a 0.5 m chess board and a 50 m building both land
// in view from a sensible viewpoint. The near plane keeps the Camera3D default so
// the camera can fly up close, and the fly speed scales with the scene.
pub(super) fn framed_camera(prefix: &str, bounds: Option<Bounds>) -> Option<serde_json::Value> {
    let (min, max) = bounds?;
    let radius = radius((min, max))?;
    let center: [f32; 3] = std::array::from_fn(|i| f32::midpoint(min[i], max[i]));
    let fov_y_degrees = 60.0_f32;
    let half_fov = fov_y_degrees.to_radians() * 0.5;
    let distance = (radius * 1.4) / half_fov.sin();
    let height_above = radius * 0.6;

    // Camera looks down -Z (yaw=0); place it on the +Z side of the center.
    let pos = [center[0], center[1] + height_above, center[2] + distance];
    let pitch = -(height_above / distance).atan();

    Some(serde_json::json!({
        "type": "Camera3D",
        "args": {
            "$id": camera_name(prefix),
            "fov_y_degrees": fov_y_degrees,
            "yaw": 0.0,
            "pitch": pitch,
            "position": pos,
            "controller": controller(radius),
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_core::math::forward;
    use concinnity_engine::transform::{mat4_transform_direction, trs_matrix};

    const CAMERA: SceneCamera = SceneCamera {
        fov_y_degrees: 40.0,
        near: 0.25,
        view_distance: None,
    };

    #[test]
    fn framed_camera_none_for_degenerate_aabb() {
        assert!(framed_camera("x", None).is_none());
        // Zero-size AABB has no radius.
        assert!(framed_camera("x", Some(([0.0; 3], [0.0; 3]))).is_none());
    }

    #[test]
    fn framed_camera_frames_a_box() {
        let cam = framed_camera("scene", Some(([-1.0; 3], [1.0; 3]))).unwrap();
        assert_eq!(cam["type"], "Camera3D");
        assert_eq!(cam["args"]["$id"], "scene_cam");
    }

    #[test]
    fn framed_camera_sits_above_and_in_front_looking_down() {
        let cam = framed_camera("s", Some(([-1.0; 3], [1.0; 3]))).unwrap();
        let args = &cam["args"];
        assert_eq!(args["fov_y_degrees"], serde_json::json!(60.0));

        let pos: Vec<f64> = args["position"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        // Center is the origin: the camera sits above (y > 0) and on the +Z
        // side, pitched down toward the scene.
        assert!(pos[1] > 0.0);
        assert!(pos[2] > 1.0);
        assert!(args["pitch"].as_f64().unwrap() < 0.0);

        // The framing camera sees the whole scene however far it reaches.
        assert!(args.get("view_distance").is_none());
    }

    #[test]
    fn framed_camera_keeps_the_default_near_plane() {
        let cam = framed_camera("s", Some(([-500.0; 3], [500.0; 3]))).unwrap();
        assert!(cam["args"].get("near").is_none());
    }

    #[test]
    fn framed_camera_fly_speed_scales_with_the_scene() {
        let speed = |half: f32| {
            let cam = framed_camera("s", Some(([-half; 3], [half; 3]))).unwrap();
            cam["args"]["controller"]["move_speed"].as_f64().unwrap()
        };
        // The [-1, 1] cube's bounding-sphere diameter is 2 * sqrt(3).
        let diameter = 2.0 * 3.0_f64.sqrt();
        assert!((speed(1.0) - diameter / f64::from(CROSSING_SECONDS)).abs() < 1e-5);
        assert!((speed(100.0) / speed(1.0) - 100.0).abs() < 1e-3);
    }

    #[test]
    fn an_authored_camera_keeps_its_place_and_lens() {
        let world = trs_matrix([1.0, 2.0, 3.0], [0.0; 3], [1.0; 3]);
        let args = &authored_camera("s", &CAMERA, &world, None)["args"];
        assert_eq!(args["$id"], "s_cam");
        assert_eq!(args["position"], serde_json::json!([1.0, 2.0, 3.0]));
        assert_eq!(args["fov_y_degrees"], 40.0);
        assert_eq!(args["near"], 0.25);
        assert!(args.get("view_distance").is_none());
        assert!(args.get("controller").is_none(), "nothing to scale it by");

        let far = SceneCamera {
            view_distance: Some(80.0),
            ..CAMERA
        };
        let args = &authored_camera("s", &far, &world, Some(([-1.0; 3], [1.0; 3])))["args"];
        assert_eq!(args["view_distance"], 80.0);
        assert!(args["controller"]["move_speed"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn the_aim_looks_where_the_node_does() {
        for rotation in [
            [0.0; 3],
            [30.0, 0.0, 0.0],
            [-50.0, 130.0, 0.0],
            [10.0, -100.0, 0.0],
        ] {
            let world = trs_matrix([0.0; 3], rotation, [2.0; 3]);
            let (yaw, pitch) = aim(&world);
            let want = vec3::normalize(mat4_transform_direction(&world, [0.0, 0.0, -1.0]));
            let off = vec3::length(vec3::sub(forward(yaw, pitch), want));
            assert!(off < 1.0e-3, "{rotation:?}: off by {off}");
            assert!(!is_rolled(&world), "{rotation:?}");
        }
    }

    #[test]
    fn a_camera_looking_straight_down_keeps_the_top_of_its_frame() {
        for pitch_deg in [-90.0, 90.0] {
            let world = trs_matrix([0.0; 3], [pitch_deg, 70.0, 0.0], [1.0; 3]);
            let (yaw, pitch) = aim(&world);
            assert!((yaw - 70.0_f32.to_radians()).abs() < 1.0e-3, "yaw {yaw}");
            assert!((pitch.abs() - PITCH_LIMIT).abs() < 1.0e-6);
            assert!(!is_rolled(&world));
        }
    }

    #[test]
    fn a_tilted_or_inverted_camera_is_rolled() {
        for roll in [20.0, 180.0] {
            assert!(is_rolled(&trs_matrix(
                [0.0; 3],
                [0.0, 40.0, roll],
                [1.0; 3]
            )));
        }
    }
}
