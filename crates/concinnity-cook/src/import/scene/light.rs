// The light asset a scene node's light becomes. The engine's units are the
// file's: 1 is one lux from a directional light and one candela from the others.

use concinnity_engine::transform::Mat4;

use super::bounds::{Bounds, farthest};
use super::graph::{LightKind, SceneLight, axis};

// The illuminance, in lux, at which a light with no range of its own is cut off.
const FAINTEST_LUX: f32 = 0.01;

// The entry of `light` standing at `world`, under the asset id `id`, in a scene
// of the given world-space `bounds`.
pub(super) fn light_entry(
    id: &str,
    light: &SceneLight,
    world: &Mat4,
    bounds: Option<Bounds>,
) -> serde_json::Value {
    let toward = axis(world, 2);
    let position = axis(world, 3);
    let mut args = serde_json::json!({
        "$id": id,
        "color": light.color,
        "intensity": light.intensity,
    });
    let asset_type = match light.kind {
        LightKind::Directional => {
            args["direction"] = serde_json::json!(toward);
            "DirectionalLight"
        }
        LightKind::Point => {
            args["position"] = serde_json::json!(position);
            args["range"] = reach(light, position, bounds).into();
            "PointLight"
        }
        LightKind::Spot { inner, outer } => {
            args["position"] = serde_json::json!(position);
            args["range"] = reach(light, position, bounds).into();
            args["direction"] = serde_json::json!(toward.map(|v| -v));
            args["inner_angle"] = inner.into();
            args["outer_angle"] = outer.into();
            "SpotLight"
        }
    };
    serde_json::json!({ "type": asset_type, "args": args })
}

// How far the light is felt: its own range, else the distance at which it has
// faded to nothing worth drawing. That is held to twice the way to the scene's
// farthest corner: there is nothing beyond to light, and the fade toward the
// range takes no more than a sixteenth of the light within the scene.
fn reach(light: &SceneLight, position: [f32; 3], bounds: Option<Bounds>) -> f32 {
    light.range.unwrap_or_else(|| {
        let peak = light.color.iter().fold(0.0_f32, |m, c| m.max(*c));
        let faded = (light.intensity * peak / FAINTEST_LUX).sqrt();
        let needed = bounds.map_or(f32::INFINITY, |b| 2.0 * farthest(b, position));
        faded.min(needed).max(1.0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::transform::trs_matrix;

    const LIGHT: SceneLight = SceneLight {
        kind: LightKind::Point,
        color: [1.0, 0.5, 0.25],
        intensity: 4.0,
        range: None,
    };

    // At (1, 2, 3), turned to shine straight down, and scaled, which no light
    // answers to.
    fn lamp() -> Mat4 {
        trs_matrix([1.0, 2.0, 3.0], [-90.0, 0.0, 0.0], [2.0; 3])
    }

    fn vec3_of(v: &serde_json::Value) -> [f64; 3] {
        std::array::from_fn(|i| v[i].as_f64().unwrap())
    }

    fn assert_points(v: &serde_json::Value, want: [f64; 3]) {
        let d = vec3_of(v);
        let len = d.iter().map(|c| c * c).sum::<f64>().sqrt();
        for i in 0..3 {
            assert!((d[i] / len - want[i]).abs() < 1.0e-5, "{d:?} vs {want:?}");
        }
    }

    #[test]
    fn a_point_light_keeps_its_place_color_and_candela() {
        let light = SceneLight {
            range: Some(7.0),
            ..LIGHT
        };
        let entry = light_entry("l", &light, &lamp(), None);
        assert_eq!(entry["type"], "PointLight");
        assert_eq!(vec3_of(&entry["args"]["position"]), [1.0, 2.0, 3.0]);
        assert_eq!(vec3_of(&entry["args"]["color"]), [1.0, 0.5, 0.25]);
        assert_eq!(entry["args"]["intensity"], 4.0);
        assert_eq!(entry["args"]["range"], 7.0);
    }

    #[test]
    fn a_light_without_a_range_reaches_until_it_is_faint() {
        assert!((reach(&LIGHT, [0.0; 3], None) - 20.0).abs() < 1.0e-4);
        let off = SceneLight {
            intensity: 0.0,
            ..LIGHT
        };
        assert!((reach(&off, [0.0; 3], None) - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn a_derived_range_stops_at_the_scene_and_an_authored_one_does_not() {
        let room = Some(([0.0; 3], [3.0, 4.0, 0.0]));
        assert!((reach(&LIGHT, [0.0; 3], room) - 10.0).abs() < 1.0e-4);
        let authored = SceneLight {
            range: Some(50.0),
            ..LIGHT
        };
        assert_eq!(reach(&authored, [0.0; 3], room), 50.0);
    }

    #[test]
    fn a_spot_light_points_where_its_node_does() {
        let light = SceneLight {
            kind: LightKind::Spot {
                inner: 10.0,
                outer: 30.0,
            },
            ..LIGHT
        };
        let entry = light_entry("l", &light, &lamp(), None);
        assert_eq!(entry["type"], "SpotLight");
        assert_points(&entry["args"]["direction"], [0.0, -1.0, 0.0]);
        assert_eq!(entry["args"]["inner_angle"], 10.0);
        assert_eq!(entry["args"]["outer_angle"], 30.0);
    }

    #[test]
    fn a_directional_light_names_the_way_to_its_source() {
        let light = SceneLight {
            kind: LightKind::Directional,
            ..LIGHT
        };
        let entry = light_entry("l", &light, &lamp(), None);
        assert_eq!(entry["type"], "DirectionalLight");
        assert_points(&entry["args"]["direction"], [0.0, 1.0, 0.0]);
        assert!(entry["args"].get("range").is_none());
    }
}
