// `landmark`: move, scale and turn the surface around a schema landmark. The
// change is whole at the landmark, fades smoothly to nothing at `radius`, and
// is scaled by the skin weight to the region. A target is built at an amount
// taken from the ends of the slider's `range`, so the slider's own limits
// are the range's limits.

use concinnity_core::math::{quat_from_axis_angle, quat_rotate, smoothstep, vec3};
use concinnity_engine::components::MorphDelta;

use super::{SynthInput, finish};
use crate::authoring::registry::build_only::KeyPolarity;
use crate::compile::character::frame::region_weight;

// How much of the change reaches a point `distance` from the landmark: 1 at
// the landmark, 0 from `radius` on, with no slope at either end.
pub(crate) fn falloff(distance: f32, radius: f32) -> f32 {
    1.0 - smoothstep(0.0, radius.max(1e-6), distance)
}

// One change about a point.
struct Change {
    center: [f32; 3],
    translate: [f32; 3],
    turn_deg: [f32; 3],
}

impl Change {
    // The same change on the other side of the body: reflected across X.
    fn reflected(&self) -> Self {
        Self {
            center: [-self.center[0], self.center[1], self.center[2]],
            translate: [-self.translate[0], self.translate[1], self.translate[2]],
            turn_deg: [self.turn_deg[0], -self.turn_deg[1], -self.turn_deg[2]],
        }
    }
}

pub(crate) fn displace(input: &SynthInput<'_>, amount: f32) -> Vec<[f32; 3]> {
    let p = input.params;
    let change = Change {
        center: input.landmark,
        translate: p.translate,
        turn_deg: p.turn_deg,
    };
    let mut out = displace_about(input, &change, amount);
    if p.mirrored {
        let other = displace_about(input, &change.reflected(), amount);
        for (d, o) in out.iter_mut().zip(other) {
            vec3::add_assign(d, o);
        }
    }
    out
}

fn displace_about(input: &SynthInput<'_>, change: &Change, amount: f32) -> Vec<[f32; 3]> {
    let p = input.params;
    let angle = (vec3::length(change.turn_deg) * amount).to_radians();
    let turn = quat_from_axis_angle(change.turn_deg, angle);
    let grow = vec3::add([1.0; 3], vec3::scale(p.scale, amount));
    let shift = vec3::scale(change.translate, amount);
    input
        .vertices
        .iter()
        .map(|v| {
            let from = vec3::sub(v.pos, change.center);
            let w = falloff(vec3::length(from), p.radius) * region_weight(v, input.members);
            if w <= 0.0 {
                return [0.0; 3];
            }
            let grown = [from[0] * grow[0], from[1] * grow[1], from[2] * grow[2]];
            let to = vec3::add(quat_rotate(turn, grown), shift);
            vec3::scale(vec3::sub(to, from), w)
        })
        .collect()
}

// The targets of one slider: `name` at the top of the range, or the
// `name+` / `name-` pair at its two ends.
pub(crate) fn targets(
    name: &str,
    polarity: KeyPolarity,
    input: &SynthInput<'_>,
) -> Result<Vec<(String, Vec<MorphDelta>)>, String> {
    let [low, high] = input.params.range;
    let at = |amount: f32| finish(input, &displace(input, amount));
    Ok(match polarity {
        KeyPolarity::Unipolar => vec![(name.to_string(), at(high)?)],
        KeyPolarity::Bipolar => vec![
            (format!("{name}+"), at(high)?),
            (format!("{name}-"), at(low)?),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;

    // A cylinder of radius 0.5 and height 1 with the landmark at its top
    // pole: the top ring is 0.5 away, the middle ring further than 0.7.
    fn fixture() -> Fixture {
        let (verts, idx, sk) = cylinder(8, 2, 0.5, 1.0);
        let mut fx = Fixture::new(verts, idx, &sk);
        fx.landmark = [0.0, 1.0, 0.0];
        fx.params.radius = 1.0;
        fx
    }

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        vec3::length(vec3::sub(a, b)) < 1e-5
    }

    #[test]
    fn the_falloff_is_whole_at_the_landmark_and_gone_at_the_radius() {
        assert_eq!(falloff(0.0, 0.2), 1.0);
        assert!((falloff(0.1, 0.2) - 0.5).abs() < 1e-6);
        assert_eq!(falloff(0.2, 0.2), 0.0);
        assert_eq!(falloff(0.5, 0.2), 0.0);
    }

    #[test]
    fn a_move_carries_the_landmark_and_fades_around_it() {
        let mut fx = fixture();
        fx.params.translate = [0.0, 0.0, 0.01];
        fx.params.radius = 0.7;
        let d = displace(&fx.input(), 2.0);
        let top = fx.vertices.len() - 1;
        assert!(close(d[top], [0.0, 0.0, 0.02]), "{:?}", d[top]);
        let ring = d[2 * 8];
        assert!(ring[2] > 0.0 && ring[2] < 0.02, "{ring:?}");
        assert_eq!(d[8], [0.0; 3], "past the radius nothing moves");
        // A vertex outside the region stays put.
        fx.members = vec![false];
        assert_eq!(displace(&fx.input(), 2.0)[top], [0.0; 3]);
    }

    #[test]
    fn scale_and_turn_work_about_the_landmark() {
        // Top ring vertex 0 sits at (0.5, 1, 0): half the radius away, so
        // half the change reaches it.
        let mut fx = fixture();
        fx.params.scale = [1.0, 0.0, 0.0];
        let d = displace(&fx.input(), 1.0);
        assert!(close(d[2 * 8], [0.25, 0.0, 0.0]), "{:?}", d[2 * 8]);
        let top = fx.vertices.len() - 1;
        assert_eq!(d[top], [0.0; 3], "the landmark itself does not move");

        let mut fx = fixture();
        fx.params.turn_deg = [0.0, 45.0, 0.0];
        // A quarter turn about +Y carries +X to -Z.
        let d = displace(&fx.input(), 2.0);
        assert!(close(d[2 * 8], [-0.25, 0.0, -0.25]), "{:?}", d[2 * 8]);
    }

    #[test]
    fn targets_are_built_at_the_ends_of_the_range() {
        let mut fx = fixture();
        fx.params.translate = [0.0, 0.01, 0.0];
        fx.params.range = [-0.5, 2.0];
        let top = fx.vertices.len() - 1;
        let pair = targets("nose", KeyPolarity::Bipolar, &fx.input()).unwrap();
        assert_eq!(pair[0].0, "nose+");
        assert_eq!(pair[1].0, "nose-");
        assert!(close(pair[0].1[top].position, [0.0, 0.02, 0.0]));
        assert!(close(pair[1].1[top].position, [0.0, -0.005, 0.0]));
        let one = targets("nose", KeyPolarity::Unipolar, &fx.input()).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].0, "nose");
        assert!(close(one[0].1[top].position, [0.0, 0.02, 0.0]));
    }

    #[test]
    fn a_mirrored_change_is_the_same_on_both_sides() {
        // The landmark is top ring vertex 0 at (0.5, 1, 0); its reflection
        // is vertex 4 at (-0.5, 1, 0).
        let mut fx = fixture();
        fx.landmark = [0.5, 1.0, 0.0];
        fx.params.radius = 0.3;
        fx.params.translate = [0.01, 0.0, 0.002];
        fx.params.turn_deg = [0.0, 0.0, 10.0];
        let one = displace(&fx.input(), 1.0);
        assert!(close(one[2 * 8], [0.01, 0.0, 0.002]));
        assert_eq!(one[2 * 8 + 4], [0.0; 3], "one side only by default");
        fx.params.mirrored = true;
        let both = displace(&fx.input(), 1.0);
        for (a, b) in [(0, 4), (1, 3), (7, 5)] {
            let (l, r) = (both[2 * 8 + a], both[2 * 8 + b]);
            assert!(close(l, [-r[0], r[1], r[2]]), "{a}/{b}: {l:?} vs {r:?}");
        }
        assert!(close(both[2 * 8 + 4], [-0.01, 0.0, 0.002]));
    }
}
