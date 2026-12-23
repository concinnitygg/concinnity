use concinnity_engine::components::SkinnedBody;
use concinnity_engine::simulation::animation::skeleton::{Skeleton, blend_skin_matrices};
use concinnity_engine::transform::mat4_transform_point;

use super::*;

fn humanoid(height: f32) -> Vec<SkeletonJoint> {
    let body = SkinnedBody {
        rig: "humanoid".to_string(),
        height,
        ..SkinnedBody::default()
    };
    crate::compile::character::body::skeleton(&body, &[]).unwrap()
}

// Where `joint` is in mesh space at each key of `walk`.
fn path(skeleton: &[SkeletonJoint], walk: &Walk, joint: &str) -> Vec<[f32; 3]> {
    let skeleton = Skeleton::from_joint_defs(skeleton);
    let joint = skeleton.joint_index(joint).unwrap();
    (0..walk.tracks[0].keyframes.len())
        .map(|key| {
            let mut locals = skeleton.bind_locals().to_vec();
            for track in &walk.tracks {
                locals[track.joint] = track.keyframes[key].pose.to_matrix();
            }
            let mut world = Vec::new();
            skeleton.world_matrices_into(&locals, &mut world);
            let [x, y, z, _] = world[joint][3];
            [x, y, z]
        })
        .collect()
}

// The part of the cycle from the foot lying flat to the toes leaving.
const PLANTED: std::ops::Range<usize> = 4..19;

#[test]
fn a_planted_foot_moves_back_at_the_speed_of_the_walk() {
    for (height, speed) in [(1.8, 1.4), (1.8, 0.4), (1.8, 2.5), (0.9, 1.0)] {
        let skeleton = humanoid(height);
        let walk = walk(&skeleton, speed, false).unwrap();
        let step = speed * walk.duration / f32::from(KEYS);
        let toe = path(&skeleton, &walk, "toe_l");
        for key in PLANTED {
            let moved = sub(toe[key + 1], toe[key]);
            assert!(
                (moved[2] + step).abs() < 1e-3,
                "slips at key {key}: {moved:?}"
            );
            assert!(moved[0].abs() < 1e-3 && moved[1].abs() < 1e-3);
        }
    }
}

#[test]
fn feet_stay_on_or_above_the_ground() {
    let skeleton = humanoid(1.8);
    let walk = walk(&skeleton, 1.4, false).unwrap();
    let rest = Rest::new(&skeleton);
    for joint in ["foot_l", "foot_r", "toe_l", "toe_r"] {
        let floor = rest.at(rest.find(joint).unwrap())[1];
        for at in path(&skeleton, &walk, joint) {
            assert!(at[1] > floor - 1e-3, "{joint} sinks to {}", at[1]);
        }
    }
}

// The lowest point of the mesh, key by key.
#[test]
fn soles_do_not_sink_into_the_ground() {
    let body = SkinnedBody {
        rig: "humanoid".to_string(),
        ..SkinnedBody::default()
    };
    let mesh = crate::compile::character::body::build(&body, &[]).unwrap();
    let skeleton = Skeleton::from_joint_defs(&mesh.skeleton);
    for speed in [0.4, 1.4, 2.5] {
        let walk = walk(&mesh.skeleton, speed, false).unwrap();
        for key in 0..usize::from(KEYS) {
            let mut locals = skeleton.bind_locals().to_vec();
            for track in &walk.tracks {
                locals[track.joint] = track.keyframes[key].pose.to_matrix();
            }
            let mut skin = Vec::new();
            skeleton.skinning_matrices_into(&locals, &mut skin);
            let lowest = mesh
                .vertices
                .iter()
                .filter(|v| v.pos[1] < 0.1)
                .map(|v| {
                    let joints = v.joints.map(|j| j as usize);
                    let moved = blend_skin_matrices(&skin, joints, v.weights).unwrap();
                    mat4_transform_point(&moved, v.pos)[1]
                })
                .fold(f32::MAX, f32::min);
            assert!(lowest > -0.002, "{lowest} at key {key}, speed {speed}");
        }
    }
}

#[test]
fn a_standing_leg_is_nearly_straight() {
    let skeleton = humanoid(1.8);
    let walk = walk(&skeleton, 1.4, false).unwrap();
    let [hip, ankle] = ["thigh_l", "foot_l"].map(|j| path(&skeleton, &walk, j));
    // Halfway through its stance.
    let reach = length(sub(hip[9], ankle[9]));
    assert!(reach > 0.97 * 0.82, "only {reach}");
}

#[test]
fn the_right_side_is_the_left_half_a_cycle_on() {
    let skeleton = humanoid(1.8);
    let walk = walk(&skeleton, 1.4, false).unwrap();
    for joint in ["shin", "toe", "hand"] {
        let left = path(&skeleton, &walk, &format!("{joint}_l"));
        let right = path(&skeleton, &walk, &format!("{joint}_r"));
        for key in 0..16 {
            let [x, y, z] = right[key];
            let off = length(sub([-x, y, z], left[key + 16]));
            assert!(off < 2e-3, "{joint} is {off} off at key {key}");
        }
    }
}

#[test]
fn the_loop_closes() {
    let walk = walk(&humanoid(1.8), 1.4, false).unwrap();
    for track in &walk.tracks {
        let keys = &track.keyframes;
        assert_eq!(keys[0].pose, keys[keys.len() - 1].pose);
        assert_eq!(keys[0].time, 0.0);
        assert!((keys[keys.len() - 1].time - walk.duration).abs() < 1e-6);
    }
}

#[test]
fn a_traveling_walk_covers_ground_at_its_speed() {
    let skeleton = humanoid(1.8);
    let walk = walk(&skeleton, 1.4, true).unwrap();
    let root = path(&skeleton, &walk, "root");
    let covered = root[usize::from(KEYS)][2] - root[0][2];
    assert!((covered - 1.4 * walk.duration).abs() < 1e-4);
    // The ground stays put under a planted foot.
    let toe = path(&skeleton, &walk, "toe_l");
    assert!(length(sub(toe[PLANTED.end], toe[PLANTED.start])) < 2e-3);
}

// Only the hips and the legs are needed, whichever way their joints point.
#[test]
fn a_bare_pair_of_turned_legs_walks() {
    let joint = |name: &str, parent: i32, translation, rotation_deg| SkeletonJoint {
        name: name.to_string(),
        parent,
        translation,
        rotation_deg,
        ..SkeletonJoint::default()
    };
    // The hips are turned a half turn about Z, so everything under them is
    // given upside down.
    let mut skeleton = vec![joint("hips", -1, [0.0, 0.9, 0.0], [0.0, 0.0, 180.0])];
    for (side, x) in [("l", -0.1), ("r", 0.1)] {
        let thigh = i32::try_from(skeleton.len()).unwrap();
        skeleton.extend([
            joint(&format!("thigh_{side}"), 0, [x, 0.0, 0.0], [0.0; 3]),
            joint(&format!("shin_{side}"), thigh, [0.0, 0.4, 0.0], [0.0; 3]),
            joint(
                &format!("foot_{side}"),
                thigh + 1,
                [0.0, 0.42, 0.0],
                [0.0; 3],
            ),
        ]);
    }
    let walk = walk(&skeleton, 1.2, false).unwrap();
    let step = 1.2 * walk.duration / f32::from(KEYS);
    let ankle = path(&skeleton, &walk, "foot_l");
    // Flat on the ground.
    for key in 4..10 {
        let moved = sub(ankle[key + 1], ankle[key]);
        assert!((moved[2] + step).abs() < 1e-3, "{moved:?}");
        assert!((ankle[key][1] - 0.08).abs() < 1e-3);
    }
}

#[test]
fn a_skeleton_that_cannot_walk_is_refused_with_the_reason() {
    let error =
        |skeleton: &[SkeletonJoint], speed: f32| walk(skeleton, speed, false).err().unwrap();
    let mut skeleton = humanoid(1.8);
    assert!(error(&skeleton, 9.0).contains("`walk_speed` must be from 0.2 to 4"));
    assert!(error(&skeleton, f32::NAN).contains("`walk_speed`"));
    let shin = skeleton.iter_mut().find(|j| j.name == "shin_r").unwrap();
    shin.name = "calf".to_string();
    assert!(error(&skeleton, 1.4).contains("needs a joint named 'shin_r'"));
}
