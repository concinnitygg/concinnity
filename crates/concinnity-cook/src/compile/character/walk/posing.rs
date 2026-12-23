// Turns the placed feet and pelvis into a pose of every joint.

use concinnity_core::math::vec3::{add, cross, dot, length, normalize, scale, sub};
use concinnity_core::math::{self, Quat, quat_mul, quat_rotate, sin_cos};
use concinnity_engine::simulation::animation::skeleton::JointPose;

use super::pose::turn_between;
use super::{Arm, Leg, Walker, X, Y, Z, turn};

impl Walker {
    // The pose of every joint that moves, `cycle` of the way through the clip.
    pub(super) fn pose(&self, cycle: f32) -> Vec<(usize, JointPose)> {
        let mut turned = Vec::new();
        let pelvis = self.pelvis_turn(cycle);
        turned.push((self.hips, pelvis));
        for leg in &self.legs {
            self.pose_leg(leg, cycle, &mut turned);
        }
        let shoulders = self.pose_trunk(cycle, &mut turned);
        for arm in &self.arms {
            self.pose_arm(arm, cycle, shoulders, &mut turned);
        }

        let joints = 1 + turned.iter().map(|(j, _)| *j).max().unwrap_or(0);
        let mut turns = vec![None; joints];
        for &(joint, turn) in &turned {
            turns[joint] = Some(turn);
        }
        turned
            .iter()
            .map(|&(joint, _)| {
                let mut pose = self.rest.local(joint, &turns);
                if joint == self.hips {
                    pose.translation = self.rest.in_parent(joint, self.pelvis_at(cycle));
                }
                (joint, pose)
            })
            .collect()
    }

    fn pose_leg(&self, leg: &Leg, cycle: f32, turned: &mut Vec<(usize, Quat)>) {
        let hip = self.hip(leg, cycle);
        let (ankle, foot) = self.ankle(leg, cycle);
        let [thigh, shin] = leg.lengths;
        let reach = sub(ankle, hip);
        let distance = length(reach);
        let straight = scale(reach, 1.0 / distance);
        // The knee is off the straight line, on the side facing forward.
        let along = (thigh * thigh - shin * shin + distance * distance) / (2.0 * distance);
        let off = math::sqrt((thigh * thigh - along * along).max(0.0));
        let front = normalize(sub(Z, scale(straight, dot(Z, straight))));
        let knee = add(hip, add(scale(straight, along), scale(front, off)));

        let [hip_at, knee_at, ankle_at] = [leg.thigh, leg.shin, leg.foot].map(|j| self.rest.at(j));
        // Both bones turn in the plane the knee bends in.
        let hinge = cross(straight, front);
        let rest_hinge = cross(sub(ankle_at, hip_at), Z);
        turned.push((
            leg.thigh,
            turn_between([sub(knee_at, hip_at), rest_hinge], [sub(knee, hip), hinge]),
        ));
        turned.push((
            leg.shin,
            turn_between(
                [sub(ankle_at, knee_at), rest_hinge],
                [sub(ankle, knee), hinge],
            ),
        ));
        turned.push((leg.foot, turn(X, -foot.pitch)));
        if let Some(toe) = leg.toe {
            turned.push((toe, turn(X, -foot.toe_pitch)));
        }
    }

    // Returns the turn of the shoulders.
    fn pose_trunk(&self, cycle: f32, turned: &mut Vec<(usize, Quat)>) -> Quat {
        let vigor = self.gait.vigor;
        let swing = Self::wave(cycle, 0.0);
        let sway = Self::wave(cycle, 0.3);
        // The shoulders counter the pelvis.
        let at = |twist: f32, lean: f32| {
            let yaw = vigor * swing * (-5.0 + 12.0 * twist);
            let roll = vigor * sway * (2.5 - 3.5 * twist);
            quat_mul(
                turn(Y, yaw),
                quat_mul(turn(X, 3.0 * vigor * lean), turn(Z, roll)),
            )
        };
        for &(joint, twist, lean) in &self.trunk {
            turned.push((joint, at(twist, lean)));
        }
        if self.trunk.is_empty() {
            self.pelvis_turn(cycle)
        } else {
            at(1.0, 1.0)
        }
    }

    // An arm swings with the opposite leg, and bends more on its way forward.
    fn pose_arm(&self, arm: &Arm, cycle: f32, shoulders: Quat, turned: &mut Vec<(usize, Quat)>) {
        let forward = -Self::wave(cycle + arm.offset, 0.03);
        let swing = 2.0 + 20.0 * self.gait.vigor * forward;
        // The elbow trails the shoulder.
        let trailing = -Self::wave(cycle + arm.offset, 0.08);
        let bend = 20.0 + 11.0 * self.gait.vigor * (1.0 + trailing);
        let hanging = |out: f32, ahead: f32| {
            let (sin, cos) = sin_cos((arm.side * out).to_radians());
            quat_rotate(turn(X, -ahead), [sin, -cos, 0.0])
        };
        let mut place = |joint: usize, next: Option<usize>, to: [f32; 3]| {
            let from = next.map_or(to, |next| sub(self.rest.at(next), self.rest.at(joint)));
            let posed = turn_between([from, Z], [to, Z]);
            turned.push((joint, quat_mul(shoulders, posed)));
        };
        place(arm.upper, Some(arm.lower), hanging(9.0, swing));
        place(arm.lower, arm.hand, hanging(3.0, swing + bend));
    }

    // Move the skeleton's first joint, which root motion is read from, by the
    // ground covered so far.
    pub(super) fn carry(&self, poses: &mut Vec<(usize, JointPose)>, cycle: f32) {
        const ROOT: usize = 0;
        let ahead = scale(Z, cycle * self.gait.stride);
        if let Some((_, pose)) = poses.iter_mut().find(|(joint, _)| *joint == ROOT) {
            pose.translation = add(pose.translation, ahead);
        } else {
            let mut pose = self.rest.local(ROOT, &[None]);
            pose.translation = add(pose.translation, ahead);
            poses.push((ROOT, pose));
        }
    }
}
