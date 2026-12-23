// A skeleton posed by turning its joints away from their rest, each turn given
// in mesh space whatever way the joint itself points.

use concinnity_core::math::vec3::{cross, dot, normalize, scale, sub};
use concinnity_core::math::{Quat, euler_yxz_deg_from_quat, quat_mul, quat_normalize};
use concinnity_engine::components::SkeletonJoint;
use concinnity_engine::simulation::animation::skeleton::{JointPose, Skeleton};
use concinnity_engine::transform::{Mat4, decompose, mat4_affine_inverse, mat4_transform_point};

pub(super) struct Rest {
    skeleton: Skeleton,
    world: Vec<Mat4>,
    turns: Vec<Quat>,
}

impl Rest {
    pub(super) fn new(joints: &[SkeletonJoint]) -> Self {
        let skeleton = Skeleton::from_joint_defs(joints);
        let mut world = Vec::new();
        skeleton.world_matrices_into(skeleton.bind_locals(), &mut world);
        let turns = world.iter().map(|m| decompose(*m).1).collect();
        Self {
            skeleton,
            world,
            turns,
        }
    }

    pub(super) fn find(&self, name: &str) -> Option<usize> {
        self.skeleton.joint_index(name)
    }

    // Where a joint rests, in mesh space.
    pub(super) fn at(&self, joint: usize) -> [f32; 3] {
        let [x, y, z, _] = self.world[joint][3];
        [x, y, z]
    }

    // The joint's own transform once each joint has the mesh-space turn in
    // `turned`, or its parent's where that is `None`.
    pub(super) fn local(&self, joint: usize, turned: &[Option<Quat>]) -> JointPose {
        let own = &self.skeleton.joints()[joint];
        let (held, parent) = own.parent.map_or((UNTURNED, UNTURNED), |p| {
            (self.turn_of(p, turned), self.turns[p])
        });
        let turn = quat_mul(self.turn_of(joint, turned), self.turns[joint]);
        let local = quat_mul(conjugate(quat_mul(held, parent)), turn);
        JointPose {
            rotation_deg: euler_yxz_deg_from_quat(local),
            ..own.bind
        }
    }

    // `at` in the space of the joint's parent, which has not left its rest.
    pub(super) fn in_parent(&self, joint: usize, at: [f32; 3]) -> [f32; 3] {
        match self.skeleton.joints()[joint].parent {
            Some(p) => mat4_transform_point(&mat4_affine_inverse(self.world[p]), at),
            None => at,
        }
    }

    fn turn_of(&self, joint: usize, turned: &[Option<Quat>]) -> Quat {
        let mut at = Some(joint);
        while let Some(j) = at {
            if let Some(turn) = turned[j] {
                return turn;
            }
            // Parents come first, so this ends at a root.
            at = self.skeleton.joints()[j].parent.filter(|p| *p < j);
        }
        UNTURNED
    }
}

const UNTURNED: Quat = [0.0, 0.0, 0.0, 1.0];

fn conjugate([x, y, z, w]: Quat) -> Quat {
    [-x, -y, -z, w]
}

// The turn taking a limb that rests along `from` to lie along `to`. Each comes
// with a second direction that ends up on the same side of the limb.
pub(super) fn turn_between(from: [[f32; 3]; 2], to: [[f32; 3]; 2]) -> Quat {
    // The quaternion between two frames is that of one times the other undone.
    quat_mul(frame(to), conjugate(frame(from)))
}

// The rotation whose X lies along `axis` and whose Y leans toward `side`.
fn frame([axis, side]: [[f32; 3]; 2]) -> Quat {
    let x = normalize(axis);
    let y = normalize(sub(side, scale(x, dot(side, x))));
    let z = cross(x, y);
    let matrix = [
        [x[0], x[1], x[2], 0.0],
        [y[0], y[1], y[2], 0.0],
        [z[0], z[1], z[2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    quat_normalize(decompose(matrix).1)
}
