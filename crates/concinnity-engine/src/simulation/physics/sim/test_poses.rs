// Unrotated placements for the simulation's tests.

use crate::simulation::physics::ColliderShape;
use crate::simulation::physics::sim::collide::Pose;
use crate::simulation::physics::sim::math::{Quat, Vec3};
use crate::simulation::physics::sim::query::gjk::Support;

pub(super) fn pose_at(position: Vec3) -> Pose {
    Pose {
        position,
        rotation: Quat::IDENTITY,
    }
}

pub(super) fn support_at(shape: &ColliderShape, position: Vec3) -> Support {
    Support::new(shape, pose_at(position))
}
