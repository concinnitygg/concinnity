//! The input-driven camera controllers. Each is an internal system, built by
//! the host's system table from a `Camera3D`'s controller settings.

/// First-person / fly-through camera controller. `pub` so the editor crate can
/// zero the controller's velocity behind an externally driven pose.
pub mod camera;
pub(crate) mod held;
pub(crate) mod interact_event;
pub(crate) mod interactable;
mod look_controls;
mod move_command;
pub(crate) mod pickup;
/// Third-person character controller, built instead of the first-person one
/// when the controlling camera's controller has a `follow` block.
pub mod third_person;

pub use move_command::MoveCommand;

use crate::components::{Camera3D, CameraController};
use crate::ecs::World;

// The controller of the first controlled `Camera3D`: first-person without a
// `follow` block, third-person with one. A `controller: null` camera gets none.
// One a CameraTrack drives gets one that waits for the track to be removed.
fn controlled_camera(world: &World) -> Option<CameraController> {
    world.query::<Camera3D>().find_map(|c| c.controller.clone())
}

#[cfg(test)]
mod tests {
    use crate::components::{
        Camera3D, CameraController, CameraTrack, CameraTrackArgs, CameraTravel, FrameInput,
        PhysicsConfig,
    };
    use crate::ecs::World;
    use crate::simulation::camera::camera3d::Camera3DArgs;
    use alloc::vec;

    // The player's input does nothing while a track the world starts with
    // drives the camera, and walks it from where the track left it once the
    // track is removed. A track added after that takes the camera again.
    #[test]
    fn removing_the_track_hands_the_camera_to_its_controller() {
        let mut world = World::new();
        world.add_component(Camera3D::bake(Camera3DArgs {
            controller: Some(CameraController {
                free_fly: false,
                ..CameraController::default()
            }),
            ..Camera3DArgs::default()
        }));
        let path = CameraTrack::bake(CameraTrackArgs {
            travel: vec![CameraTravel {
                direction: [1.0, 0.0, 0.0],
                distance: 100.0,
                speed: 6.0,
                ..CameraTravel::default()
            }],
            ..CameraTrackArgs::default()
        });
        let track = world.push(path.clone());
        world.add_component(PhysicsConfig::default());
        world.add_component(FrameInput {
            forward: true,
            ..FrameInput::default()
        });
        world
            .start(crate::schedule::HEADLESS_SYSTEMS)
            .expect("the test world starts");
        let position = |world: &World| world.query::<Camera3D>().next().unwrap().position;

        for _ in 0..60 {
            world.step();
        }
        let left = position(&world);
        assert!((left[0] - 6.0).abs() < 1e-3, "the track moved it: {left:?}");
        assert_eq!(left[2], 0.0, "the input did not");

        world.despawn(track);
        for _ in 0..60 {
            world.step();
        }
        let walked = position(&world);
        assert!(
            (walked[0] - left[0]).abs() < 0.01,
            "off the track: {walked:?}"
        );
        assert!(walked[2] < -0.3, "the input walks it: {walked:?}");

        // Its first step starts the track, so 60 more play a second of it.
        world.push(path);
        for _ in 0..61 {
            world.step();
        }
        let again = position(&world);
        assert!(
            (again[0] - walked[0] - 6.0).abs() < 0.01 && (again[2] - walked[2]).abs() < 0.05,
            "tracked again from where it stood: {walked:?} to {again:?}"
        );
    }
}
