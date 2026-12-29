// Where a behavior finds an entity and how it moves one: a character's
// `CharacterRig`, else the `Transform`, or for a camera its `Camera3D` pose, so
// behaviors can reach and move the player. The rig comes first because a
// character's `Transform`, when it has one, stays where it was authored.

use crate::components::{Camera3D, CameraTrack, CharacterRig, Transform};
use crate::ecs::asset_id::AssetId;
use crate::ecs::{ComponentStorage, Entity, PipelineContext};

/// The world-space position `entity` answers with, or `None` when nothing on
/// it says where it is.
pub(crate) fn of(components: &ComponentStorage, entity: Entity) -> Option<[f32; 3]> {
    if let Some(rig) = components.get::<CharacterRig>(entity) {
        return Some(rig.position);
    }
    if let Some(transform) = components.get::<Transform>(entity) {
        return Some(transform.position);
    }
    components
        .get::<Camera3D>(entity)
        .map(|camera| camera.position)
}

/// Where the asset `id` is, as a behavior's `position` reads it. `None` while it
/// has no entity, or its entity no position.
pub fn position_of(ctx: &PipelineContext<'_>, id: AssetId) -> Option<[f32; 3]> {
    of(ctx.components, ctx.entity_of(id)?)
}

/// The transform a `set_transform` on `entity` starts from: its own, a
/// character's place and facing, or a camera's pose with pitch as the `x`
/// rotation and yaw as the `y`.
pub(crate) fn transform_of(components: &ComponentStorage, entity: Entity) -> Option<Transform> {
    if let Some(rig) = components.get::<CharacterRig>(entity) {
        return Some(rig.placement());
    }
    if let Some(transform) = components.get::<Transform>(entity) {
        return Some(*transform);
    }
    components.get::<Camera3D>(entity).map(|camera| Transform {
        position: camera.position,
        rotation_deg: [camera.pitch.to_degrees(), camera.yaw.to_degrees(), 0.0],
        ..Transform::default()
    })
}

/// What a `set_transform` moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Moved {
    /// The entity's own transform, or the character it carries.
    Transform,
    /// The pose of the camera it carries.
    Camera,
    /// Nothing: the entity has none of them.
    Nothing,
}

/// Write `transform` onto `entity` the way [`transform_of`] read it.
pub(crate) fn write(
    components: &mut ComponentStorage,
    entity: Entity,
    transform: Transform,
) -> Moved {
    if let Some(rig) = components.get_mut::<CharacterRig>(entity) {
        rig.place(&transform);
        return Moved::Transform;
    }
    if let Some(current) = components.get_mut::<Transform>(entity) {
        *current = transform;
        return Moved::Transform;
    }
    let Some(camera) = components.get_mut::<Camera3D>(entity) else {
        return Moved::Nothing;
    };
    camera.set_pose(
        transform.position,
        transform.rotation_deg[1].to_radians(),
        transform.rotation_deg[0].to_radians(),
    );
    Moved::Camera
}

/// What rewrites `camera`'s pose every tick, undoing a write to it from
/// anywhere else: the world's [`CameraTrack`], or the camera's follow
/// controller. `None` for a camera that keeps what is written to it.
pub fn camera_driver(ctx: &PipelineContext<'_>, camera: Entity) -> Option<&'static str> {
    if ctx.query::<CameraTrack>().next().is_some() {
        return Some("the world's CameraTrack");
    }
    let follows = ctx
        .get::<Camera3D>(camera)
        .and_then(|c| c.controller.as_ref())
        .is_some_and(|c| c.follow.is_some());
    follows.then_some("its follow controller")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::cook::Camera3D as Camera3DArgs;

    #[test]
    fn a_transform_answers_for_its_entity() {
        let mut components = ComponentStorage::default();
        let entity = components.spawn();
        components.insert_typed(
            entity,
            Transform {
                position: [1.0, 2.0, 3.0],
                ..Default::default()
            },
        );
        assert_eq!(of(&components, entity), Some([1.0, 2.0, 3.0]));
    }

    // The camera carries its pose on Camera3D, so a behavior naming it gets a
    // position rather than nothing.
    #[test]
    fn a_camera_answers_from_its_own_pose() {
        let mut components = ComponentStorage::default();
        let entity = components.spawn();
        components.insert_typed(
            entity,
            Camera3D::bake(Camera3DArgs {
                position: [4.0, 5.0, 6.0],
                ..Default::default()
            }),
        );
        assert_eq!(of(&components, entity), Some([4.0, 5.0, 6.0]));
    }

    // What the camera systems wrote is what answers, not what it was authored
    // with.
    #[test]
    fn a_camera_answers_where_it_moved_to() {
        let mut components = ComponentStorage::default();
        let entity = components.spawn();
        components.insert_typed(entity, Camera3D::bake(Camera3DArgs::default()));
        components
            .get_mut::<Camera3D>(entity)
            .expect("the camera is there")
            .position = [0.0, 0.0, -12.0];
        assert_eq!(of(&components, entity), Some([0.0, 0.0, -12.0]));
    }

    // A character answers from its rig, over a Transform left where it was
    // authored, facing its authored yaw plus the turn it has made since.
    #[test]
    fn a_character_reads_and_writes_its_rig() {
        use crate::ecs::SkinnedMeshHandle;
        use crate::gfx::render_types::SkinnedIndex;
        let authored = Transform {
            position: [1.0, 0.0, 2.0],
            rotation_deg: [0.0, 90.0, 0.0],
            scale: [2.0; 3],
        };
        let mut rig = CharacterRig::new(
            SkinnedMeshHandle::new(0),
            SkinnedIndex(0),
            authored.model_matrix(),
            0.6,
            0.3,
        )
        .with_base_yaw(90f32.to_radians());
        rig.position = [5.0, 0.5, 6.0];
        rig.yaw = 0.3;
        let mut components = ComponentStorage::default();
        let entity = components.spawn();
        components.insert_typed(entity, authored);
        components.insert_typed(entity, rig);
        assert_eq!(of(&components, entity), Some([5.0, 0.5, 6.0]));

        // A position alone keeps the exact facing.
        let mut transform = transform_of(&components, entity).expect("a character's place");
        assert!((transform.rotation_deg[1] - (90.0 + 0.3f32.to_degrees())).abs() < 1e-3);
        transform.position = [7.0, 0.0, 8.0];
        assert_eq!(write(&mut components, entity, transform), Moved::Transform);
        let rig = components.get::<CharacterRig>(entity).expect("the rig");
        assert_eq!((rig.position, rig.yaw), ([7.0, 0.0, 8.0], 0.3));
        assert!(rig.moved, "the renderer is told");

        // A rotation alone keeps the exact position, and only its yaw counts:
        // the mesh is drawn as if it had been authored facing that way.
        let mut transform = transform_of(&components, entity).expect("a character's place");
        transform.rotation_deg = [20.0, 180.0, 30.0];
        transform.scale = [9.0; 3];
        write(&mut components, entity, transform);
        let rig = components.get::<CharacterRig>(entity).expect("the rig");
        assert_eq!(rig.position, [7.0, 0.0, 8.0]);
        assert_eq!(rig.drawn_yaw, rig.yaw);
        let expected = Transform {
            position: [7.0, 0.0, 8.0],
            rotation_deg: [0.0, 180.0, 0.0],
            scale: [2.0; 3],
        }
        .model_matrix();
        for (drawn, expected) in rig.model().iter().flatten().zip(expected.iter().flatten()) {
            assert!((drawn - expected).abs() < 1e-5, "{drawn} vs {expected}");
        }
    }

    // A camera that also carries a Transform answers from it, so the general
    // rule keeps deciding and the camera pose is only the fallback.
    #[test]
    fn a_transform_wins_over_the_camera_pose() {
        let mut components = ComponentStorage::default();
        let entity = components.spawn();
        components.insert_typed(
            entity,
            Camera3D::bake(Camera3DArgs {
                position: [4.0, 5.0, 6.0],
                ..Default::default()
            }),
        );
        components.insert_typed(
            entity,
            Transform {
                position: [7.0, 8.0, 9.0],
                ..Default::default()
            },
        );
        assert_eq!(of(&components, entity), Some([7.0, 8.0, 9.0]));
    }

    #[test]
    fn an_entity_with_neither_has_no_position() {
        let mut components = ComponentStorage::default();
        let entity = components.spawn();
        assert_eq!(of(&components, entity), None);
    }

    #[test]
    fn a_camera_pose_reads_as_a_transform_and_writes_back() {
        let mut components = ComponentStorage::default();
        let entity = components.spawn();
        components.insert_typed(
            entity,
            Camera3D::bake(Camera3DArgs {
                position: [1.0, 2.0, 3.0],
                yaw: 0.5,
                pitch: -0.25,
                ..Default::default()
            }),
        );
        let mut transform = transform_of(&components, entity).expect("a camera pose");
        assert_eq!(transform.position, [1.0, 2.0, 3.0]);
        assert!((transform.rotation_deg[0] - (-0.25f32).to_degrees()).abs() < 1e-4);
        assert!((transform.rotation_deg[1] - 0.5f32.to_degrees()).abs() < 1e-4);

        transform.position = [9.0, 8.0, 7.0];
        transform.rotation_deg = [10.0, 90.0, 45.0];
        assert_eq!(write(&mut components, entity, transform), Moved::Camera);
        let camera = components.get::<Camera3D>(entity).expect("the camera");
        assert_eq!(camera.position, [9.0, 8.0, 7.0]);
        assert!((camera.yaw - core::f32::consts::FRAC_PI_2).abs() < 1e-5);
        assert!((camera.pitch - 10f32.to_radians()).abs() < 1e-5);
        let expected = crate::gfx::camera::view_matrix(camera.position, camera.yaw, camera.pitch);
        assert_eq!(camera.view_matrix, expected);
    }

    #[test]
    fn an_entity_with_neither_pose_is_not_written() {
        let mut components = ComponentStorage::default();
        let entity = components.spawn();
        assert!(transform_of(&components, entity).is_none());
        assert_eq!(
            write(&mut components, entity, Transform::default()),
            Moved::Nothing
        );
    }

    #[test]
    fn a_camera_is_driven_by_a_track_or_a_follow_controller() {
        use crate::components::{CameraController, FollowController};
        use crate::ecs::World;

        let mut world = World::new();
        let free = world.push(Camera3D::bake(Camera3DArgs::default()));
        let follow = world.push(Camera3D::bake(Camera3DArgs {
            controller: Some(CameraController {
                follow: Some(FollowController::default()),
                ..CameraController::default()
            }),
            ..Default::default()
        }));
        assert_eq!(camera_driver(&world.context(), free), None);
        assert!(camera_driver(&world.context(), follow).is_some());
        world.push(CameraTrack::default());
        assert!(camera_driver(&world.context(), free).is_some());
    }
}
