//! What an asset draws, and the world-space box around it: for a tool that
//! points the camera at part of a running world. Reading one is off the frame
//! path.

use alloc::vec::Vec;

use crate::components::{RenderHandle, SkeletonPose};
use crate::ecs::World;
use crate::ecs::asset_id::AssetId;
use crate::gfx::frustum::transform_aabb;
use crate::gfx::render_types::{DrawIndex, SkinnedIndex};
use crate::render::probe::seed::fold_world_bounds;
use crate::render::scene_state::SceneState;

/// A world-space box, as its lower and upper corners.
pub type WorldBox = ([f32; 3], [f32; 3]);

/// The box around each [`InstancedProp`](crate::components::InstancedProp)'s
/// instances, by its asset id. Its instances are baked into one cluster that
/// never moves, and its entity goes once they are.
#[derive(Debug, Default)]
pub struct InstancedBounds(pub Vec<(AssetId, WorldBox)>);

/// Everything an asset and its descendants draw.
#[derive(Debug, Default)]
pub struct Drawn {
    draws: Vec<DrawIndex>,
    skinned: Vec<SkinnedIndex>,
    instanced: Vec<WorldBox>,
}

impl Drawn {
    /// What the asset `id` and its descendants in `world` draw.
    pub fn of(world: &mut World, id: AssetId) -> Self {
        let ctx = world.context();
        let mut drawn = Self::default();
        if let Some(bounds) = ctx.resource::<InstancedBounds>() {
            let own = bounds.0.iter().filter(|(of, _)| *of == id);
            drawn.instanced.extend(own.map(|(_, bounds)| *bounds));
        }
        let Some(root) = ctx.entity_of(id) else {
            return drawn;
        };
        for entity in crate::render::spawn::collect_subtree(&ctx, root) {
            if let Some(handle) = ctx.get::<RenderHandle>(entity) {
                drawn.draws.extend(handle.draws.iter().copied());
            }
            if let Some(pose) = ctx.get::<SkeletonPose>(entity) {
                drawn.skinned.push(pose.skinned_index);
            }
        }
        drawn
    }

    /// The box around all of it that `scene` shows, or `None` when it shows
    /// nothing with a box. A skinned mesh counts as it stands unposed.
    pub fn world_bounds(&self, scene: &SceneState) -> Option<WorldBox> {
        let draws = self
            .draws
            .iter()
            .filter_map(|index| scene.draw.objects.get(index.index()))
            .filter(|object| object.visible)
            .map(|object| (object.bb_min, object.bb_max));
        let skinned = self
            .skinned
            .iter()
            .filter_map(|index| scene.skinned.draw_objects.get(index.index()))
            .filter(|object| object.visible)
            .map(|object| transform_aabb(object.local_bb_min, object.local_bb_max, object.model));
        fold_world_bounds(draws.chain(skinned).chain(self.instanced.iter().copied()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::Children;
    use crate::ecs::handle::SkinnedMeshHandle;
    use crate::render::backend::SceneHost;
    use crate::render::backend::recording::recording_backend;
    use crate::simulation::animation::skeleton::Skeleton;
    use crate::test_support::{draw_object, skinned_draw_object};

    // A parent drawing nothing, over one child with a draw and one skinned.
    #[test]
    fn the_box_holds_every_kind_of_draw_under_the_asset() {
        let (_, backend) = recording_backend();
        let mut backend = backend.with_scene();
        let scene = backend.scene_mut().unwrap();
        for (min, visible) in [(4.0, true), (-50.0, false)] {
            let mut object = draw_object();
            (object.bb_min, object.bb_max) = ([min; 3], [min + 1.0; 3]);
            object.visible = visible;
            scene.draw.objects.push(object);
        }
        scene.skinned.draw_objects.push(skinned_draw_object());

        let mut world = World::new();
        let [drawing_id, root_id, empty_id] = [AssetId(1), AssetId(2), AssetId(3)];
        let drawing = world.push_identified(
            drawing_id,
            RenderHandle {
                draws: [DrawIndex(0), DrawIndex(1)].into(),
            },
        );
        let skinned = world.push(SkeletonPose::new(
            SkinnedMeshHandle::new(0),
            SkinnedIndex(0),
            Skeleton::new(Vec::new()),
        ));
        world.push_identified(root_id, Children([drawing, skinned].into()));
        world.push_identified(empty_id, Children([].into()));

        let bounds = |world: &mut World, id| Drawn::of(world, id).world_bounds(scene);
        assert_eq!(bounds(&mut world, drawing_id), Some(([4.0; 3], [5.0; 3])));
        assert_eq!(bounds(&mut world, root_id), Some(([-1.0; 3], [5.0; 3])));
        assert_eq!(bounds(&mut world, empty_id), None);
    }
}
