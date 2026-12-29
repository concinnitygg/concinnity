// What is logged when a collider gets no body because every reserved one is in
// use.

use alloc::format;
use alloc::string::String;

use crate::components::{Identity, SpawnedFrom};
use crate::ecs::asset_id::AssetId;
use crate::ecs::{Entity, PipelineContext};

use super::index::SortedSet;

/// The assets already reported as refused a body in play, and how to name one.
#[derive(Debug)]
pub(crate) struct Refusals {
    name_of: fn(AssetId) -> Option<String>,
    // One entry per placement copied, however many of its copies are refused;
    // `None` stands for every entity with neither a template nor an id.
    reported: SortedSet<Option<AssetId>>,
}

impl Default for Refusals {
    fn default() -> Self {
        Self::naming(|_| None)
    }
}

impl Refusals {
    /// Refusals that name an asset by `name_of`, or by its id when that has no
    /// name for it.
    pub(crate) fn naming(name_of: fn(AssetId) -> Option<String>) -> Self {
        Self {
            name_of,
            reported: SortedSet::default(),
        }
    }

    /// The error for `entity`, refused a body as the world starts.
    pub(crate) fn at_start(
        &self,
        ctx: &PipelineContext<'_>,
        entity: Entity,
        position: [f32; 3],
        body_cap: u32,
    ) -> String {
        let id = ctx.get::<Identity>(entity).map(|i| i.id());
        format!(
            "physics: no body for the collider of {} at {position:?}, so it neither moves nor \
             collides: all {body_cap} reserved bodies are in use",
            self.label(id)
        )
    }

    /// The error for `entity`, refused a body in play, or `None` when one from
    /// the same placement was reported before.
    pub(crate) fn in_play(
        &mut self,
        ctx: &PipelineContext<'_>,
        entity: Entity,
        body_cap: u32,
    ) -> Option<String> {
        let template = ctx.get::<SpawnedFrom>(entity).map(|from| from.0);
        let id = template.or_else(|| ctx.get::<Identity>(entity).map(|i| i.id()));
        if !self.reported.insert(id) {
            return None;
        }
        let (copy, or) = if template.is_some() {
            ("a copy of ", "")
        } else {
            ("", ", or restart the world if an edit to it added this")
        };
        Some(format!(
            "physics: no body for {copy}{}, added while the world runs, so it neither moves nor \
             collides: all {body_cap} reserved bodies are in use. Set `spawn_headroom` in the \
             PhysicsConfig to the most spawned props with a collider alive at once{or}",
            self.label(id)
        ))
    }

    fn label(&self, id: Option<AssetId>) -> String {
        match id {
            Some(id) => match (self.name_of)(id) {
                Some(name) => format!("'{name}'"),
                None => format!("asset {id}"),
            },
            None => String::from("an unnamed entity"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::World;

    #[test]
    fn copies_of_one_placement_are_reported_once_under_its_name() {
        let mut world = World::new();
        let copies = [(); 2].map(|()| world.push(SpawnedFrom(AssetId(3))));
        let other = world.push(SpawnedFrom(AssetId(4)));
        let mut refusals = Refusals::naming(|id| (id.0 == 3).then(|| String::from("crate")));
        let ctx = world.context();

        let first = refusals.in_play(&ctx, copies[0], 5).expect("reported");
        assert!(first.contains("a copy of 'crate'"), "{first}");
        assert!(first.contains("`spawn_headroom`"), "{first}");
        assert_eq!(refusals.in_play(&ctx, copies[1], 5), None);

        let second = refusals.in_play(&ctx, other, 5).expect("another placement");
        assert!(second.contains("a copy of asset #4"), "{second}");
    }
}
