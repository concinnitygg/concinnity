use crate::components::Transform;
use crate::ecs::Entity;
use crate::ecs::asset_id::AssetId;

/// Runtime-only event requesting that a copy of an existing placement be created
/// in the world at runtime. The symmetric counterpart to `DespawnRequest`.
///
/// `template` names a placement already present in the world; the new instance
/// reuses that placement's geometry and material at a fresh `transform`. A
/// `name` registers the instance so it can later be addressed (despawned,
/// reparented) like any authored placement; `None` spawns a transient copy,
/// like a Spawner's cadence spawns. An optional `lifetime_secs` attaches a
/// Lifetime so the instance auto-despawns after that many seconds, the churn
/// that lets freed draw slots be recycled. The renderer reads these from its
/// `Events<SpawnRequest>` queue each step. World authors never declare this type
/// directly.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpawnRequest {
    /// The placement to copy geometry and material from.
    pub template: AssetId,
    /// Name to register the instance under, or `None` for a transient copy.
    pub name: Option<AssetId>,
    /// The entity to build the instance on, already placed by
    /// [`reserve_copy`](crate::simulation::spawn::reserve_copy), or `None` for
    /// a new one. It is despawned when no copy can be made, and one despawned
    /// before the request is read is not copied into.
    pub entity: Option<Entity>,
    /// Where to place the new instance. A reserved `entity` is built where it
    /// stands instead, so a move made since the request holds.
    pub transform: Transform,
    /// Seconds before the instance auto-despawns, when set.
    pub lifetime_secs: Option<f32>,
}
