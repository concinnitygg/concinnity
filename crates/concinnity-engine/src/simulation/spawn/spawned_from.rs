use crate::ecs::asset_id::AssetId;

/// Runtime-only: the placement a spawned copy was made from, so an unnamed copy
/// can be traced to an asset the world declares.
#[derive(Debug, Clone, Copy)]
pub struct SpawnedFrom(pub AssetId);
