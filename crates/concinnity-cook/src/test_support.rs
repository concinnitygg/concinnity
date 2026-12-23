// Fixtures shared by the crate's unit tests.

use crate::authoring::registry::RegisteredType;
use crate::authoring::world::WorldJsonlAsset;

// An entry of `asset_type` with handle `id` and the given args.
pub(crate) fn asset(
    id: &str,
    asset_type: RegisteredType,
    args: serde_json::Value,
) -> WorldJsonlAsset {
    WorldJsonlAsset {
        id: id.to_string(),
        asset_type,
        args,
    }
}

// Args for a Mesh with one inline triangle, `size` across.
pub(crate) fn triangle_mesh_args(size: f32) -> serde_json::Value {
    serde_json::json!({
        "vertices": [
            {"pos": [0, 0, 0], "color": [1, 1, 1], "uv": [0, 0]},
            {"pos": [size, 0, 0], "color": [1, 1, 1], "uv": [1, 0]},
            {"pos": [0, size, 0], "color": [1, 1, 1], "uv": [0, 1]},
        ],
        "indices": [0, 1, 2],
    })
}
