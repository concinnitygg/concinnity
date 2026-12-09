//! Rewrites source-backed assets into the inline data the compile pass expects:
//! a `.glb` or `.fbx` reference becomes vertices, a skeleton, or animation
//! tracks in the asset's own args. Runs before anything else reads them.

mod animation;
mod mesh;

#[cfg(test)]
mod fixtures;

pub(in crate::pipeline) use animation::{desugar_animation_imports, desugar_root_motion};
pub(in crate::pipeline) use mesh::{desugar_meshes, desugar_skinned_meshes};

use super::pack::MeshCacheEntry;
use crate::authoring::registry::RegisteredType;
use crate::authoring::world::WorldJsonlAsset;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::SkinSelector;
use serde::Deserialize;

// How many assets the import passes will read a source file for: every
// source-backed mesh the payload cache missed, and every source-backed
// animation.
pub(in crate::pipeline) fn pending_imports(
    assets: &[WorldJsonlAsset],
    mesh_cache: &std::collections::HashMap<String, MeshCacheEntry>,
) -> u32 {
    let pending = assets.iter().filter(|asset| match asset.asset_type {
        RegisteredType::Mesh => {
            mesh::MeshFormat::of(mesh::source_arg(asset)).is_some()
                && !mesh::cached(mesh_cache, asset)
        }
        RegisteredType::SkinnedMesh => {
            (asset.args.get("character_model").is_some() || !mesh::source_arg(asset).is_empty())
                && !mesh::cached(mesh_cache, asset)
        }
        RegisteredType::Animation => !mesh::source_arg(asset).is_empty(),
        _ => false,
    });
    u32::saturating_from(pending.count())
}

// The slice of its source file a SkinnedMesh asset selects; absent args mean
// the whole of the file's first skinned mesh.
fn skin_selector(asset: &WorldJsonlAsset) -> Result<SkinSelector, String> {
    SkinSelector::deserialize(&asset.args)
        .map_err(|e| format!("Asset '{}': invalid source selector: {e}", asset.id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::desugar::fixtures::hit_cache;
    use crate::pipeline::fixtures::wja;

    #[test]
    fn pending_imports_counts_source_backed_assets_the_cache_missed() {
        let assets = [
            wja(
                "glb",
                RegisteredType::Mesh,
                serde_json::json!({"source": "a.glb"}),
            ),
            wja(
                "fbx",
                RegisteredType::Mesh,
                serde_json::json!({"source": "b.FBX"}),
            ),
            wja(
                "cached",
                RegisteredType::Mesh,
                serde_json::json!({"source": "c.glb"}),
            ),
            wja(
                "inline",
                RegisteredType::Mesh,
                serde_json::json!({"vertices": []}),
            ),
            wja(
                "skin",
                RegisteredType::SkinnedMesh,
                serde_json::json!({"source": "d.fbx"}),
            ),
            wja(
                "walk",
                RegisteredType::Animation,
                serde_json::json!({"source": "d.glb"}),
            ),
            wja("still", RegisteredType::Animation, serde_json::json!({})),
            wja(
                "box",
                RegisteredType::ProceduralMesh,
                serde_json::json!({"source": "e.glb"}),
            ),
        ];
        assert_eq!(pending_imports(&assets, &hit_cache("cached")), 4);
    }
}
