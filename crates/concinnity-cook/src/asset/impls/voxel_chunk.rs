use concinnity_engine::components::VoxelChunk;

use crate::authoring::registry::RegisteredType;
use crate::authoring::world::WorldJsonlAsset;

// The args of the BlockType named `name`, among the world's assets.
fn block_type_args<'a>(assets: &'a [WorldJsonlAsset], name: &str) -> Option<&'a serde_json::Value> {
    assets
        .iter()
        .find(|a| a.asset_type == RegisteredType::BlockType && a.id == name)
        .map(|a| &a.args)
}

impl crate::asset::BuildAsset for VoxelChunk {
    fn compile_payload(
        args: &serde_json::Value,
        ctx: &crate::asset::BuildCtx<'_>,
    ) -> std::io::Result<Vec<u8>> {
        crate::compile::geometry::compile_voxel_chunk_payload(args, |name| {
            block_type_args(ctx.all_assets, name).cloned()
        })
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    // The block types the palette names give each face its color and UVs.
    fn dependency_args(
        args: &serde_json::Value,
        ctx: &crate::asset::BuildCtx<'_>,
    ) -> Vec<serde_json::Value> {
        let palette = args.get("palette").and_then(|v| v.as_array());
        palette
            .into_iter()
            .flatten()
            .filter_map(|v| block_type_args(ctx.all_assets, v.as_str()?).cloned())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::{BuildAsset, BuildCtx};
    use crate::authoring::world::WorldJsonlAsset;

    fn block_type(name: &str) -> WorldJsonlAsset {
        WorldJsonlAsset {
            id: name.to_string(),
            asset_type: RegisteredType::BlockType,
            args: serde_json::json!({"solid": true}),
        }
    }

    fn args() -> serde_json::Value {
        serde_json::json!({"dim": [1, 1, 1], "palette": ["stone"], "blocks": [0]})
    }

    #[test]
    fn the_palette_resolves_against_sibling_block_type_assets() {
        let assets = [block_type("stone")];
        let ctx = BuildCtx::new(
            "chunk",
            concinnity_core::platform::PlatformSet::single(
                concinnity_core::platform::Platform::Metal,
            ),
            None,
            &assets,
        );
        let payload = VoxelChunk::compile_payload(&args(), &ctx).expect("chunk compiles");
        let expected = crate::compile::geometry::compile_voxel_chunk_payload(&args(), |_| {
            Some(serde_json::json!({"solid": true}))
        })
        .unwrap();
        assert_eq!(payload, expected);
    }

    // Editing a block type the palette names has to miss the chunk's cache.
    #[test]
    fn a_chunk_depends_on_the_block_types_its_palette_names() {
        let assets = [block_type("dirt"), block_type("stone")];
        let ctx = BuildCtx::new(
            "chunk",
            concinnity_core::platform::PlatformSet::single(
                concinnity_core::platform::Platform::Metal,
            ),
            None,
            &assets,
        );
        assert_eq!(
            VoxelChunk::dependency_args(&args(), &ctx),
            [assets[1].args.clone()]
        );
    }

    #[test]
    fn a_block_type_with_another_name_does_not_satisfy_the_palette() {
        let assets = [block_type("dirt")];
        let ctx = BuildCtx::new(
            "chunk",
            concinnity_core::platform::PlatformSet::single(
                concinnity_core::platform::Platform::Metal,
            ),
            None,
            &assets,
        );
        let err = VoxelChunk::compile_payload(&args(), &ctx).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(
            err.to_string()
                .contains("palette entry 'stone' has no matching BlockType"),
            "got: {err}"
        );
    }

    #[test]
    fn a_compile_error_is_reported_as_invalid_data() {
        let ctx = BuildCtx::new(
            "chunk",
            concinnity_core::platform::PlatformSet::single(
                concinnity_core::platform::Platform::Metal,
            ),
            None,
            &[],
        );
        let err = VoxelChunk::compile_payload(&serde_json::json!({}), &ctx).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("dim"), "got: {err}");
    }
}
