// The `BuildAsset` impls of the resource assets whose payload is one call into
// their compiler: the decoders and generators in `crate::compile`.

use concinnity_host::store::source::Root;
use std::path::PathBuf;

use concinnity_core::platform::{Platform, PlatformSet};

use concinnity_engine::components::{
    AudioClip, ColorLut, CubemapTexture, EnvironmentMap, Font, Mesh, Texture,
};
use concinnity_engine::resource::TextureRole;

use crate::asset::{BuildAsset, BuildCtx, SourceFiles};

// The files a resource keyed by `source` reads under `root`: the source itself,
// the files a text `.gltf` names beside it, and a character model's own source.
pub(super) fn source_files(args: &serde_json::Value, root: Option<&Root>) -> SourceFiles {
    let source = args
        .get("source")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    let mut files: Vec<PathBuf> = source
        .and_then(|s| concinnity_host::store::source::resolve(s, root).ok())
        .into_iter()
        .collect();
    if let Some(src) = source
        && src.to_lowercase().ends_with(".gltf")
    {
        files.extend(crate::import::gltf_source::referenced_files(src, root));
    }
    if let Some(arg) = args.get("character_model").and_then(|v| {
        serde_json::from_value::<crate::compile::character::import::CharacterModelArg>(v.clone())
            .ok()
    }) {
        files.extend(arg.source_files(root));
    }
    SourceFiles::Extra(files)
}

impl BuildAsset for AudioClip {
    fn compile_payload(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> std::io::Result<Vec<u8>> {
        crate::compile::audio_clip::compile_audio_clip_payload(args, ctx.root)
            .map_err(std::io::Error::from)
    }

    fn source_files(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> SourceFiles {
        source_files(args, ctx.root)
    }
}

impl BuildAsset for Texture {
    fn compile_payload(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> std::io::Result<Vec<u8>> {
        let classes = match texture_shape(ctx) {
            TextureShape::Native => false,
            TextureShape::Classes => true,
            TextureShape::Mixed => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    format!(
                        "Texture '{}': {} stores scene textures in size classes and the other \
                         targets do not; cook them separately",
                        ctx.name,
                        class_takers(ctx.targets)
                    ),
                ));
            }
        };
        crate::compile::texture::compile_texture_payload(args, ctx.root, classes)
            .map_err(std::io::Error::from)
    }

    // A class payload keys on how classes are shaped. A mixed set keys on
    // itself, so no cached payload stands in for its refusal.
    fn target_key(ctx: &BuildCtx<'_>) -> Option<String> {
        match texture_shape(ctx) {
            TextureShape::Native => None,
            TextureShape::Classes => Some(crate::compile::texture_class::shape_key()),
            TextureShape::Mixed => Some(ctx.targets.key()),
        }
    }

    fn source_files(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> SourceFiles {
        source_files(args, ctx.root)
    }
}

// The shape a texture cooks to for a set of targets.
#[derive(Debug, PartialEq, Eq)]
enum TextureShape {
    // As the source gives it, with its own mip chain.
    Native,
    // Reshaped to a size class.
    Classes,
    // A scene texture for targets that disagree, which one payload cannot be.
    Mixed,
}

// A scene texture takes classes where every target does; anything else keeps
// its native shape.
fn texture_shape(ctx: &BuildCtx<'_>) -> TextureShape {
    let targets = ctx.targets;
    if ctx.texture_role != TextureRole::Scene
        || !targets.iter().any(Platform::takes_texture_classes)
    {
        TextureShape::Native
    } else if targets.iter().all(Platform::takes_texture_classes) {
        TextureShape::Classes
    } else {
        TextureShape::Mixed
    }
}

// The targets in `targets` that take textures in classes, by label.
fn class_takers(targets: PlatformSet) -> String {
    targets
        .iter()
        .filter(|p| p.takes_texture_classes())
        .map(Platform::label)
        .collect::<Vec<_>>()
        .join(", ")
}

impl BuildAsset for CubemapTexture {
    fn compile_payload(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> std::io::Result<Vec<u8>> {
        crate::compile::cubemap::compile_cubemap_payload(args, ctx.root)
            .map_err(std::io::Error::from)
    }

    fn source_files(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> SourceFiles {
        source_files(args, ctx.root)
    }
}

impl BuildAsset for EnvironmentMap {
    fn compile_payload(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> std::io::Result<Vec<u8>> {
        crate::compile::environment_map::compile_environment_map_payload(args, ctx.root)
            .map_err(std::io::Error::from)
    }

    fn source_files(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> SourceFiles {
        source_files(args, ctx.root)
    }

    // The display fields (`background`) never reach the convolution, so the
    // payload keys on the bake inputs alone and editing one reuses it.
    fn payload_key_args(args: &serde_json::Value) -> std::borrow::Cow<'_, serde_json::Value> {
        crate::compile::environment_map::environment_map_payload_key_args(args)
            .map_or(std::borrow::Cow::Borrowed(args), std::borrow::Cow::Owned)
    }

    fn compile_data(_: &str, args: &serde_json::Value) -> std::io::Result<Option<Vec<u8>>> {
        crate::compile::environment_map::compile_environment_map_data(args)
            .map(Some)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }
}

impl BuildAsset for ColorLut {
    fn compile_payload(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> std::io::Result<Vec<u8>> {
        crate::compile::color_lut::compile_color_lut_payload(args, ctx.root)
            .map_err(std::io::Error::from)
    }

    fn source_files(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> SourceFiles {
        source_files(args, ctx.root)
    }
}

impl BuildAsset for Font {
    fn compile_payload(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> std::io::Result<Vec<u8>> {
        crate::compile::font::compile_font_payload(args, ctx.root).map_err(std::io::Error::from)
    }

    // A Font keys its TTF source under `path`, not `source`.
    fn source_files(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> SourceFiles {
        SourceFiles::Extra(
            args.get("path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .and_then(|s| concinnity_host::store::source::resolve(s, ctx.root).ok())
                .into_iter()
                .collect(),
        )
    }
}

impl BuildAsset for Mesh {
    fn compile_payload(args: &serde_json::Value, _: &BuildCtx<'_>) -> std::io::Result<Vec<u8>> {
        crate::compile::mesh::compile_mesh_payload(args)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    fn source_files(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> SourceFiles {
        source_files(args, ctx.root)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(targets: PlatformSet) -> BuildCtx<'static> {
        BuildCtx::new("test", targets, None, &[])
    }

    fn checker() -> serde_json::Value {
        serde_json::json!({"generator": "checker", "resolution": 64})
    }

    fn ctx_as(targets: PlatformSet, texture_role: TextureRole) -> BuildCtx<'static> {
        BuildCtx {
            texture_role,
            ..ctx(targets)
        }
    }

    // A scene Texture keys its payload only on whether its target takes
    // classes, so every native cook shares one entry and a web cook keeps its
    // own.
    #[test]
    fn a_texture_keys_on_whether_its_target_takes_classes() {
        let metal = PlatformSet::single(Platform::Metal);
        let native: PlatformSet = [Platform::Metal, Platform::Vulkan].into_iter().collect();
        assert_eq!(Texture::target_key(&ctx(metal)), None);
        assert_eq!(Texture::target_key(&ctx(native)), None);
        let webgpu = PlatformSet::single(Platform::WebGpu);
        let web = Texture::target_key(&ctx(webgpu));
        assert!(web.is_some());
        let mixed: PlatformSet = [Platform::Metal, Platform::WebGpu].into_iter().collect();
        assert_ne!(
            Texture::target_key(&ctx(mixed)),
            web,
            "a web cook's payload is not reused"
        );
        for role in [TextureRole::Flat, TextureRole::CookOnly] {
            assert_eq!(Texture::target_key(&ctx_as(webgpu, role)), None, "{role:?}");
        }
    }

    // One payload cannot be both shapes, so a cook mixing the two kinds of
    // target is refused for a scene texture, naming the ones that take classes.
    #[test]
    fn a_cook_mixing_class_and_native_targets_is_refused() {
        let mixed: PlatformSet = [Platform::Metal, Platform::WebGpu].into_iter().collect();
        let err = Texture::compile_payload(&checker(), &ctx(mixed)).expect_err("refused");
        assert!(err.to_string().contains("WebGPU"), "{err}");
        assert!(
            Texture::compile_payload(&checker(), &ctx(PlatformSet::single(Platform::WebGpu)))
                .is_ok()
        );
        assert!(
            Texture::compile_payload(&checker(), &ctx(PlatformSet::single(Platform::Metal)))
                .is_ok()
        );
    }

    // A flat or cook-only texture keeps the shape it has on every target, so
    // a web cook leaves it as a native one would, beside native targets too.
    #[test]
    fn a_texture_outside_the_scene_keeps_its_shape() {
        let native =
            Texture::compile_payload(&checker(), &ctx(PlatformSet::single(Platform::Metal)))
                .expect("native");
        let mixed: PlatformSet = [Platform::Metal, Platform::WebGpu].into_iter().collect();
        for role in [TextureRole::Flat, TextureRole::CookOnly] {
            for targets in [PlatformSet::single(Platform::WebGpu), mixed] {
                let payload =
                    Texture::compile_payload(&checker(), &ctx_as(targets, role)).expect("compiles");
                assert_eq!(payload, native, "{role:?}");
            }
        }
    }
}
