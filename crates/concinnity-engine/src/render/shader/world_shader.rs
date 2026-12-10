//! The Shader asset: the authored schema (Shader, `ShaderStage`, and the
//! `ShaderPrograms` container the cook fills). The compile lives in
//! concinnity-cook (`compile::shader`); which programs a world shader compiles
//! to is `render::shader_programs::surface`.

use crate::ecs::PayloadLocator;
use alloc::string::String;
use alloc::vec::Vec;

use super::compiled::CompiledProgram;
use crate::render::shader::programs::surface::Sources;
use crate::render::shader::source::SourceFile;

/// One of the two files a [Shader](#shader) declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShaderStage {
    /// The `vertex` file, defining `transform`.
    Vertex,
    /// The `fragment` file, defining `shade`.
    Fragment,
}

/// Replaces how surfaces are shaded, and optionally how vertices are placed,
/// with HLSL functions of your own. One source serves every backend.
///
/// A Shader is optional: draws it does not claim use the engine's own lighting
/// and projection.
///
/// ```rust
/// # use concinnity_engine::components::Shader;
/// // Custom shading only; the engine still places every vertex.
/// let water = Shader {
///     fragment: "assets/shaders/water.hlsl".into(),
///     ..Default::default()
/// };
/// // Both hooks: a sway displacement, then the surface.
/// let reeds = Shader {
///     vertex: Some("assets/shaders/reeds_sway.hlsl".into()),
///     fragment: "assets/shaders/reeds.hlsl".into(),
///     ..Default::default()
/// };
/// assert!(water.vertex.is_none() && reeds.vertex.is_some());
/// ```
///
/// # The two hooks
///
/// Each file defines a function, not an entry point; the engine calls it from
/// its own pipeline:
///
/// ```hlsl
/// // the `fragment` file, required
/// float4 shade(VertexOut v, GpuObjectData od);
///
/// // the `vertex` file, optional
/// VertexOut transform(float4x4 model, float3 pos, float3 normal, float3 tangent,
///                     float3 color, float2 uv);
/// ```
///
/// `shade` returns linear color with alpha. `od` is the surface's material
/// record: `tint_roughness`, `emissive_metallic`, `albedo_index`,
/// `normal_index`, `emissive_map_index`, `orm_map_index` and
/// `bb_max_alpha_cutoff.w`. `transform` receives model-space attributes and
/// returns the projected vertex, so a displacement is
/// `return project_vertex(model, pos + offset, normal, tangent, color, uv);`.
/// Motion vectors rerun `transform` with the previous frame's inputs, so a
/// displacement should depend only on those inputs and `VIEW.elapsed`.
///
/// Both files compile inside the engine's main-pass source, so they declare no
/// bindings, registers, attributes or varyings of their own. A `shade` must not
/// read `v.object_id`; the record is `od`. The screen-space effects see the
/// material record's cutout, normal map and roughness, so a `discard` or a
/// custom normal or roughness changes only the lit color.
///
/// Both hooks can call:
///
/// - `shade_surface(v, od)`: the engine's PBR lighting.
/// - `project_vertex(model, pos, normal, tangent, color, uv)`: the engine's
///   projection.
/// - `material_param(index)`: parameter `index`, 0 to 7, of the
///   [Material](#material)'s `params`.
/// - `pool_sample(index, uv)`: a texture from the world's pool.
/// - `decode_normal_map(rg)`: a tangent-space normal from a normal-map texel.
/// - `shadow_factor_cascaded(world_pos, view_depth, screen_xy)`: the sun's
///   shadow term.
/// - `environment_specular(probe_mask_all(), world_pos, reflected, roughness,
///   radiance)`: the reflection environment.
/// - `irradiance_sample(normal)`: the diffuse environment.
/// - `light_distance_attenuation(dist, range)`: point light falloff.
/// - `VIEW`: the view block, with `vp`, `view_mat`, `elapsed`, `cam_x` /
///   `cam_y` / `cam_z` and `sky_rot`.
/// - `LIGHTS`: the light block, with `dir[]`, `pt[]`, `num_dir`, `num_pt` and
///   `ambient_intensity`.
/// - `SKY_DIR(d)`: a world direction in the environment map's frame.
///
/// `VertexOut` holds `position`, `world_pos`, `normal`, `tangent`, `bitangent`,
/// `uv`, `view_depth` and `color`.
///
/// # Parameters from the Material
///
/// Each [Material](#material) carries eight `params`, read with
/// `material_param(0)` through `material_param(7)`, so one Shader can be set up
/// differently by each material:
///
/// ```hlsl
/// // material_param(0): glow strength, material_param(1): pulses per second
/// float4 shade(VertexOut v, GpuObjectData od)
/// {
///     float pulse = 0.5 + 0.5 * sin(VIEW.elapsed * 6.2831 * material_param(1));
///     return shade_surface(v, od) + float4(od.tint_roughness.rgb * material_param(0) * pulse, 0.0);
/// }
/// ```
///
/// # More than one Shader
///
/// The first declared Shader is the world's default; a [Material](#material)
/// names another through its `shader` field. A world has at most 64 shader
/// buckets, and a Shader whose ground grows grass takes 2 to 4 extra.
///
/// [`InstancedProp`](#instancedprop), [`SkinnedMesh`](#skinnedmesh) and
/// [`VoxelWorld`](#voxelworld) draws always use the world default, so the build
/// fails if their Material names a Shader. Planar reflections also draw with the
/// world default.
///
/// `cn cook` compiles both files, so a player needs no shader compiler. A file
/// that fails to compile fails the build with each error at its file and line.
#[derive(
    Debug,
    Clone,
    Default,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::blob::BlobForm,
)]
pub struct Shader {
    /// Path to the `.hlsl` file defining `shade`. Required.
    #[asset(owned_file)]
    pub fragment: String,
    /// Path to the `.hlsl` file defining `transform`. Omit to keep the
    /// engine's own projection.
    #[serde(default)]
    #[asset(owned_file)]
    pub vertex: Option<String>,
    /// Injected at load time from `BlobAssetDef::payload`.
    #[serde(skip)]
    pub locator: Option<PayloadLocator>,
}

impl Shader {
    /// The declared path for `stage`, if that file is present.
    pub fn stage(&self, stage: ShaderStage) -> Option<&str> {
        match stage {
            ShaderStage::Vertex => self.vertex.as_deref(),
            ShaderStage::Fragment => Some(&self.fragment),
        }
    }
}

/// The compiled payload a [`Shader`] carries in the blob: the authored files
/// and every program the cook compiled from them. Written by the cook, decoded
/// once by the renderer at load.
///
/// The sources ride along for the reason an `SdfVolume`'s field does: an
/// artifact is only loadable while the engine template it was built against
/// still matches, and the renderer proves that by reassembling and digesting.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::blob::BlobForm,
)]
pub struct ShaderPrograms {
    /// The Shader's asset name, for diagnostics.
    pub name: String,
    /// The `vertex` file, when the Shader declares one.
    pub vertex: Option<ShaderSource>,
    /// The `fragment` file.
    pub fragment: ShaderSource,
    /// Compiled entries, in the order the cook emitted them.
    pub programs: Vec<CompiledProgram>,
}

/// An authored file as it was compiled (one of a Shader's files, or an
/// `SdfVolume`'s field): the path it was compiled under and its text.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::blob::BlobForm,
)]
pub struct ShaderSource {
    /// The path compiler diagnostics name the file by.
    pub path: String,
    /// The file's text.
    pub text: String,
}

impl ShaderSource {
    /// The file, borrowed.
    pub fn as_file(&self) -> SourceFile<'_> {
        SourceFile {
            path: &self.path,
            text: &self.text,
        }
    }
}

impl ShaderPrograms {
    /// The files, as the assembly splices them.
    pub fn sources(&self) -> Sources<'_> {
        Sources {
            vertex: self.vertex.as_ref().map(ShaderSource::as_file),
            fragment: self.fragment.as_file(),
        }
    }

    /// Serialize the payload for the blob.
    ///
    /// # Errors
    ///
    /// Returns an error if the payload does not serialize.
    pub fn encode(&self) -> Result<Vec<u8>, postcard::Error> {
        postcard::to_allocvec(self)
    }

    /// Read a payload back out of the blob.
    ///
    /// # Errors
    ///
    /// Returns an error if `bytes` do not decode as a payload.
    pub fn decode(bytes: &[u8]) -> Result<Self, postcard::Error> {
        postcard::from_bytes(bytes)
    }

    /// The artifact holding `entry`, if one was compiled from source matching
    /// `digest`. A mismatch is a stale artifact and reads as absent.
    pub fn artifact(&self, entry: &str, digest: u64) -> Option<&[u8]> {
        super::compiled::artifact(&self.programs, entry, digest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::Component;
    use alloc::string::ToString;
    use alloc::vec;

    #[test]
    fn a_stage_reads_its_declared_file() {
        let fragment_only = Shader {
            fragment: "f.hlsl".to_string(),
            ..Shader::default()
        };
        assert_eq!(fragment_only.stage(ShaderStage::Vertex), None);
        assert_eq!(fragment_only.stage(ShaderStage::Fragment), Some("f.hlsl"));

        let both = Shader {
            vertex: Some("v.hlsl".to_string()),
            ..fragment_only
        };
        assert_eq!(both.stage(ShaderStage::Vertex), Some("v.hlsl"));
    }

    // The per-platform `sources` table is gone: a declaration still spelling it
    // is refused rather than read as a fragment-less Shader.
    #[test]
    fn the_old_per_platform_table_is_rejected() {
        let err = serde_json::from_str::<Shader>(
            r#"{"vertex":{"sources":{"metal":"a.metal"}},"fragment":{"source":"a.metal"}}"#,
        );
        assert!(err.is_err());
    }

    #[test]
    fn stages_parse_from_their_authored_spellings() {
        let stage = |s: &str| serde_json::from_str::<ShaderStage>(s).unwrap();
        assert_eq!(stage(r#""vertex""#), ShaderStage::Vertex);
        assert_eq!(stage(r#""fragment""#), ShaderStage::Fragment);
    }

    #[test]
    fn programs_find_artifacts_by_entry_and_digest() {
        let payload = ShaderPrograms {
            name: "wall".to_string(),
            vertex: None,
            fragment: ShaderSource::default(),
            programs: vec![CompiledProgram {
                entry: "fragment_main".to_string(),
                source_digest: 3,
                artifact: vec![1, 2, 3],
            }],
        };
        assert_eq!(payload.artifact("fragment_main", 3), Some(&[1u8, 2, 3][..]));
        assert_eq!(payload.artifact("fragment_main", 4), None, "stale");
        assert_eq!(payload.artifact("vertex_main", 3), None);
    }

    #[test]
    fn decoding_garbage_is_an_error_not_a_panic() {
        assert!(ShaderPrograms::decode(&[0xff, 0xff, 0xff]).is_err());
    }

    // The generated impl of a `compiled` type stores its payload locator.
    #[test]
    fn a_shader_takes_its_payload_on_load() {
        let bytes = postcard::to_allocvec(&Shader::default()).expect("a shader encodes");
        let mut shader = <Shader as Component>::from_baked(&bytes).expect("it loads back");
        assert_eq!(Shader::NAME, "Shader");

        let locator = PayloadLocator {
            blob_index: 1,
            offset: 8,
            len: 16,
        };
        shader.inject_locator(locator.clone());
        assert_eq!(shader.locator, Some(locator));
    }
}
