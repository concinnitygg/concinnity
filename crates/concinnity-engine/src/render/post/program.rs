//! Which single-source program a fullscreen post pass runs, and how many
//! resources that program declares.
//!
//! The binding count is declared here, beside the program identity, rather than
//! read back from the shader at runtime. Reflection is the obvious alternative
//! and the wrong one: the shipped renderer compiles no shaders (the cook emits
//! every artifact ahead of time), so asking a compiler for a layout at init would
//! put a compiler back on the shipped path.
//! A declared constant costs nothing at runtime and is still checked against the
//! source: the texture count and the probe-set declaration are scanned straight
//! out of the embedded source by this module's own tests, and the constant
//! size is pinned to the block that `shader_layout`'s reflection mirrors already
//! hold against the same shader. That keeps the single source the contract on
//! every host while leaving the shipped path compiler-free.
//!
//! Every backend compiles a [`PostProgram`] from the one shared declaration
//! [`PostProgram::program`] names, and builds its layout from the counts below,
//! so a host cannot invent a binding model the others do not share.

use crate::render::shader::programs::ShaderProgram;
use crate::render::shader::programs::shared::{
    BLOOM_DOWNSAMPLE, BLOOM_PREFILTER, BLOOM_UPSAMPLE, DISOCCLUSION_MARK, MOTION_SNAPSHOT,
    REFLECTION_BLUR, REFLECTION_COMPOSITE, REFLECTION_GLASS, REFLECTION_SURFACE,
    REFLECTION_TEMPORAL, SSAO_BLUR, SSAO_DEPTH, SSAO_KERNEL, SSGI_ACCUMULATE, SSGI_AGE, SSGI_DEPTH,
    SSGI_REDUCE, SSGI_RESOLVE, SSGI_TRACE, SSR_RESOLVE, TAA_FRAG,
};

/// A fullscreen post-pass fragment program. The vertex stage is always
/// `fullscreen_vertex`, which builds its triangle from the vertex id, so a
/// program names only its fragment half; a backend pairs it with its own
/// `FULLSCREEN_VERT`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PostProgram {
    /// `taa_fragment_main` from `taa.hlsl`: the temporal resolve.
    TaaResolve,
    /// `ssr_resolve_fragment` from `ssr.hlsl`: the screen-space reflection
    /// ray-march.
    SsrResolve,
    /// `ssgi_depth_fragment` from `ssgi.hlsl`: the base level of the
    /// indirect-light trace's closest-depth pyramid.
    SsgiDepth,
    /// `ssgi_reduce_fragment` from `ssgi.hlsl`: one more level of that pyramid.
    SsgiReduce,
    /// `ssgi_age_fragment` from `ssgi.hlsl`: how many frames of reprojected
    /// history the accumulations hold.
    SsgiAge,
    /// `ssgi_trace_fragment` from `ssgi.hlsl`: the hemisphere rays traced
    /// through the pyramid and accumulated over reprojected history.
    SsgiTrace,
    /// `ssgi_accumulate_fragment` from `ssgi.hlsl`: last frame's long
    /// accumulation, bounded by the trace's short one and blended with it.
    SsgiAccumulate,
    /// `ssgi_resolve_fragment` from `ssgi.hlsl`: the accumulation reprojected
    /// and upsampled into the visibility and bounce the main pass samples.
    SsgiResolve,
    /// `bloom_prefilter_fragment` from `bloom.hlsl`: the soft-knee threshold of
    /// the scene into the top bloom octave.
    BloomPrefilter,
    /// `bloom_downsample_fragment` from `bloom.hlsl`: one octave reduced into
    /// the next.
    BloomDownsample,
    /// `bloom_upsample_fragment` from `bloom.hlsl`: one octave expanded into the
    /// octave above it.
    BloomUpsample,
    /// `reflection_surface_fragment` from `reflection.hlsl`: the surface each
    /// ray-traced reflection texel stands for, kept for the next frame.
    ReflectionSurface,
    /// `reflection_temporal_fragment` from `reflection.hlsl`: the ray-traced
    /// reflection accumulated over reprojected history.
    ReflectionTemporal,
    /// `reflection_glass_fragment` from `reflection.hlsl`: one layer of the
    /// reduced glass reflection accumulated over reprojected history.
    ReflectionGlass,
    /// `reflection_blur_fragment` from `reflection.hlsl`: the reduced-resolution
    /// roughness blur of the reflection target.
    ReflectionBlur,
    /// `reflection_composite_fragment` from `reflection.hlsl`: the reflection
    /// added to the scene by roughness.
    ReflectionComposite,
    /// `ssao_depth_fragment` from `ssao.hlsl`: the G-buffer's linear depth
    /// copied into the single channel the ambient-occlusion passes sample.
    SsaoDepth,
    /// `ssao_kernel_fragment` from `ssao.hlsl`: the ambient-occlusion horizon
    /// search.
    SsaoKernel,
    /// `ssao_blur_fragment` from `ssao.hlsl`: the depth-aware blur of that
    /// occlusion.
    SsaoBlur,
    /// `disocclusion_mark_fragment` from `disocclusion.hlsl`: the reactive
    /// mask's value where this frame uncovers a surface.
    DisocclusionMark,
    /// `motion_snapshot_fragment` from `motion_snapshot.hlsl`: the G-buffer
    /// normal and motion kept for the next frame's TAA resolve or mark.
    MotionSnapshot,
}

/// What a post program binds: the resource counts every backend derives its
/// descriptor layout from.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PostProgramBindings {
    /// Sampled textures the fragment declares, each with a sampler of its own,
    /// so this is also the sampler count. D3D and Metal take source `i` at
    /// texture and sampler slot `i`; Vulkan binds the textures at `0..textures`
    /// and their samplers after them, at `textures..2 * textures`.
    pub textures: usize,
    /// Bytes of push / root constants the fragment declares. Zero means the pass
    /// binds no constants at all.
    pub constants: usize,
    /// Whether the fragment reads the world's reflection-probe set: the probe
    /// records plus the cube array, laid out after the declared sources, and the
    /// main camera's cluster grid that bins them (its params and lists).
    pub probes: bool,
}

impl PostProgram {
    /// Every post program, in declaration order.
    pub const ALL: [Self; 21] = [
        Self::TaaResolve,
        Self::SsrResolve,
        Self::SsgiDepth,
        Self::SsgiReduce,
        Self::SsgiAge,
        Self::SsgiTrace,
        Self::SsgiAccumulate,
        Self::SsgiResolve,
        Self::BloomPrefilter,
        Self::BloomDownsample,
        Self::BloomUpsample,
        Self::ReflectionSurface,
        Self::ReflectionTemporal,
        Self::ReflectionGlass,
        Self::ReflectionBlur,
        Self::ReflectionComposite,
        Self::SsaoDepth,
        Self::SsaoKernel,
        Self::SsaoBlur,
        Self::DisocclusionMark,
        Self::MotionSnapshot,
    ];

    /// The pass name a backend reports when this program's pipeline fails to
    /// build.
    pub const fn label(self) -> &'static str {
        match self {
            Self::TaaResolve => "taa resolve",
            Self::SsrResolve => "ssr resolve",
            Self::SsgiDepth => "ssgi depth",
            Self::SsgiReduce => "ssgi reduce",
            Self::SsgiAge => "ssgi age",
            Self::SsgiTrace => "ssgi trace",
            Self::SsgiAccumulate => "ssgi accumulate",
            Self::SsgiResolve => "ssgi resolve",
            Self::BloomPrefilter => "bloom prefilter",
            Self::BloomDownsample => "bloom downsample",
            Self::BloomUpsample => "bloom upsample",
            Self::ReflectionSurface => "reflection surface",
            Self::ReflectionTemporal => "reflection temporal",
            Self::ReflectionGlass => "reflection glass",
            Self::ReflectionBlur => "reflection blur",
            Self::ReflectionComposite => "reflection composite",
            Self::SsaoDepth => "ssao depth",
            Self::SsaoKernel => "ssao kernel",
            Self::SsaoBlur => "ssao blur",
            Self::DisocclusionMark => "disocclusion mark",
            Self::MotionSnapshot => "motion snapshot",
        }
    }

    /// The shared declaration this program's fragment compiles from.
    pub const fn program(self) -> &'static ShaderProgram {
        match self {
            Self::TaaResolve => &TAA_FRAG,
            Self::SsrResolve => &SSR_RESOLVE,
            Self::SsgiDepth => &SSGI_DEPTH,
            Self::SsgiReduce => &SSGI_REDUCE,
            Self::SsgiAge => &SSGI_AGE,
            Self::SsgiTrace => &SSGI_TRACE,
            Self::SsgiAccumulate => &SSGI_ACCUMULATE,
            Self::SsgiResolve => &SSGI_RESOLVE,
            Self::BloomPrefilter => &BLOOM_PREFILTER,
            Self::BloomDownsample => &BLOOM_DOWNSAMPLE,
            Self::BloomUpsample => &BLOOM_UPSAMPLE,
            Self::ReflectionSurface => &REFLECTION_SURFACE,
            Self::ReflectionTemporal => &REFLECTION_TEMPORAL,
            Self::ReflectionGlass => &REFLECTION_GLASS,
            Self::ReflectionBlur => &REFLECTION_BLUR,
            Self::ReflectionComposite => &REFLECTION_COMPOSITE,
            Self::SsaoDepth => &SSAO_DEPTH,
            Self::SsaoKernel => &SSAO_KERNEL,
            Self::SsaoBlur => &SSAO_BLUR,
            Self::DisocclusionMark => &DISOCCLUSION_MARK,
            Self::MotionSnapshot => &MOTION_SNAPSHOT,
        }
    }

    /// The resource counts this program declares.
    pub const fn bindings(self) -> PostProgramBindings {
        match self {
            // scene, velocity, history, reactive mask, G-buffer, last frame's
            // motion snapshot; `TaaParams`.
            Self::TaaResolve => PostProgramBindings {
                textures: 6,
                constants: 20,
                probes: false,
            },
            // scene, normal+depth, roughness, prefilter cube; `SsrParams`.
            Self::SsrResolve => PostProgramBindings {
                textures: 4,
                constants: 176,
                probes: true,
            },
            // The G-buffer; `SsgiParams`.
            Self::SsgiDepth => ssgi(1),
            // The level below; no constants.
            Self::SsgiReduce => PostProgramBindings {
                textures: 1,
                constants: 0,
                probes: false,
            },
            // G-buffer, velocity, pyramid, previous pyramid, previous age;
            // `SsgiParams`.
            Self::SsgiAge => ssgi(5),
            // scene, G-buffer, velocity, pyramid, previous pyramid, history,
            // age, previous age, reflectance; `SsgiParams`.
            Self::SsgiTrace => ssgi(9),
            // fast accumulation, G-buffer, velocity, pyramid, previous
            // pyramid, history, age, previous age; `SsgiParams`.
            Self::SsgiAccumulate => ssgi(8),
            // previous accumulation, previous pyramid, previous age, G-buffer,
            // velocity, occlusion; `SsgiParams`.
            Self::SsgiResolve => ssgi(6),
            // The scene; `PostProcessParams`.
            Self::BloomPrefilter => sources(1, BLOOM_PREFILTER_CONSTANTS),
            // The octave it reduces or expands; no constants.
            Self::BloomDownsample | Self::BloomUpsample => sources(1, 0),
            // G-buffer, velocity, previous surface; or the glass layer, its hits
            // and its previous accumulation; `ReflectionDenoiseParams`.
            Self::ReflectionSurface | Self::ReflectionGlass => {
                sources(3, REFLECTION_DENOISE_CONSTANTS)
            }
            // reflection, hits, G-buffer, velocity, previous accumulation,
            // previous surface, roughness; `ReflectionDenoiseParams`.
            Self::ReflectionTemporal => sources(7, REFLECTION_DENOISE_CONSTANTS),
            // reflection, roughness; or the G-buffer and velocity the
            // motion snapshot keeps.
            Self::ReflectionBlur | Self::SsaoBlur | Self::MotionSnapshot => sources(2, 0),
            // reflection, scene, normal+depth, roughness, blur, prefilter
            // cube; `ReflectionEnvParams`, and the probes behind them.
            Self::ReflectionComposite => PostProgramBindings {
                textures: 6,
                constants: size_of::<crate::gfx::render_types::ReflectionEnvParams>(),
                probes: true,
            },
            // The G-buffer; `SsaoParams`.
            Self::SsaoDepth => sources(1, size_of::<crate::gfx::render_types::SsaoParams>()),
            // G-buffer, depth copy; `SsaoParams`.
            Self::SsaoKernel => sources(2, size_of::<crate::gfx::render_types::SsaoParams>()),
            // G-buffer, velocity, last frame's snapshot; no constants.
            Self::DisocclusionMark => sources(3, 0),
        }
    }
}

/// Bytes of `ReflectionDenoiseParams` the denoiser's draws declare: all of it.
pub const REFLECTION_DENOISE_CONSTANTS: usize =
    size_of::<crate::gfx::render_types::ReflectionDenoiseParams>();

/// Bytes of `PostProcessParams` the bloom prefilter declares: all of it.
pub const BLOOM_PREFILTER_CONSTANTS: usize =
    size_of::<crate::gfx::render_types::PostProcessParams>();

// A program reading `textures` sources and `constants` bytes, without the
// probe set.
const fn sources(textures: usize, constants: usize) -> PostProgramBindings {
    PostProgramBindings {
        textures,
        constants,
        probes: false,
    }
}

// An SSGI program's bindings: `textures` sources and the `SsgiParams` block.
const fn ssgi(textures: usize) -> PostProgramBindings {
    sources(textures, size_of::<crate::gfx::render_types::SsgiParams>())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::render_types::{
        PostProcessParams, ReflectionDenoiseParams, SsaoParams, SsgiParams, SsrParams,
    };
    use crate::render::shader::embedded;
    use crate::render::uniforms::TaaParams;
    use alloc::vec::Vec;
    use concinnity_core::math::SaturatingFrom;

    // Every program, the source it compiles from, and the defines that select
    // its variant.
    fn programs() -> [(PostProgram, &'static str, &'static [&'static str]); PostProgram::ALL.len()]
    {
        PostProgram::ALL.map(|p| (p, p.program().file, p.program().gates))
    }

    // The source lines a compile with `defines` keeps, evaluating the
    // preprocessor guards. A shader's own macros count as undefined.
    fn active_lines<'s>(src: &'s str, defines: &[&str]) -> Vec<&'s str> {
        // Per open conditional: whether its enclosing region is live, whether a
        // branch has been taken, and whether the current branch is live.
        let mut stack: Vec<(bool, bool, bool)> = Vec::new();
        let defined = |cond: &str| {
            cond.split("||").any(|term| {
                let name = term
                    .trim()
                    .trim_start_matches("defined")
                    .trim_matches(|c| c == '(' || c == ')' || c == ' ');
                defines.contains(&name)
            })
        };
        let live = |stack: &[(bool, bool, bool)]| stack.last().is_none_or(|s| s.2);
        let mut out = Vec::new();
        for line in src.lines().map(str::trim) {
            if let Some(cond) = line.strip_prefix("#if ") {
                let parent = live(&stack);
                let taken = parent && defined(cond);
                stack.push((parent, taken, taken));
            } else if let Some(name) = line.strip_prefix("#ifdef ") {
                let parent = live(&stack);
                let taken = parent && defined(name);
                stack.push((parent, taken, taken));
            } else if let Some(name) = line.strip_prefix("#ifndef ") {
                let parent = live(&stack);
                let taken = parent && !defined(name);
                stack.push((parent, taken, taken));
            } else if let Some(cond) = line.strip_prefix("#elif ") {
                if let Some(top) = stack.last_mut() {
                    let now = top.0 && !top.1 && defined(cond);
                    top.1 |= now;
                    top.2 = now;
                }
            } else if line.starts_with("#else") {
                if let Some(top) = stack.last_mut() {
                    top.2 = top.0 && !top.1;
                    top.1 = true;
                }
            } else if line.starts_with("#endif") {
                stack.pop();
            } else if live(&stack) {
                out.push(line);
            }
        }
        out
    }

    // A declaration's text with every leading `[[...]]` attribute removed.
    fn without_attributes(line: &str) -> &str {
        let mut rest = line.trim();
        while let Some((_, tail)) = rest.strip_prefix("[[").and_then(|l| l.split_once("]]")) {
            rest = tail.trim();
        }
        rest
    }

    // Top-level single sampled-source declarations, counting textures only.
    // Parameters, arrays and the probe cube array are not sources.
    fn declared_sources(lines: &[&str]) -> usize {
        const HEADS: [&str; 2] = ["Texture2D<", "TextureCube<"];
        lines
            .iter()
            .filter(|line| {
                let decl = without_attributes(line);
                HEADS.iter().any(|head| decl.starts_with(head))
                    && decl.ends_with(';')
                    && !decl.contains('[')
            })
            .count()
    }

    // Whether the kept lines declare the reflection-probe records.
    fn declares_probes(lines: &[&str]) -> bool {
        lines
            .iter()
            .any(|line| line.contains("ConstantBuffer<ProbeSet>"))
    }

    // Whether the kept lines declare the cluster grid's params.
    fn declares_cluster_grid(lines: &[&str]) -> bool {
        lines
            .iter()
            .any(|line| line.contains("ConstantBuffer<ClusterParams>"))
    }

    #[test]
    fn an_array_is_not_a_source() {
        assert_eq!(
            declared_sources(&["TextureCube<float4> c : register(t0);"]),
            1
        );
        assert_eq!(
            declared_sources(&[
                "[[vk::binding(8, 1)]] TextureCubeArray<float4> cubes : register(t4);"
            ]),
            0
        );
        assert_eq!(
            declared_sources(&["Texture2D<float4> pool[] : register(t0, space1);"]),
            0
        );
    }

    #[test]
    fn a_texture_sampler_pair_counts_once() {
        // A source declares a texture and a sampler; counting the sampler too
        // would double every program's texture count. A helper taking a texture
        // by parameter is not a declaration.
        let pair = [
            "[[vk::binding(0, 0)]] Texture2D<float4> scene : register(t0);",
            "[[vk::binding(1, 0)]] SamplerState scene_samp : register(s0);",
        ];
        assert_eq!(declared_sources(&pair), 1);
        assert_eq!(
            declared_sources(&["float2 size(Texture2D<float4> t) { return 0.0; }"]),
            0
        );
    }

    // The set-0 `vk::binding` numbers of the kept declarations that start with
    // one of `heads`, in declaration order.
    fn set0_bindings(lines: &[&str], heads: &[&str]) -> Vec<u32> {
        lines
            .iter()
            .filter(|line| {
                heads
                    .iter()
                    .any(|h| without_attributes(line).starts_with(h))
            })
            .filter_map(|line| {
                let args = line.split_once("vk::binding(")?.1.split_once(')')?.0;
                let (binding, set) = args.split_once(',')?;
                (set.trim() == "0").then(|| binding.trim().parse().ok())?
            })
            .collect()
    }

    #[test]
    fn every_program_binds_its_textures_then_their_samplers() {
        // Vulkan builds each program's set 0 from the texture count alone: the
        // images at 0..n, then their samplers in the same order at n..2n.
        for (program, file, defines) in programs() {
            let src = embedded::embedded(file).expect("the program's source is embedded");
            let lines = active_lines(src, defines);
            let n = u32::saturating_from(program.bindings().textures);
            assert_eq!(
                set0_bindings(&lines, &["Texture2D<", "TextureCube<"]),
                (0..n).collect::<Vec<_>>(),
                "{file} {defines:?}"
            );
            assert_eq!(
                set0_bindings(&lines, &["SamplerState "]),
                (n..2 * n).collect::<Vec<_>>(),
                "{file} {defines:?}"
            );
        }
    }

    #[test]
    fn only_the_selected_variant_is_kept() {
        let src = "#if defined(A)\na;\n#elif defined(B)\nb;\n#else\nc;\n#endif\nd;";
        assert_eq!(active_lines(src, &["A"]), ["a;", "d;"]);
        assert_eq!(active_lines(src, &["B"]), ["b;", "d;"]);
        let either = "#if defined(A) || defined(B)\nab;\n#endif";
        assert_eq!(active_lines(either, &["B"]), ["ab;"]);
        assert!(active_lines(either, &["C"]).is_empty());
        assert_eq!(active_lines(src, &[]), ["c;", "d;"]);
        let nested = "#ifndef X\n#if defined(A)\na;\n#endif\nn;\n#endif";
        assert_eq!(active_lines(nested, &["X", "A"]), Vec::<&str>::new());
        assert_eq!(active_lines(nested, &["A"]), ["a;", "n;"]);
    }

    #[test]
    fn the_declared_texture_count_matches_the_shader_source() {
        // The declaration this table carries is what all three backends build
        // their descriptor layouts from, so it has to be the source's count and
        // not a number somebody typed.
        for (program, file, defines) in programs() {
            let src = embedded::embedded(file).expect("the program's source is embedded");
            let lines = active_lines(src, defines);
            assert_eq!(
                declared_sources(&lines),
                program.bindings().textures,
                "{file} {defines:?} declares a different number of sources than {program:?} does"
            );
        }
    }

    #[test]
    fn the_declared_probe_set_matches_the_shader_source() {
        for (program, file, defines) in programs() {
            let src = embedded::embedded(file).expect("the program's source is embedded");
            assert_eq!(
                declares_probes(&active_lines(src, defines)),
                program.bindings().probes,
                "{file} {defines:?} disagrees with {program:?} about the probe set"
            );
        }
    }

    #[test]
    fn a_probe_reading_program_declares_the_cluster_grid() {
        // Every backend binds the cluster grid beside the probe set, so the two
        // declarations travel together.
        for (program, file, defines) in programs() {
            let src = embedded::embedded(file).expect("the program's source is embedded");
            assert_eq!(
                declares_cluster_grid(&active_lines(src, defines)),
                program.bindings().probes,
                "{file} {defines:?} disagrees with {program:?} about the cluster grid"
            );
        }
    }

    #[test]
    fn the_declared_constant_size_matches_the_uploaded_block() {
        // The other half of the contract. The blocks themselves are pinned to
        // the shaders by `shader_layout`'s reflection mirrors, so pinning the
        // declaration to the block reaches the source through them.
        use core::mem::size_of;
        let blocks = [
            (PostProgram::TaaResolve, size_of::<TaaParams>()),
            (PostProgram::SsrResolve, size_of::<SsrParams>()),
            (PostProgram::SsgiDepth, size_of::<SsgiParams>()),
            (PostProgram::SsgiReduce, 0),
            (PostProgram::SsgiAge, size_of::<SsgiParams>()),
            (PostProgram::SsgiTrace, size_of::<SsgiParams>()),
            (PostProgram::SsgiAccumulate, size_of::<SsgiParams>()),
            (PostProgram::SsgiResolve, size_of::<SsgiParams>()),
            // The shader declares all of `PostProcessParams`, which
            // `shader_layout`'s bloom mirror holds field by field.
            (PostProgram::BloomPrefilter, size_of::<PostProcessParams>()),
            (PostProgram::BloomDownsample, 0),
            (PostProgram::BloomUpsample, 0),
            (
                PostProgram::ReflectionSurface,
                size_of::<ReflectionDenoiseParams>(),
            ),
            (
                PostProgram::ReflectionTemporal,
                size_of::<ReflectionDenoiseParams>(),
            ),
            (
                PostProgram::ReflectionGlass,
                size_of::<ReflectionDenoiseParams>(),
            ),
            (PostProgram::ReflectionBlur, 0),
            (
                PostProgram::ReflectionComposite,
                size_of::<crate::gfx::render_types::ReflectionEnvParams>(),
            ),
            (PostProgram::SsaoDepth, size_of::<SsaoParams>()),
            (PostProgram::SsaoKernel, size_of::<SsaoParams>()),
            (PostProgram::SsaoBlur, 0),
            (PostProgram::DisocclusionMark, 0),
            (PostProgram::MotionSnapshot, 0),
        ];
        for (program, size) in blocks {
            assert_eq!(program.bindings().constants, size, "{program:?}");
        }
    }

    #[test]
    fn every_program_has_a_distinct_label() {
        let programs = programs();
        for (i, (a, ..)) in programs.iter().enumerate() {
            for (b, ..) in &programs[i + 1..] {
                assert_ne!(a.label(), b.label());
            }
        }
    }
}
