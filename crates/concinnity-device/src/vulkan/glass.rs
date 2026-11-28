//! `GlassPanel`: one producer of the engine's transparent pass on the Vulkan
//! backend (`transparent.rs` owns the pass itself, the scene snapshot, the
//! shared descriptor / pipeline layouts and the combined back-to-front draw
//! order; `water.rs` is the other producer). Each panel is a flat world-space
//! quad, built once at init; the fragment shader refracts the pass's scene
//! snapshot, tints it, and mixes a reflection over it by a Schlick Fresnel term
//! (see shaders/glass.hlsl, the single source all three backends compile).
//!
//! Same uniform layouts, back-to-front ordering and manual depth-occlusion test
//! as the DirectX and Metal hosts.

use ash::vk;
use concinnity_engine::components::GlassPanel;
use concinnity_engine::geometry::glass_quad::build_glass_quad;
use concinnity_engine::gfx::mesh_payload::Vertex;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::transparent::producer::TraceBuild;
use concinnity_engine::render::uniforms::GlassParams;

use crate::vulkan::builtin_shaders::CompileProgram;
use crate::vulkan::pipeline_env::VkPipelineEnv;
use crate::vulkan::transparent::{
    GlassMeshProducer, ProducerCtx, ProducerPipelines, RecordUpload, ShapePipelines,
    TracedGlassPipelines, TransparentLayouts, TransparentProducer, TransparentRecord,
    TransparentVertexInput, create_glass_reflection_pipeline, create_transparent_pipeline,
    upload_record,
};

// Compile the glass vertex + fragment shaders, the fragment at the main
// depth's sample count so its depth read matches the resource.
fn compile_glass_shaders(hot_reload: bool, msaa: bool) -> RenderResult<(Vec<u8>, Vec<u8>)> {
    let vert = super::builtin_shaders::GLASS_VERT.compile(hot_reload)?;
    let frag = super::builtin_shaders::GLASS_FRAG
        .at(msaa)
        .compile(hot_reload)?;
    Ok((vert, frag))
}

// SPIR-V blobs for the ray-traced glass pipelines: the shared vertex stage (the
// same one the base pass uses -- the trace is entirely in the fragment), the
// flat fragment, and the textured fragment (`None` when the bindless pool is
// absent). Mirrors `post::rt_reflections::RtShaders`.
struct GlassRtShaders {
    vs: Vec<u8>,
    flat_fs: Vec<u8>,
    textured_fs: Option<Vec<u8>>,
    // The reflection pre-pass fragments, paired the same way.
    reflection_flat_fs: Vec<u8>,
    reflection_textured_fs: Option<Vec<u8>>,
}

// Compile the glass vertex shader + the ray-traced glass fragment (flat, plus
// the textured variant when `textured`). dxc emits `SPV_KHR_ray_query` for the
// traversal, which the device already advertises wherever these pipelines are
// built.
fn compile_glass_rt_shaders(
    hot_reload: bool,
    msaa: bool,
    textured: bool,
) -> RenderResult<GlassRtShaders> {
    let vs = super::builtin_shaders::GLASS_VERT.compile(hot_reload)?;
    let flat_fs = super::builtin_shaders::GLASS_FRAG_RT
        .at(msaa)
        .compile(hot_reload)?;
    let reflection_flat_fs = super::builtin_shaders::GLASS_REFLECTION_FRAG
        .at(msaa)
        .compile(hot_reload)?;
    let (textured_fs, reflection_textured_fs) = if textured {
        (
            Some(
                super::builtin_shaders::GLASS_FRAG_RT_TEXTURED
                    .at(msaa)
                    .compile(hot_reload)?,
            ),
            Some(
                super::builtin_shaders::GLASS_REFLECTION_FRAG_TEXTURED
                    .at(msaa)
                    .compile(hot_reload)?,
            ),
        )
    } else {
        (None, None)
    };
    Ok(GlassRtShaders {
        vs,
        flat_fs,
        textured_fs,
        reflection_flat_fs,
        reflection_textured_fs,
    })
}

// Upload one panel's static quad VB + IB and its per-panel `GlassParams` UBO,
// then allocate + write the panel's descriptor set.
fn build_panel_record(
    ctx: &ProducerCtx<'_>,
    panel: &GlassPanel,
    planar_slot: Option<usize>,
) -> RenderResult<TransparentRecord> {
    let (verts, idxs) = build_glass_quad(panel.center, panel.normal, panel.half_size);

    // Flatten into the standard engine `Vertex` layout. Tangent is a placeholder
    // (the glass shader rebuilds its frame from the panel normal) and per-vertex
    // color is unused.
    let packed: Vec<Vertex> = verts
        .into_iter()
        .map(|(pos, normal, color, uv)| Vertex {
            pos,
            normal,
            tangent: [1.0, 0.0, 0.0],
            color,
            uv,
        })
        .collect();

    let params = GlassParams::from_panel(panel, planar_slot.is_some());
    upload_record(
        &ctx.gpu(),
        ctx.record_descriptors(planar_slot),
        RecordUpload {
            vertices: &packed,
            indices: &idxs,
            params: bytemuck::bytes_of(&params),
            visible: panel.visible,
            center: panel.center,
            planar_slot,
        },
    )
}

// Build the glass pipelines and one record per panel. The RT pair is built
// whenever RT layouts exist, so a live toggle needs no rebuild.
pub(in crate::vulkan) fn build_glass_producer(
    ctx: ProducerCtx<'_>,
    panels: &[GlassPanel],
    // Per-pane planar resolve slot (aligned with `panels`); `None` panes keep the
    // probe/sky reflection. From `assign_planar_slots`.
    planar_slots: &[Option<usize>],
) -> RenderResult<TransparentProducer> {
    let trace = if ctx.layouts.rt_flat.is_some() {
        TraceBuild::Try
    } else {
        TraceBuild::Skip
    };
    let pipelines = build_glass_pipelines(ctx.env, ctx.layouts, trace, ctx.hot_reload)?;
    let mut records = Vec::with_capacity(panels.len());
    for (i, panel) in panels.iter().enumerate() {
        let planar_slot = planar_slots.get(i).copied().flatten();
        records.push(build_panel_record(&ctx, panel, planar_slot)?);
    }
    Ok(TransparentProducer {
        pipelines,
        records,
        water: Vec::new(),
    })
}

// The glass pipelines over the pass's layouts, the traced pair as `trace`
// asks, from the sources `hot_reload` selects. Init and a shader reload both
// build through it.
pub(in crate::vulkan) fn build_glass_pipelines(
    env: &VkPipelineEnv,
    layouts: TransparentLayouts,
    trace: TraceBuild,
    hot_reload: bool,
) -> RenderResult<ProducerPipelines> {
    let (vert_spv, frag_spv) = compile_glass_shaders(hot_reload, env.msaa())?;
    let base = create_transparent_pipeline(
        &env.device,
        layouts.layout,
        &vert_spv,
        &frag_spv,
        TransparentVertexInput::Position,
    )?;
    let traced = match layouts.rt_flat {
        Some(flat) => trace.run("glass RT pipelines", || {
            let shaders =
                compile_glass_rt_shaders(hot_reload, env.msaa(), layouts.rt_textured.is_some())?;
            build_traced_pipelines(
                env,
                flat,
                layouts.rt_textured,
                &shaders,
                TransparentVertexInput::Position,
            )
        })?,
        None => None,
    };
    let (flat_rt, textured_rt, reflection_flat, reflection_textured) = match traced {
        Some(p) => (
            Some(p.shade_flat),
            p.shade_textured,
            Some(p.reflection_flat),
            p.reflection_textured,
        ),
        None => (None, None, None, None),
    };
    Ok(ProducerPipelines {
        shape: ShapePipelines {
            base,
            flat_rt,
            textured_rt,
        },
        reflection_flat,
        reflection_textured,
        sea: None,
    })
}

// Both traced pairs over one vertex stage: the shading pipelines target the
// transparent pass, the reflection ones the glass reflection pre-pass. The
// textured pair is built only with the textured layout, which exists only when
// the bindless pool is live and the device could spare a fifth descriptor set.
fn build_traced_pipelines(
    env: &VkPipelineEnv,
    flat_layout: vk::PipelineLayout,
    textured_layout: Option<vk::PipelineLayout>,
    shaders: &GlassRtShaders,
    vertex_input: TransparentVertexInput,
) -> RenderResult<TracedGlassPipelines> {
    let device = &env.device;
    let shade = |layout, fs: &[u8]| {
        create_transparent_pipeline(device, layout, &shaders.vs, fs, vertex_input)
    };
    let reflection = |layout, fs: &[u8]| {
        create_glass_reflection_pipeline(device, layout, &shaders.vs, fs, vertex_input)
    };
    let (shade_textured, reflection_textured) = match (
        textured_layout,
        &shaders.textured_fs,
        &shaders.reflection_textured_fs,
    ) {
        (Some(layout), Some(fs), Some(rfs)) => {
            (Some(shade(layout, fs)?), Some(reflection(layout, rfs)?))
        }
        _ => (None, None),
    };
    Ok(TracedGlassPipelines {
        shade_flat: shade(flat_layout, &shaders.flat_fs)?,
        shade_textured,
        reflection_flat: reflection(flat_layout, &shaders.reflection_flat_fs)?,
        reflection_textured,
    })
}

// Compile the see-through mesh vertex stage + its ray-traced fragments (flat,
// plus the textured variant when `textured`). No non-RT pair: the trace is what
// makes the mesh see-through.
fn compile_glass_mesh_shaders(
    hot_reload: bool,
    msaa: bool,
    textured: bool,
) -> RenderResult<GlassRtShaders> {
    let vs = super::builtin_shaders::GLASS_MESH_VERT.compile(hot_reload)?;
    let flat_fs = super::builtin_shaders::GLASS_MESH_FRAG_RT
        .at(msaa)
        .compile(hot_reload)?;
    let reflection_flat_fs = super::builtin_shaders::GLASS_MESH_REFLECTION_FRAG
        .at(msaa)
        .compile(hot_reload)?;
    let (textured_fs, reflection_textured_fs) = if textured {
        (
            Some(
                super::builtin_shaders::GLASS_MESH_FRAG_RT_TEXTURED
                    .at(msaa)
                    .compile(hot_reload)?,
            ),
            Some(
                super::builtin_shaders::GLASS_MESH_REFLECTION_FRAG_TEXTURED
                    .at(msaa)
                    .compile(hot_reload)?,
            ),
        )
    } else {
        (None, None)
    };
    Ok(GlassRtShaders {
        vs,
        flat_fs,
        textured_fs,
        reflection_flat_fs,
        reflection_textured_fs,
    })
}

// Build the see-through mesh pipelines and the params ring; the encoder
// rebuilds the draw list each frame.
pub(in crate::vulkan) fn build_glass_mesh_producer(
    ctx: ProducerCtx<'_>,
    flat_layout: vk::PipelineLayout,
    object_indices: &[usize],
) -> RenderResult<GlassMeshProducer> {
    let pipelines = build_glass_mesh_pipelines(
        ctx.env,
        flat_layout,
        ctx.layouts.rt_textured,
        ctx.hot_reload,
    )?;
    GlassMeshProducer::new(&ctx, pipelines, object_indices.to_vec())
}

// The see-through mesh pipelines over the trace layouts, from the sources
// `hot_reload` selects. Init and a shader reload both build through it.
pub(in crate::vulkan) fn build_glass_mesh_pipelines(
    env: &VkPipelineEnv,
    flat_layout: vk::PipelineLayout,
    textured_layout: Option<vk::PipelineLayout>,
    hot_reload: bool,
) -> RenderResult<TracedGlassPipelines> {
    let shaders = compile_glass_mesh_shaders(hot_reload, env.msaa(), textured_layout.is_some())?;
    build_traced_pipelines(
        env,
        flat_layout,
        textured_layout,
        &shaders,
        TransparentVertexInput::PositionAndNormal,
    )
}

#[cfg(test)]
mod tests {
    // The `TransparentView` / `GlassParams` layout tests live with the structs
    // in `concinnity_engine::render::uniforms`, and are checked against the compiled
    // shader by `shader_layout`.

    // The see-through mesh family compiles from the shared single source at
    // runtime, so a syntax or binding error would otherwise surface only as an
    // init failure on a GPU host.
    #[test]
    fn glass_mesh_shaders_compile() {
        concinnity_shader::require_dxc!();
        for msaa in [false, true] {
            super::compile_glass_mesh_shaders(false, msaa, true)
                .unwrap_or_else(|e| panic!("glass_mesh shaders (msaa={msaa}) must compile: {e}"));
        }
    }

    // Compile the glass vertex + fragment shaders (both MSAA variants) so a
    // regression fails the suite without a GPU. Mirrors the decal / fog compile
    // guards.
    #[test]
    fn glass_shaders_compile() {
        concinnity_shader::require_dxc!();
        super::compile_glass_shaders(false, true).expect("glass compiles (msaa)");
        super::compile_glass_shaders(false, false).expect("glass compiles (no msaa)");
    }

    // Compile the ray-traced glass shaders, every variant, without a GPU.
    #[test]
    fn glass_rt_shaders_compile() {
        concinnity_shader::require_dxc!();
        for &msaa in &[true, false] {
            let shaders = super::compile_glass_rt_shaders(false, msaa, true)
                .expect("glass rt shaders compile");
            assert!(crate::vulkan::pipeline::is_spirv(&shaders.vs));
            assert!(crate::vulkan::pipeline::is_spirv(&shaders.flat_fs));
            assert!(
                shaders.textured_fs.is_some(),
                "a textured layout builds the textured variant"
            );
        }
        // Without one, only the flat variant builds.
        let flat_only =
            super::compile_glass_rt_shaders(false, false, false).expect("glass rt flat compiles");
        assert!(flat_only.textured_fs.is_none());
    }
}
