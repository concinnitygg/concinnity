//! The glass producers of the engine's transparent pass on the D3D12 backend
//! (`transparent.rs` owns the pass itself, the scene snapshot, the shared root
//! signatures and the combined back-to-front draw order; `water.rs` is the third
//! producer). Two live here because they are the same material family:
//!
//!   * `GlassPanel` -- a flat world-space quad built once at init. The fragment
//!     refracts the pass's scene snapshot, tints it, and mixes a reflection over
//!     it by a Schlick Fresnel term.
//!   * A see-through glass MESH -- an imported `Material` flagged `see_through`,
//!     drawn from the shared scene buffers with a per-pixel reflection ray. It is
//!     ray-traced only, so it builds nothing without DXR and its meshes then
//!     rasterize opaque in the main pass instead.
//!
//! The shaders are the shared `shaders/glass.hlsl` and `shaders/glass_mesh.hlsl`,
//! compiled through `builtin_shaders`; the ray-traced fragments need shader model
//! 6.5 for their inline ray query, the base pair 6.0.

use concinnity_engine::components::GlassPanel;
use concinnity_engine::geometry::glass_quad::build_glass_quad;
use concinnity_engine::gfx::mesh_payload::Vertex;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::transparent::producer::TraceBuild;
use concinnity_engine::render::uniforms::GlassParams;
use windows::Win32::Graphics::Direct3D12::*;

use super::allocator::DeviceAllocator;
use crate::directx::builtin_shaders;
use crate::directx::builtin_shaders::CompileProgram;
use crate::directx::pipeline_env::DxPipelineEnv;
use crate::directx::transparent::{
    GlassMeshProducer, ProducerPipelines, RecordUpload, ShapePsos, TracedGlassPsos,
    TransparentProducer, create_glass_reflection_pso, create_transparent_pso, upload_record,
};

// Compile the glass vertex + fragment shaders. The fragment comes in an MSAA
// pair, which keeps its depth SRV declaration in sync with the resource's
// sample count; the vertex reads no depth and serves both pipelines. Used at
// init and by shader hot-reload.
pub(in crate::directx) fn compile_glass_shaders(
    msaa_samples: u32,
    hot_reload: bool,
) -> RenderResult<(Vec<u8>, Vec<u8>)> {
    let vs = builtin_shaders::GLASS_VERT.compile(hot_reload)?;
    let ps = builtin_shaders::GLASS_FRAG
        .at(msaa_samples > 1)
        .compile(hot_reload)?;
    Ok((vs, ps))
}

// DXIL for the two RT glass fragments, plus the vertex stage they share with the
// base pass (both root signatures put the transparent view CBV at b0).
struct GlassRtShaders {
    vs: Vec<u8>,
    flat_ps: Vec<u8>,
    textured_ps: Vec<u8>,
    // The reflection pre-pass fragments, paired the same way.
    reflection_flat_ps: Vec<u8>,
    reflection_textured_ps: Vec<u8>,
}

// Compile the flat + textured ray-traced fragments (SM 6.5, for the inline ray
// query). Returns an `Err` (which the caller turns into a None RT pipeline +
// the base path) when dxc is unavailable or the shader fails to compile.
fn compile_glass_rt_shaders(msaa_samples: u32, hot_reload: bool) -> RenderResult<GlassRtShaders> {
    use builtin_shaders as sb;
    let msaa = msaa_samples > 1;
    Ok(GlassRtShaders {
        vs: sb::GLASS_VERT.compile(hot_reload)?,
        flat_ps: sb::GLASS_FRAG_RT.at(msaa).compile(hot_reload)?,
        textured_ps: sb::GLASS_FRAG_RT_TEXTURED.at(msaa).compile(hot_reload)?,
        reflection_flat_ps: sb::GLASS_REFLECTION_FRAG.at(msaa).compile(hot_reload)?,
        reflection_textured_ps: sb::GLASS_REFLECTION_FRAG_TEXTURED
            .at(msaa)
            .compile(hot_reload)?,
    })
}

// What building the glass producer needs from the pass that owns it: the
// allocator, the pipeline environment, the two shared root signatures (the RT
// one is `None` on a non-DXR GPU), and the hot-reload toggle.
#[derive(Clone, Copy)]
pub(in crate::directx) struct GlassBuild<'a> {
    pub alloc: &'a DeviceAllocator,
    pub env: &'a DxPipelineEnv,
    pub root_sig: &'a ID3D12RootSignature,
    pub rt_root_sig: Option<&'a ID3D12RootSignature>,
    pub hot_reload: bool,
}

// Build the glass pipelines and one record per panel. The RT pair builds
// whenever the RT root signature exists, so a live toggle needs no rebuild.
pub(in crate::directx) fn build_glass_producer(
    build: GlassBuild<'_>,
    panels: &[GlassPanel],
    // Per-pane planar resolve slot (aligned with `panels`); `None` panes keep the
    // probe/sky reflection. From `assign_planar_slots`.
    planar_slots: &[Option<usize>],
) -> RenderResult<TransparentProducer> {
    let GlassBuild {
        alloc,
        env,
        root_sig,
        rt_root_sig,
        hot_reload,
    } = build;
    let trace = if rt_root_sig.is_some() {
        TraceBuild::Try
    } else {
        TraceBuild::Skip
    };
    let pipelines = build_glass_pipelines(env, root_sig, rt_root_sig, trace, hot_reload)?;

    let mut records = Vec::with_capacity(panels.len());
    for (i, panel) in panels.iter().enumerate() {
        let planar_slot = planar_slots.get(i).copied().flatten();
        let (verts, idxs) = build_glass_quad(panel.center, panel.normal, panel.half_size);

        // Flatten into the standard Vertex layout. Tangent is a placeholder (the
        // glass shader rebuilds its frame from the panel normal) and per-vertex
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

        // Bake the planar flag: the pane samples the sharp mirror render only
        // when it was assigned a planar slot.
        let params = GlassParams::from_panel(panel, planar_slot.is_some());
        records.push(upload_record(
            alloc,
            RecordUpload {
                vertices: &packed,
                indices: &idxs,
                params: bytemuck::bytes_of(&params),
                visible: panel.visible,
                center: panel.center,
                planar_slot,
            },
        )?);
    }

    Ok(TransparentProducer {
        pipelines,
        records,
        water: Vec::new(),
    })
}

// The pane PSOs over the pass's root signatures, the traced pairs as `trace`
// asks when the RT signature exists, from the sources `hot_reload` selects.
// Init and a shader reload both build through it.
pub(in crate::directx) fn build_glass_pipelines(
    env: &DxPipelineEnv,
    root_sig: &ID3D12RootSignature,
    rt_root_sig: Option<&ID3D12RootSignature>,
    trace: TraceBuild,
    hot_reload: bool,
) -> RenderResult<ProducerPipelines> {
    let (vs, ps) = compile_glass_shaders(env.msaa_samples, hot_reload)?;
    let base = env.checked(create_transparent_pso(&env.device, root_sig, &vs, &ps))?;
    let traced = match rt_root_sig {
        Some(sig) => trace.run("glass RT pipelines", || {
            let shaders = compile_glass_rt_shaders(env.msaa_samples, hot_reload)?;
            build_traced_psos(env, sig, &shaders)
        })?,
        None => None,
    };
    let (flat_rt, textured_rt, reflection_flat, reflection_textured) = match traced {
        Some(p) => (
            Some(p.shade_flat),
            Some(p.shade_textured),
            Some(p.reflection_flat),
            Some(p.reflection_textured),
        ),
        None => (None, None, None, None),
    };
    Ok(ProducerPipelines {
        shape: ShapePsos {
            base,
            flat_rt,
            textured_rt,
        },
        reflection_flat,
        reflection_textured,
        sea: None,
    })
}

// Both traced pairs over one vertex stage: the shading pair with the base
// PSO's render state, and the reflection pre-pass pair.
fn build_traced_psos(
    env: &DxPipelineEnv,
    rt_root_sig: &ID3D12RootSignature,
    shaders: &GlassRtShaders,
) -> RenderResult<TracedGlassPsos> {
    let shade = |ps: &[u8]| {
        env.checked(create_transparent_pso(
            &env.device,
            rt_root_sig,
            &shaders.vs,
            ps,
        ))
    };
    let reflection = |ps: &[u8]| {
        env.checked(create_glass_reflection_pso(
            &env.device,
            rt_root_sig,
            &shaders.vs,
            ps,
        ))
    };
    Ok(TracedGlassPsos {
        shade_flat: shade(&shaders.flat_ps)?,
        shade_textured: shade(&shaders.textured_ps)?,
        reflection_flat: reflection(&shaders.reflection_flat_ps)?,
        reflection_textured: reflection(&shaders.reflection_textured_ps)?,
    })
}

// What building the see-through mesh producer needs. There is no base root
// signature here: the producer is ray-traced only, so it is built solely against
// the pass's RT signature.
#[derive(Clone, Copy)]
pub(in crate::directx) struct GlassMeshBuild<'a> {
    pub alloc: &'a DeviceAllocator,
    pub env: &'a DxPipelineEnv,
    pub rt_root_sig: &'a ID3D12RootSignature,
    pub hot_reload: bool,
}

// Compile the flat + textured see-through mesh fragments (SM 6.5, for the inline
// ray query) and the vertex stage they share. Unlike the pane family there is no
// non-RT pair: the trace is what makes the mesh see-through.
fn compile_glass_mesh_shaders(msaa_samples: u32, hot_reload: bool) -> RenderResult<GlassRtShaders> {
    use builtin_shaders as sb;
    let msaa = msaa_samples > 1;
    Ok(GlassRtShaders {
        vs: sb::GLASS_MESH_VERT.compile(hot_reload)?,
        flat_ps: sb::GLASS_MESH_FRAG_RT.at(msaa).compile(hot_reload)?,
        textured_ps: sb::GLASS_MESH_FRAG_RT_TEXTURED
            .at(msaa)
            .compile(hot_reload)?,
        reflection_flat_ps: sb::GLASS_MESH_REFLECTION_FRAG
            .at(msaa)
            .compile(hot_reload)?,
        reflection_textured_ps: sb::GLASS_MESH_REFLECTION_FRAG_TEXTURED
            .at(msaa)
            .compile(hot_reload)?,
    })
}

// Build the see-through mesh pipelines and the per-frame params ring one block
// per mesh deep. The producer holds no records: a mesh's geometry lives in the
// shared scene buffers and its params change per frame, so the encoder rebuilds
// its draw list each frame (see `collect_mesh_draws`).
pub(in crate::directx) fn build_glass_mesh_producer(
    build: GlassMeshBuild<'_>,
    object_indices: &[usize],
) -> RenderResult<GlassMeshProducer> {
    let GlassMeshBuild {
        alloc,
        env,
        rt_root_sig,
        hot_reload,
    } = build;
    let psos = build_glass_mesh_pipelines(env, rt_root_sig, hot_reload)?;
    GlassMeshProducer::new(alloc, psos, object_indices.to_vec())
}

// The see-through mesh's traced pairs over the RT root signature, from the
// sources `hot_reload` selects. Init and a shader reload both build through it.
pub(in crate::directx) fn build_glass_mesh_pipelines(
    env: &DxPipelineEnv,
    rt_root_sig: &ID3D12RootSignature,
    hot_reload: bool,
) -> RenderResult<TracedGlassPsos> {
    let shaders = compile_glass_mesh_shaders(env.msaa_samples, hot_reload)?;
    build_traced_psos(env, rt_root_sig, &shaders)
}

#[cfg(test)]
mod tests {
    // The `TransparentView` / `GlassParams` layout tests live with the structs
    // in `concinnity_engine::render::uniforms`, and are checked against the compiled
    // shader by `shader_layout`.

    // Compiles both MSAA variants; skips when dxc is absent.
    #[test]
    fn glass_shaders_compile() {
        concinnity_shader::require_dxc!();
        for msaa in [1u32, 4] {
            super::compile_glass_shaders(msaa, false)
                .unwrap_or_else(|e| panic!("glass shaders (msaa={msaa}) must compile: {e}"));
        }
    }

    // The same for the ray-traced pair, which additionally exercises the shared
    // traversal fragment and the shader model 6.5 the ray query needs. Both MSAA
    // variants and both hit-shading variants go through
    // `compile_glass_rt_shaders`.
    #[test]
    fn glass_rt_shaders_compile() {
        concinnity_shader::require_dxc!();
        for msaa in [1u32, 4] {
            super::compile_glass_rt_shaders(msaa, false)
                .unwrap_or_else(|e| panic!("glass_rt shaders (msaa={msaa}) must compile: {e}"));
        }
    }

    // And the see-through mesh family, whose vertex stage is a second one (it
    // applies the model matrix) and whose fragments carry the same SM 6.5 trace.
    #[test]
    fn glass_mesh_shaders_compile() {
        concinnity_shader::require_dxc!();
        for msaa in [1u32, 4] {
            super::compile_glass_mesh_shaders(msaa, false)
                .unwrap_or_else(|e| panic!("glass_mesh shaders (msaa={msaa}) must compile: {e}"));
        }
    }
}
