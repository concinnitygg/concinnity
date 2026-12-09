//! Shader-source helpers shared across every Metal pipeline builder plus the
//! two genuinely cross-effect pipelines: the text overlay and the post-process
//! composite. Per-effect pipeline builders (bloom, TAA, velocity, SSAO, SSR,
//! decal, fog, auto-exposure, cull) live next to their encoders in the
//! matching `post/*.rs` / `decal.rs` / `fog.rs` / `auto_exposure.rs` /
//! `cull.rs` files so each effect is a single unit.
#![deny(unsafe_op_in_unsafe_fn)]

use std::borrow::Cow;

use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::shader::programs::surface;
use dispatch2::DispatchData;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLDevice as _, MTLPixelFormat, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
};

use crate::metal::descriptors::{VertexAttr, VertexLayout, vertex_descriptor};
use crate::metal::post::fullscreen::{FullscreenBlend, build_fullscreen_pipeline};

pub(super) fn ns_str(s: &str) -> Retained<NSString> {
    NSString::from_str(s)
}

// The hand-written cull encode kernel, the one built-in shader authored in MSL.
pub(super) const CULL_ENCODE: &str = "cull_encode.metal";

// The cull encode kernel's MSL. Under hot-reload the checkout's copy wins when
// it is readable, so a saved edit is picked up on the next build; otherwise, or
// when the read fails, the embedded copy.
pub(super) fn cull_encode_source(hot_reload: bool) -> Cow<'static, str> {
    if hot_reload {
        let path = format!(
            "{}/src/metal/shaders/{CULL_ENCODE}",
            env!("CARGO_MANIFEST_DIR")
        );
        match std::fs::read_to_string(&path) {
            Ok(s) => return Cow::Owned(s),
            Err(e) => {
                tracing::debug!(
                    "hot-reload: falling back to embedded source for {CULL_ENCODE} ({e})"
                );
            }
        }
    }
    Cow::Borrowed(include_str!("shaders/cull_encode.metal"))
}

// The cull encode kernel as a player fetches it.
pub(super) fn cull_encode_planned(hot_reload: bool) -> crate::shader::shipped::Planned {
    crate::shader::shipped::Planned {
        name: CULL_ENCODE.to_string(),
        label: CULL_ENCODE.to_string(),
        source: cull_encode_source(hot_reload).into_owned(),
        compile: crate::shader::shipped::Compile::Msl,
    }
}

// The cull encode kernel's MTLLibrary, from the metallib an export shipped when
// its source is unedited, else a cached or fresh compile.
pub(super) fn cull_encode_library(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
    hot_reload: bool,
) -> RenderResult<Retained<ProtocolObject<dyn objc2_metal::MTLLibrary>>> {
    let planned = cull_encode_planned(hot_reload);
    super::msl_cache::compiled_library(
        device,
        &planned.source,
        &planned.name,
        planned.shipped(concinnity_core::platform::Platform::Metal),
    )
}

// The world Shader's MSL for `program`: the cook's text, or a compile of the
// current templates when it predates them.
fn world_msl<'a>(
    programs: &'a concinnity_engine::components::ShaderPrograms,
    program: &surface::Program,
    hot_reload: bool,
) -> RenderResult<Cow<'a, [u8]>> {
    let req = crate::shader::surface_source::Request {
        platform: concinnity_core::platform::Platform::Metal,
        hot_reload,
    };
    crate::shader::surface_source::artifact(programs, program, req, crate::shader::compile::cooked)
}

// `program`'s entry and the gates that tell apart the variants sharing it.
pub(super) fn gated_entry(program: &surface::Program) -> String {
    match program.gates {
        [] => program.entry.to_string(),
        gates => format!("{} {}", program.entry, gates.join(" ")),
    }
}

// The world Shader's function for `program`. Each program is its own
// translation, so a pipeline takes its two stages from two of these.
pub(super) fn world_function(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
    hot_reload: bool,
    programs: &concinnity_engine::components::ShaderPrograms,
    program: &surface::Program,
) -> RenderResult<Retained<ProtocolObject<dyn objc2_metal::MTLFunction>>> {
    let msl = world_msl(programs, program, hot_reload)?;
    let label = format!("world shader {}", gated_entry(program));
    super::msl_cache::cooked_function(device, &msl, program.entry, &label)
}

// Load a MTLLibrary from raw .metallib bytes via a DispatchData.
pub(super) fn load_library(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
    bytes: &[u8],
) -> RenderResult<Retained<ProtocolObject<dyn objc2_metal::MTLLibrary>>> {
    let data = DispatchData::from_bytes(bytes);
    device
        .newLibraryWithData_error(&data)
        .map_err(|e| RenderError::ShaderCompile(format!("{e:?}")))
}

// Build the text overlay render pipeline from the single-source `text.hlsl`
// pair. Renders screen-space quads with alpha blending and no depth test.
pub(super) fn build_text_pipeline(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
    swap_pixel_format: MTLPixelFormat,
    hot_reload: bool,
) -> RenderResult<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    use objc2_metal::{MTLBlendFactor, MTLVertexFormat, MTLVertexStepFunction};

    // Each entry compiles to its own metallib, so the two stages come from
    // separate libraries and pair by semantic.
    let vert_fn = crate::metal::builtin_shaders::entry_function(
        device,
        &crate::metal::builtin_shaders::TEXT_VERT,
        hot_reload,
    )?;
    let frag_fn = crate::metal::builtin_shaders::entry_function(
        device,
        &crate::metal::builtin_shaders::TEXT_FRAG,
        hot_reload,
    )?;

    // Vertex layout: pos (float2) @ 0, uv (float2) @ 8, color (float3) @ 16,
    // mode (float) @ 28; buffer(1). Mirrors TextVertex in render_types.rs.
    let vert_desc = vertex_descriptor(
        &[
            VertexAttr {
                index: 0,
                format: MTLVertexFormat::Float2,
                offset: 0,
                buffer_index: 1,
            },
            VertexAttr {
                index: 1,
                format: MTLVertexFormat::Float2,
                offset: 8,
                buffer_index: 1,
            },
            VertexAttr {
                index: 2,
                format: MTLVertexFormat::Float3,
                offset: 16,
                buffer_index: 1,
            },
            VertexAttr {
                index: 3,
                format: MTLVertexFormat::Float,
                offset: 28,
                buffer_index: 1,
            },
        ],
        &[VertexLayout {
            buffer_index: 1,
            stride: 32,
            step: MTLVertexStepFunction::PerVertex,
        }],
    );

    let pipeline_desc = MTLRenderPipelineDescriptor::new();
    pipeline_desc.setVertexDescriptor(Some(&vert_desc));
    pipeline_desc.setVertexFunction(Some(&vert_fn));
    pipeline_desc.setFragmentFunction(Some(&frag_fn));
    pipeline_desc.setRasterSampleCount(1);
    // SAFETY: plain descriptor property setters; the subscripted slots are ones this descriptor
    // declares.
    unsafe {
        let ca = pipeline_desc.colorAttachments().objectAtIndexedSubscript(0);
        // The composite pass already chose the swapchain format (BGRA8Unorm
        // for SDR; RGBA16Float for HDR EDR output): match it so text quads
        // can be drawn straight into the drawable in either mode.
        ca.setPixelFormat(swap_pixel_format);
        // Standard premultiplied-alpha blend so text sits on the tonemapped image.
        ca.setBlendingEnabled(true);
        ca.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
        ca.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        ca.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        ca.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    }

    device
        .newRenderPipelineStateWithDescriptor_error(&pipeline_desc)
        .map_err(|e| RenderError::ShaderCompile(format!("text pipeline state: {e:?}")))
}

// The composite pipeline: tonemap and gamma, FXAA and LUT for SDR, or linear
// passthrough for EDR, into the drawable.
pub(super) fn build_post_pipeline(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
    swap_pixel_format: MTLPixelFormat,
    hot_reload: bool,
) -> RenderResult<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    // Single color attachment matches the swapchain format chosen by
    // `configure_mtk_view` (`BGRA8Unorm` for SDR, `RGBA16Float` for HDR EDR).
    build_fullscreen_pipeline(
        device,
        &super::builtin_shaders::COMPOSITE_FRAG,
        swap_pixel_format,
        FullscreenBlend::Replace,
        hot_reload,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_cull_encode_holds_its_kernel() {
        assert!(cull_encode_source(false).contains("kernel void cull_scatter("));
    }

    #[test]
    fn hot_reload_reads_the_checkout_copy() {
        assert!(cull_encode_source(true).contains("kernel void cull_scatter("));
    }

    // Value of a `constant uint <name> = <N>u;` line in the encode kernel.
    fn encode_const(name: &str) -> u32 {
        let src = cull_encode_source(false);
        src.lines()
            .find_map(|line| {
                let (decl, value) = line
                    .trim()
                    .strip_prefix("constant uint ")?
                    .split_once('=')?;
                (decl.trim() == name)
                    .then(|| value.trim().trim_end_matches(';').trim_end_matches('u'))
            })
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("cull_encode.metal declares no `{name}`"))
    }

    #[test]
    fn the_bucket_limits_match_render_types() {
        use concinnity_engine::gfx::cull_status::CullStatus;
        use concinnity_engine::gfx::render_types::{
            GpuCullVariants, MAX_SHADER_BUCKETS, MAX_VARIANT_ROUTES,
        };
        assert_eq!(
            encode_const("MAX_SHADER_BUCKETS") as usize,
            MAX_SHADER_BUCKETS
        );
        assert_eq!(
            encode_const("MAX_VARIANT_ROUTES") as usize,
            MAX_VARIANT_ROUTES
        );
        assert_eq!(encode_const("CULL_BUCKET_SHIFT"), CullStatus::BUCKET_SHIFT);
        // Bound with setBytes, which takes at most 4 KB.
        assert!(size_of::<GpuCullVariants>() <= 4096);
    }

    // The scatter's group memory holds one entry per thread of the group it
    // is dispatched at.
    #[test]
    fn the_scatter_group_matches_the_dispatch() {
        use concinnity_engine::gfx::render_types::CULL_GROUP_RECORDS;
        use concinnity_engine::render::shader::programs::abi::cull::SCATTER_GROUP;
        let records = encode_const("CULL_GROUP_RECORDS");
        assert_eq!(records, CULL_GROUP_RECORDS);
        assert_eq!(SCATTER_GROUP.size, [records, 1, 1]);
    }

    // The hand-written `BucketRegion` and `CullVariants` in the encode kernel
    // lay out as their Rust twins: the kernel's source, compiled with a probe
    // that writes their sizes and offsets.
    #[test]
    fn the_encode_kernels_variant_block_matches_render_types_on_gpu() {
        use concinnity_engine::gfx::render_types::{GpuBucketRegion, GpuCullVariants};
        use objc2_foundation::NSString;
        use objc2_metal::{
            MTLBuffer as _, MTLCommandBuffer as _, MTLCommandEncoder as _, MTLCommandQueue as _,
            MTLComputeCommandEncoder as _, MTLDevice as _, MTLLibrary as _, MTLResourceOptions,
            MTLSize,
        };
        use std::mem::offset_of;
        let Some(device) = crate::metal::test_gpu::test_device() else {
            return;
        };
        let probe = "
kernel void layout_probe(device uint *out [[buffer(0)]]) {
    out[0] = sizeof(BucketRegion);
    out[1] = __builtin_offsetof(BucketRegion, runtime_first);
    out[2] = __builtin_offsetof(BucketRegion, offset);
    out[3] = sizeof(CullVariants);
    out[4] = __builtin_offsetof(CullVariants, day_reach);
    out[5] = __builtin_offsetof(CullVariants, routes);
    out[6] = __builtin_offsetof(CullVariants, regions);
}
";
        let source = format!("{}{probe}", cull_encode_source(false));
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(&source), None)
            .expect("the encode kernel compiles with the probe");
        let function = library
            .newFunctionWithName(&NSString::from_str("layout_probe"))
            .expect("probe");
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function)
            .expect("probe pipeline");
        let out = device
            .newBufferWithLength_options(7 * 4, MTLResourceOptions::StorageModeShared)
            .expect("buffer");
        let queue = device.newCommandQueue().expect("queue");
        let cmd = queue.commandBuffer().expect("command buffer");
        let enc = cmd.computeCommandEncoder().expect("encoder");
        enc.setComputePipelineState(&pipeline);
        // SAFETY: `out` is a live buffer at index 0, the probe's one argument.
        unsafe { enc.setBuffer_offset_atIndex(Some(&out), 0, 0) };
        let one = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(one, one);
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        // SAFETY: the command buffer completed, so the shared buffer holds the
        // probe's seven words and nothing writes it.
        let got = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<u32>(), 7) };
        let want = [
            size_of::<GpuBucketRegion>(),
            offset_of!(GpuBucketRegion, runtime_first),
            offset_of!(GpuBucketRegion, offset),
            size_of::<GpuCullVariants>(),
            offset_of!(GpuCullVariants, day_reach),
            offset_of!(GpuCullVariants, routes),
            offset_of!(GpuCullVariants, regions),
        ];
        let got: Vec<usize> = got.iter().map(|&w| w as usize).collect();
        assert_eq!(got, want);
    }
}
