//! `GlassPanel`: the simplest producer for the engine's transparent pass. Each
//! panel is a flat world-space quad (built once at init) that contributes one
//! [`TransparentDraw`] per frame. The shared `encode_transparent` encoder sorts
//! it back-to-front against water + other panels and draws it; the fragment
//! shader refracts the pre-transparent scene snapshot, tints it, and adds a
//! Fresnel rim (see shaders/glass.hlsl).

#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::GlassPanel;
use concinnity_engine::geometry::glass_quad::build_glass_quad;
use concinnity_engine::gfx::mesh_payload::Vertex;
use concinnity_engine::gfx::render_types::DrawIndex;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::planar_reflection::PlanarFramePlan;
use concinnity_engine::render::post::device::PostExtent;
use concinnity_engine::render::post::glass_reflection::GlassHistory;
use concinnity_engine::render::transparent;
use concinnity_engine::render::transparent::SeeThroughMesh;
use concinnity_engine::render::uniforms::{GlassParams, TransparentView};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlendFactor, MTLBuffer, MTLDepthStencilState, MTLDevice, MTLPixelFormat,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResourceOptions, MTLTexture,
    MTLTextureUsage, MTLVertexFormat, MTLVertexStepFunction, MTLViewport,
};

use super::allocator::{DeviceAllocator, PooledTexture};
use super::builtin_shaders;
use super::context::{GlassState, MtlContext};
use super::depth::Depth;
use super::descriptors::{TextureDesc, VertexAttr, VertexLayout, vertex_descriptor};
use super::error::allocation_failed;
use super::post::post_device::PostTarget;
use super::texture::upload_texture;
use super::transparent::{DrawParams, TransparentDraw};

// Per-panel GPU state: the static world-space quad VB + IB plus the per-panel
// uniform block. The quad is pre-transformed at build time, so there is no
// per-frame vertex work beyond projection.
pub(in crate::metal) struct GlassPanelRecord {
    pub(in crate::metal) vertex_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(in crate::metal) index_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(in crate::metal) index_count: u32,
    pub(in crate::metal) params: GlassParams,
    pub(in crate::metal) visible: bool,
    // World-space center, used for the back-to-front camera-distance sort.
    pub(in crate::metal) center: [f32; 3],
    // Planar reflection slot this pane samples (index into the
    // `PlanarReflectionSet`). `None` when the world has no planar set or this
    // pane's plane overflowed the budget; the shader then keeps the probe/sky
    // path. Assigned at init by `assign_planar_slots`.
    pub(in crate::metal) planar_slot: Option<usize>,
}

// Build the GPU record for one `GlassPanel`: generate the quad, upload it, and
// snapshot the per-panel uniforms.
pub(in crate::metal) fn build_glass_panel_record(
    device: &ProtocolObject<dyn MTLDevice>,
    panel: &GlassPanel,
) -> RenderResult<GlassPanelRecord> {
    let (verts, idxs) = build_glass_quad(panel.center, panel.normal, panel.half_size);

    // Flatten into the standard Vertex layout. Tangent is a placeholder (the
    // glass shader rebuilds its frame from the panel normal) and per-vertex
    // color is unused.
    let mut packed: Vec<Vertex> = Vec::with_capacity(verts.len());
    for (pos, normal, color, uv) in verts {
        packed.push(Vertex {
            pos,
            normal,
            tangent: [1.0, 0.0, 0.0],
            color,
            uv,
        });
    }
    let vb_bytes = packed.len() * size_of::<Vertex>();
    let ib_bytes = idxs.len() * size_of::<u16>();

    // SAFETY: the pointer and length describe the live `packed` allocation, and Metal copies those
    // bytes into the new buffer before the call returns.
    let vb = unsafe {
        let ptr = std::ptr::NonNull::new(packed.as_ptr() as *mut _).ok_or_else(|| {
            RenderError::Other("glass vertex buffer: source pointer is null".into())
        })?;
        device
            .newBufferWithBytes_length_options(ptr, vb_bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| allocation_failed("the glass vertex buffer"))?
    };
    // SAFETY: the pointer and length describe the live `idxs` allocation, and Metal copies those
    // bytes into the new buffer before the call returns.
    let ib = unsafe {
        let ptr = std::ptr::NonNull::new(idxs.as_ptr() as *mut _).ok_or_else(|| {
            RenderError::Other("glass index buffer: source pointer is null".into())
        })?;
        device
            .newBufferWithBytes_length_options(ptr, ib_bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| allocation_failed("the glass index buffer"))?
    };

    Ok(GlassPanelRecord {
        vertex_buffer: vb,
        index_buffer: ib,
        index_count: u32::saturating_from(idxs.len()),
        params: GlassParams::from_panel(panel, false),
        visible: panel.visible,
        center: panel.center,
        // Patched after `assign_planar_slots` runs over all reflectors in init.
        planar_slot: None,
    })
}

// A ray-traced glass pipeline and its reduced reflection pre-pass: `shade`
// draws the glass into the scene, and `reflection` traces into the reduced
// target `shade` reads its reflection back from when the trace is scaled down.
pub(in crate::metal) struct TracedGlassPipelines {
    pub(in crate::metal) shade: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub(in crate::metal) reflection: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
}

// The pane pipelines: the probe-path one, with the standard 5-attribute vertex
// layout at buffer(1) blended into the scene, and the flat and textured traced
// pairs where the device traces. The textured trace samples the reflected
// hit's maps from the bindless pool (buffer 10).
pub(in crate::metal) struct GlassPipelines {
    base: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    rt: Option<TracedGlassPipelines>,
    rt_textured: Option<TracedGlassPipelines>,
}

impl GlassPipelines {
    // Whether the traced pairs were built.
    pub(in crate::metal) fn traces(&self) -> bool {
        self.rt.is_some()
    }
}

// The see-through mesh's traced pairs: a per-draw model matrix and shading
// off the interpolated normal, flat and textured.
pub(in crate::metal) struct GlassMeshPipelines {
    rt: TracedGlassPipelines,
    rt_textured: TracedGlassPipelines,
}

// The pane pipelines, the traced pairs only when `trace`, from the sources
// `hot_reload` selects. Init and a shader reload both build through it.
pub(in crate::metal) fn build_glass_pipelines(
    device: &ProtocolObject<dyn MTLDevice>,
    trace: bool,
    hot_reload: bool,
) -> RenderResult<GlassPipelines> {
    let traced = |shade, reflection| {
        build_traced_glass_pipelines(
            device,
            hot_reload,
            &builtin_shaders::GLASS_VERT,
            shade,
            reflection,
        )
    };
    let (rt, rt_textured) = if trace {
        (
            Some(traced(
                &builtin_shaders::GLASS_FRAG_RT,
                &builtin_shaders::GLASS_REFLECTION_FRAG,
            )?),
            Some(traced(
                &builtin_shaders::GLASS_FRAG_RT_TEXTURED,
                &builtin_shaders::GLASS_REFLECTION_FRAG_TEXTURED,
            )?),
        )
    } else {
        (None, None)
    };
    Ok(GlassPipelines {
        base: build_glass_pipeline_with(device, hot_reload, &builtin_shaders::GLASS_FRAG)?,
        rt,
        rt_textured,
    })
}

// The see-through mesh's traced pairs, from the sources `hot_reload` selects.
// Built only on RT-capable devices. Init and a shader reload both build
// through it.
pub(in crate::metal) fn build_glass_mesh_pipelines(
    device: &ProtocolObject<dyn MTLDevice>,
    hot_reload: bool,
) -> RenderResult<GlassMeshPipelines> {
    let traced = |shade, reflection| {
        build_traced_glass_pipelines(
            device,
            hot_reload,
            &builtin_shaders::GLASS_MESH_VERT,
            shade,
            reflection,
        )
    };
    Ok(GlassMeshPipelines {
        rt: traced(
            &builtin_shaders::GLASS_MESH_FRAG_RT,
            &builtin_shaders::GLASS_MESH_REFLECTION_FRAG,
        )?,
        rt_textured: traced(
            &builtin_shaders::GLASS_MESH_FRAG_RT_TEXTURED,
            &builtin_shaders::GLASS_MESH_REFLECTION_FRAG_TEXTURED,
        )?,
    })
}

impl GlassState {
    fn pipeline(&self) -> Option<&Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        self.pipelines.as_ref().map(|p| &p.base)
    }

    pub(in crate::metal) fn pipeline_rt(&self) -> Option<&TracedGlassPipelines> {
        self.pipelines.as_ref()?.rt.as_ref()
    }

    pub(in crate::metal) fn pipeline_rt_textured(&self) -> Option<&TracedGlassPipelines> {
        self.pipelines.as_ref()?.rt_textured.as_ref()
    }

    pub(in crate::metal) fn mesh_pipeline_rt(&self) -> Option<&TracedGlassPipelines> {
        self.mesh_pipelines.as_ref().map(|p| &p.rt)
    }

    pub(in crate::metal) fn mesh_pipeline_rt_textured(&self) -> Option<&TracedGlassPipelines> {
        self.mesh_pipelines.as_ref().map(|p| &p.rt_textured)
    }
}

// The probe-path pane pipeline, whose stages come from the single-source
// `glass.hlsl`. Each fragment variant declares only the resources it binds, so
// each is its own metallib while the vertex is compiled once for all of them.
fn build_glass_pipeline_with(
    device: &ProtocolObject<dyn MTLDevice>,
    hot_reload: bool,
    fragment: &builtin_shaders::ShaderProgram,
) -> RenderResult<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vert_fn =
        builtin_shaders::entry_function(device, &builtin_shaders::GLASS_VERT, hot_reload)?;
    let frag_fn = builtin_shaders::entry_function(device, fragment, hot_reload)?;
    build_transparent_pipeline_stages(device, &vert_fn, &frag_fn)
}

// A traced pair over one vertex stage: `shade` blends into the scene, and
// `reflection` overwrites the reduced reflection target.
fn build_traced_glass_pipelines(
    device: &ProtocolObject<dyn MTLDevice>,
    hot_reload: bool,
    vertex: &builtin_shaders::ShaderProgram,
    shade: &builtin_shaders::ShaderProgram,
    reflection: &builtin_shaders::ShaderProgram,
) -> RenderResult<TracedGlassPipelines> {
    let vert_fn = builtin_shaders::entry_function(device, vertex, hot_reload)?;
    let shade_fn = builtin_shaders::entry_function(device, shade, hot_reload)?;
    let reflection_fn = builtin_shaders::entry_function(device, reflection, hot_reload)?;
    Ok(TracedGlassPipelines {
        shade: build_transparent_pipeline_stages(device, &vert_fn, &shade_fn)?,
        reflection: transparent_pipeline(
            device,
            &vert_fn,
            &reflection_fn,
            TransparentOutput::ReflectionLayer,
        )?,
    })
}

// The reduced glass reflection pre-pass targets. Both layers draw in turn into
// one set: the traced reflection (rgb) and the surface's distance from the
// camera (a), how far behind it each reflection appears (r) and how far that
// moved with the surface (gba), and the depth each layer clears and tests
// against. Each then accumulates into `history`, which the glass draws read.
// `empty` is the layer the first one peels behind.
pub(in crate::metal) struct GlassReflectionTargets {
    pub(in crate::metal) layer: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(in crate::metal) hits: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(in crate::metal) depth: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(in crate::metal) empty: PooledTexture,
    pub(in crate::metal) depth_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    pub(in crate::metal) history: GlassHistory<PostTarget>,
}

// What the pre-pass writes the reflection and its hits as.
const REFLECTION_FORMAT: MTLPixelFormat = MTLPixelFormat::RGBA16Float;

impl GlassReflectionTargets {
    // Targets of `width` x `height`, with the accumulation `history`.
    fn new(
        alloc: &DeviceAllocator,
        (width, height): (u32, u32),
        history: GlassHistory<PostTarget>,
    ) -> RenderResult<Self> {
        let device = alloc.device();
        Ok(Self {
            layer: reduced_target(device, REFLECTION_FORMAT, width, height)
                .ok_or_else(|| allocation_failed("the glass reflection layer"))?,
            hits: reduced_target(device, REFLECTION_FORMAT, width, height)
                .ok_or_else(|| allocation_failed("the glass reflection hits"))?,
            depth: reduced_target(device, MTLPixelFormat::Depth32Float, width, height)
                .ok_or_else(|| allocation_failed("the glass reflection depth"))?,
            empty: upload_texture(alloc, 1, 1, &[0u8; 4])?,
            depth_state: Depth::write().state(device)?,
            history,
        })
    }

    fn extent(&self) -> (u32, u32) {
        (
            u32::saturating_from(self.depth.width()),
            u32::saturating_from(self.depth.height()),
        )
    }

    // The pre-pass's viewport, moved to `origin`.
    pub(in crate::metal) fn viewport(&self, origin: [f32; 2]) -> MTLViewport {
        MTLViewport {
            originX: f64::from(origin[0]),
            originY: f64::from(origin[1]),
            width: self.depth.width() as f64,
            height: self.depth.height() as f64,
            znear: 0.0,
            zfar: 1.0,
        }
    }
}

fn reduced_target(
    device: &ProtocolObject<dyn MTLDevice>,
    format: MTLPixelFormat,
    width: u32,
    height: u32,
) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    let desc = TextureDesc {
        format,
        width: width as usize,
        height: height as usize,
        usage: MTLTextureUsage(MTLTextureUsage::ShaderRead.0 | MTLTextureUsage::RenderTarget.0),
        ..Default::default()
    }
    .build();
    device.newTextureWithDescriptor(&desc)
}

// Shared descriptor for every transparent-pass pipeline (glass panes, glass
// meshes, water surfaces): the standard 5-attribute vertex layout at buffer(1)
// and straight-alpha blending into the RGBA16Float scene target, with no depth
// attachment.
pub(in crate::metal) fn build_transparent_pipeline_stages(
    device: &ProtocolObject<dyn MTLDevice>,
    vert_fn: &ProtocolObject<dyn objc2_metal::MTLFunction>,
    frag_fn: &ProtocolObject<dyn objc2_metal::MTLFunction>,
) -> RenderResult<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    transparent_pipeline(device, vert_fn, frag_fn, TransparentOutput::Scene)
}

// What a transparent-pass pipeline draws into.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TransparentOutput {
    // Straight-alpha blended over the scene, with no depth attachment.
    Scene,
    // Overwriting a glass reflection layer, depth-tested against its
    // `Depth32Float` attachment.
    ReflectionLayer,
}

// The transparent-pass pipeline over the shared vertex layout.
fn transparent_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    vert_fn: &ProtocolObject<dyn objc2_metal::MTLFunction>,
    frag_fn: &ProtocolObject<dyn objc2_metal::MTLFunction>,
    output: TransparentOutput,
) -> RenderResult<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vert_desc = vertex_descriptor(
        &[
            VertexAttr {
                index: 0,
                format: MTLVertexFormat::Float3,
                offset: 0,
                buffer_index: 1,
            },
            VertexAttr {
                index: 1,
                format: MTLVertexFormat::Float3,
                offset: 12,
                buffer_index: 1,
            },
            VertexAttr {
                index: 2,
                format: MTLVertexFormat::Float3,
                offset: 24,
                buffer_index: 1,
            },
            VertexAttr {
                index: 3,
                format: MTLVertexFormat::Float3,
                offset: 36,
                buffer_index: 1,
            },
            VertexAttr {
                index: 4,
                format: MTLVertexFormat::Float2,
                offset: 48,
                buffer_index: 1,
            },
        ],
        &[VertexLayout {
            buffer_index: 1,
            stride: size_of::<Vertex>(),
            step: MTLVertexStepFunction::PerVertex,
        }],
    );

    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexDescriptor(Some(&vert_desc));
    desc.setVertexFunction(Some(vert_fn));
    desc.setFragmentFunction(Some(frag_fn));
    desc.setRasterSampleCount(1);
    let blend = output == TransparentOutput::Scene;
    if !blend {
        desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
    }
    // SAFETY: plain descriptor property setters; the subscripted slots are ones this descriptor
    // declares.
    unsafe {
        let ca = desc.colorAttachments().objectAtIndexedSubscript(0);
        ca.setPixelFormat(MTLPixelFormat::RGBA16Float);
        ca.setBlendingEnabled(blend);
        ca.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
        ca.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        ca.setSourceAlphaBlendFactor(MTLBlendFactor::SourceAlpha);
        ca.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    }
    if blend {
        super::reactive_mask::declare_target(&desc);
    } else {
        // SAFETY: a plain descriptor property setter on a slot this descriptor declares.
        unsafe { desc.colorAttachments().objectAtIndexedSubscript(1) }
            .setPixelFormat(REFLECTION_FORMAT);
    }

    device
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| RenderError::ShaderCompile(format!("transparent pipeline state: {e:?}")))
}

impl MtlContext {
    // One `TransparentDraw` per visible panel, binding the scene snapshot at
    // texture(0) and depth at texture(1). A pane with a rendered planar slot
    // binds its resolve at texture(11) and samples it instead of the probe cube.
    pub(in crate::metal) fn collect_glass_transparent_draws(
        &self,
        view: &TransparentView,
        bindless: bool,
        mirrors: &PlanarFramePlan,
        out: &mut Vec<TransparentDraw>,
    ) {
        // Textured RT trace with bindless, flat RT trace without, probe cube
        // with RT off.
        let rt_on = self.rt.accel.is_some();
        let traced = match (
            rt_on && bindless,
            self.glass.pipeline_rt_textured(),
            rt_on,
            self.glass.pipeline_rt(),
        ) {
            (true, Some(p), _, _) | (_, _, true, Some(p)) => Some(p),
            _ => None,
        };
        let (pipeline, reflection_pipeline) = match traced {
            Some(t) => (&t.shade, self.glass_reflection_pipeline(t)),
            None => match self.glass.pipeline() {
                Some(p) => (p, None),
                None => return,
            },
        };
        let cam = view.camera_pos;
        let planar_set = self.planar_reflection.as_ref();
        for panel in &self.glass.panels {
            if !panel.visible {
                continue;
            }
            // The live prefilter mip count (0 = no env map -> white rim) rides
            // the shared view; the reflection-probe cubes + set are bound
            // globally by `encode_transparent`.
            let mut params = panel.params;
            let mut planar = None;
            // Select the sharp planar reflection when this frame rendered the
            // pane's slot; bind that slot's resolve at the planar slot (overriding
            // the global default). Otherwise the shader keeps the probe / sky path.
            if mirrors.samples_mirror(panel.planar_slot)
                && let Some(targets) = panel
                    .planar_slot
                    .and_then(|s| planar_set.and_then(|set| set.targets.get(s)))
            {
                params.planar = GlassParams::planar_lane(true);
                planar = Some(targets.resolve.clone());
            }
            let c = panel.center;
            let sort_distance = transparent::sort_distance(c, [cam[0], cam[1], cam[2]]);
            out.push(TransparentDraw {
                pipeline: pipeline.clone(),
                reflection_pipeline: reflection_pipeline.clone(),
                vertex_buffer: panel.vertex_buffer.clone(),
                index_buffer: panel.index_buffer.clone(),
                index_count: panel.index_count,
                index_type: objc2_metal::MTLIndexType::UInt16,
                index_offset_bytes: 0,
                base_vertex: 0,
                params: DrawParams::Glass(params),
                planar,
                sort_distance,
                then: None,
            });
        }
    }

    // Keep the reduced glass reflection targets matched to the trace divisor
    // and render size: present only while glass traces at a divisor above 1.
    pub(in crate::metal) fn sync_glass_reflection_target(
        &mut self,
        render_w: u32,
        render_h: u32,
    ) -> RenderResult<()> {
        let traced = self.glass.accumulate.is_some() && self.rt.accel.is_some();
        let settings = self.rt.settings.filter(|s| s.divisor > 1 && traced);
        let extent = settings.map(|s| s.trace_extent(render_w, render_h));
        let current = self
            .glass
            .reflection_targets
            .as_ref()
            .map(GlassReflectionTargets::extent);
        if extent == current {
            return Ok(());
        }
        self.glass.reflection_targets = match settings {
            Some(s) => {
                let render = PostExtent {
                    width: render_w,
                    height: render_h,
                };
                let history = GlassHistory::new(&self.post_device(), s.divisor, render)?;
                let extent = s.trace_extent(render_w, render_h);
                Some(GlassReflectionTargets::new(
                    &self.hw.allocator,
                    extent,
                    history,
                )?)
            }
            None => None,
        };
        Ok(())
    }

    // The reduced reflection pre-pass pipeline for a traced glass draw, or
    // `None` while glass traces in place (no reduced targets this frame).
    fn glass_reflection_pipeline(
        &self,
        traced: &TracedGlassPipelines,
    ) -> Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        self.glass
            .reflection_targets
            .as_ref()
            .map(|_| traced.reflection.clone())
    }

    // Whether a material opted into see-through glass and the mesh pipeline
    // built. Independent of `rt.accel`, since the BLAS build needs it before
    // `rt.accel` is assigned.
    pub(in crate::metal) fn seethrough_meshes_enabled(&self) -> bool {
        !self.glass.seethrough_mesh_indices.is_empty() && self.glass.mesh_pipeline_rt().is_some()
    }

    // Whether see-through meshes draw in the transparent pass this frame; when
    // false they render opaque in the main pass.
    pub(in crate::metal) fn mesh_glass_active(&self) -> bool {
        self.seethrough_meshes_enabled() && self.rt_transparent_active()
    }

    // Whether a see-through mesh is visible and its pipelines are built,
    // whether or not ray tracing is live to draw it.
    pub(in crate::metal) fn see_through_mesh_visible(&self) -> bool {
        self.seethrough_meshes_enabled()
            && self.glass.seethrough_mesh_indices.iter().any(|&i| {
                self.state
                    .draw
                    .objects
                    .get(i)
                    .is_some_and(|o| o.visible && o.resident)
            })
    }

    // One `TransparentDraw` per visible see-through glass mesh, drawn from the
    // shared scene buffers. A no-op unless `mesh_glass_active`, the same gate
    // that skips the meshes in the opaque pass and the BLAS.
    pub(in crate::metal) fn collect_mesh_transparent_draws(
        &self,
        view: &TransparentView,
        bindless: bool,
        out: &mut Vec<TransparentDraw>,
    ) {
        if !self.mesh_glass_active() {
            return;
        }
        // Textured trace in a bindless world (reflected hits carry their textures),
        // else the flat trace (reflected-hit material tint). `mesh_glass_active`
        // guarantees the flat pipeline exists.
        let traced = match (bindless, self.glass.mesh_pipeline_rt_textured()) {
            (true, Some(p)) => p,
            _ => match self.glass.mesh_pipeline_rt() {
                Some(p) => p,
                None => return,
            },
        };
        let reflection_pipeline = self.glass_reflection_pipeline(traced);
        let prefilter_mip_count = self.scene.env_map.prefilter_mip_count as f32;
        let cam = [view.camera_pos[0], view.camera_pos[1], view.camera_pos[2]];
        for &idx in &self.glass.seethrough_mesh_indices {
            let Some(obj) = self.state.draw.objects.get(idx) else {
                continue;
            };
            if !obj.visible || !obj.resident {
                continue;
            }
            let last_model = self
                .state
                .see_through
                .last_model(DrawIndex::from_usize(idx), obj.model);
            let mesh = SeeThroughMesh::new(obj, last_model, cam, prefilter_mip_count);
            out.push(TransparentDraw {
                pipeline: traced.shade.clone(),
                reflection_pipeline: reflection_pipeline.clone(),
                vertex_buffer: self.scene.vertex_buffer.retained(),
                index_buffer: self.scene.index_buffer.retained(),
                index_count: u32::saturating_from(mesh.index_count),
                index_type: objc2_metal::MTLIndexType::UInt32,
                index_offset_bytes: mesh.index_offset * size_of::<u32>(),
                base_vertex: mesh.base_vertex,
                params: DrawParams::GlassMesh(mesh.params),
                planar: None,
                sort_distance: mesh.distance,
                then: None,
            });
        }
    }
}
