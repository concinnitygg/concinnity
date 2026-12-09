//! Shadow maps on WebGPU: a depth-only pass per slice of a map, the sun's
//! cascades or the shadowed spots', drawing that slice's lists through
//! `shadow.hlsl`'s bindless vertex stage. Group 0 binds the slice's shadow
//! block, group 1 the object records and vertices the main pass binds, and the
//! push group which of the block's projections the slice draws through and the
//! camera planet tiles morph by.

use std::mem::offset_of;

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::mesh_payload::Vertex;
use concinnity_engine::gfx::render_types::{
    ShadowPassPush, ShadowUniforms, StreamSlots, TileMorphView,
};
use concinnity_engine::render::depth::{DEPTH_CLEAR, DEPTH_WRITE_COMPARE};
use concinnity_engine::render::shadow::bias;

use super::bind::{Entry, bind, group, layout_of};
use super::indirect::draw_slots;
use super::scene_compare;

// The position, the only attribute the stage reads.
const POSITION: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];

/// The shadow maps' format.
pub(super) const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// The depth-only pipeline every shadow map draws with, and the groups every
/// slice shares.
pub(super) struct ShadowPipeline {
    pipeline: wgpu::RenderPipeline,
    global_layout: wgpu::BindGroupLayout,
    push_layout: wgpu::BindGroupLayout,
    // Group 1, the scene, then group 2, empty.
    shared: [wgpu::BindGroup; 2],
}

/// What the shadow pass binds of the scene.
pub(super) struct ShadowScene<'a> {
    /// The object records.
    pub(super) objects: &'a wgpu::Buffer,
    /// The vertices, read as floats by a planet tile's morph.
    pub(super) vertices: &'a wgpu::Buffer,
}

/// Where a map's slices find their projections.
#[derive(Clone, Copy)]
pub(super) enum Projections<'a> {
    /// One shadow block, slice `i` drawn through its `light_vps[i]`.
    Indexed(&'a wgpu::Buffer),
    /// A shadow block per slice, `stride` bytes apart, each drawn through its
    /// `light_vps[0]`.
    PerSlice(&'a wgpu::Buffer, u64),
}

/// A shadow map: its slices, each slice's bind groups, and its push blocks.
pub(super) struct ShadowSlices {
    slices: Vec<Slice>,
    pushes: wgpu::Buffer,
    stride: u64,
    sampled: wgpu::TextureView,
}

// One slice's layer of the map and its own groups.
struct Slice {
    target: wgpu::TextureView,
    global: wgpu::BindGroup,
    push: wgpu::BindGroup,
}

/// A shadow map's shape.
#[derive(Clone, Copy)]
pub(super) struct SliceShape {
    /// The map's name, for its labels.
    pub(super) label: &'static str,
    /// A slice's edge in texels.
    pub(super) size: u32,
    /// The slices.
    pub(super) layers: u32,
}

impl ShadowPipeline {
    /// The pipeline `vertex` draws with over `scene`.
    pub(super) fn new(
        device: &wgpu::Device,
        vertex: &wgpu::ShaderModule,
        scene: &ShadowScene<'_>,
    ) -> Self {
        let vertex_stage = wgpu::ShaderStages::VERTEX;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let (surface_layout, surfaces) = group(
            device,
            "shadow surfaces",
            &[
                (0, vertex_stage, Entry::buffer(read, scene.objects)),
                (3, vertex_stage, Entry::buffer(read, scene.vertices)),
            ],
        );
        let (empty_layout, empty) = group(device, "shadow empty", &[]);
        let global_layout = uniform_layout(device, "shadow global", size_of::<ShadowUniforms>());
        let push_layout = uniform_layout(device, "shadow push", size_of::<ShadowPassPush>());
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow"),
            bind_group_layouts: &[
                Some(&global_layout),
                Some(&surface_layout),
                Some(&empty_layout),
                Some(&push_layout),
            ],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: vertex,
                entry_point: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &POSITION,
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SHADOW_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(scene_compare(DEPTH_WRITE_COMPARE)),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: i32::saturating_from(bias::RASTER_CONSTANT),
                    slope_scale: bias::RASTER_SLOPE,
                    clamp: bias::RASTER_CLAMP,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            global_layout,
            push_layout,
            shared: [surfaces, empty],
        }
    }
}

impl ShadowSlices {
    /// A map `shape` lays out, its slices drawing through `projections`, each
    /// slice's push block written through `queue` with its projection's index.
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &ShadowPipeline,
        shape: SliceShape,
        projections: Projections<'_>,
    ) -> Self {
        let map = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(shape.label),
            size: wgpu::Extent3d {
                width: shape.size,
                height: shape.size,
                depth_or_array_layers: shape.layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
        });
        let sampled = map.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let stride = uniform_stride(
            size_of::<ShadowPassPush>(),
            device.limits().min_uniform_buffer_offset_alignment,
        );
        let pushes = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(shape.label),
            size: stride * u64::from(shape.layers),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let slices = (0..shape.layers)
            .map(|layer| {
                let (uniforms, offset, cascade_idx) = match projections {
                    Projections::Indexed(buffer) => (buffer, 0, layer),
                    Projections::PerSlice(buffer, stride) => (buffer, u64::from(layer) * stride, 0),
                };
                let push = ShadowPassPush {
                    cascade_idx,
                    _pad: [0; 3],
                    tile_morph: TileMorphView::default(),
                };
                let at = u64::from(layer) * stride;
                queue.write_buffer(&pushes, at, bytemuck::bytes_of(&push));
                Slice {
                    target: map.create_view(&wgpu::TextureViewDescriptor {
                        label: Some(shape.label),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    }),
                    global: uniform_group(
                        device,
                        &pipeline.global_layout,
                        uniforms,
                        offset,
                        size_of::<ShadowUniforms>(),
                    ),
                    push: uniform_group(
                        device,
                        &pipeline.push_layout,
                        &pushes,
                        at,
                        size_of::<ShadowPassPush>(),
                    ),
                }
            })
            .collect();
        Self {
            slices,
            pushes,
            stride,
            sampled,
        }
    }

    /// The map as the main pass samples it, every slice a layer.
    pub(super) fn sampled(&self) -> &wgpu::TextureView {
        &self.sampled
    }

    /// The map's slices.
    pub(super) fn len(&self) -> usize {
        self.slices.len()
    }

    /// Queue slice `slice`'s camera that planet tiles morph by.
    pub(super) fn write_tile_morph(
        &self,
        queue: &wgpu::Queue,
        slice: usize,
        tile_morph: TileMorphView,
    ) {
        let at = slice as u64 * self.stride + offset_of!(ShadowPassPush, tile_morph) as u64;
        queue.write_buffer(&self.pushes, at, bytemuck::bytes_of(&tile_morph));
    }

    /// Begin slice `slice`'s pass on `encoder`, clearing its layer, or `None`
    /// past the last slice.
    pub(super) fn begin<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        slice: usize,
    ) -> Option<wgpu::RenderPass<'e>> {
        let target = &self.slices.get(slice)?.target;
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: target,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(DEPTH_CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    /// Draw every slot of `slots` from slice `slice`'s `lists` with
    /// `pipeline`, over `vertices` and `indices`, on `encoder`, a render pass
    /// or a bundle.
    pub(super) fn draw<'a>(
        &'a self,
        encoder: &mut impl wgpu::util::RenderEncoder<'a>,
        pipeline: &'a ShadowPipeline,
        slice: usize,
        geometry: (&'a wgpu::Buffer, &'a wgpu::Buffer),
        lists: (&'a wgpu::Buffer, StreamSlots),
    ) {
        let Some(slice) = self.slices.get(slice) else {
            return;
        };
        let (vertices, indices) = geometry;
        encoder.set_pipeline(&pipeline.pipeline);
        encoder.set_bind_group(0, Some(&slice.global), &[]);
        for (index, group) in (1u32..).zip(&pipeline.shared) {
            encoder.set_bind_group(index, Some(group), &[]);
        }
        encoder.set_bind_group(
            concinnity_shader::PUSH_CONSTANT_GROUP,
            Some(&slice.push),
            &[],
        );
        encoder.set_vertex_buffer(0, Some(vertices.slice(..)));
        encoder.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
        draw_slots(encoder, lists.0, lists.1);
    }
}

// The layout of one uniform block of `size` bytes the vertex stage reads.
fn uniform_layout(device: &wgpu::Device, label: &str, size: usize) -> wgpu::BindGroupLayout {
    let block = wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: wgpu::BufferSize::new(size as u64),
    };
    layout_of(device, label, &[(0, wgpu::ShaderStages::VERTEX, block)])
}

// A group of `layout` binding `size` bytes of `buffer` from `offset`.
fn uniform_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
    offset: u64,
    size: usize,
) -> wgpu::BindGroup {
    let entry = Entry::Buffer(
        wgpu::BufferBindingType::Uniform,
        wgpu::BufferBinding {
            buffer,
            offset,
            size: wgpu::BufferSize::new(size as u64),
        },
    );
    bind(
        device,
        "shadow slice",
        layout,
        &[(0, wgpu::ShaderStages::VERTEX, entry)],
    )
}

/// The bytes between blocks of `size` bytes a uniform binds at their own
/// offsets: the block, rounded up to the device's offset `alignment`.
pub(super) fn uniform_stride(size: usize, alignment: u32) -> u64 {
    (size as u64).next_multiple_of(u64::from(alignment.max(1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_block_starts_on_the_alignment() {
        let push = size_of::<ShadowPassPush>();
        assert_eq!(uniform_stride(push, 256), 256);
        assert_eq!(uniform_stride(push, 16), 48);
        assert_eq!(uniform_stride(push, 0), 48);
    }
}
