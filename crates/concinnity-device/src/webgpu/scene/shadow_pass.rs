//! The sun's cascaded shadows on WebGPU: a depth-only pass per cascade into
//! one layer of the cascade map, drawing that cascade's lists through
//! `shadow.hlsl`'s bindless vertex stage. Group 0 binds the shadow block, group
//! 1 the object records and vertices the main pass binds, and the push group
//! which cascade a pass projects through and the camera planet tiles morph by.

use std::mem::offset_of;

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::mesh_payload::Vertex;
use concinnity_engine::gfx::render_types::{
    NUM_SHADOW_CASCADES, ShadowPassPush, StreamSlots, TileMorphView,
};
use concinnity_engine::render::depth::{DEPTH_CLEAR, DEPTH_WRITE_COMPARE};
use concinnity_engine::render::shadow::bias;

use super::bind::{Entry, bind, group, layout};
use super::indirect::draw_slots;
use super::scene_compare;

// The position, the only attribute the stage reads.
const POSITION: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];

/// The cascade map's format.
pub(super) const CASCADE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// The cascade map, the pipeline that draws into it and its bind groups.
pub(super) struct CascadeShadows {
    pipeline: wgpu::RenderPipeline,
    // The groups ahead of the push group: the shadow block, the scene, and
    // an empty one.
    groups: [wgpu::BindGroup; 3],
    cascades: Vec<Cascade>,
    pushes: wgpu::Buffer,
    stride: u64,
    sampled: wgpu::TextureView,
}

// One cascade's layer of the map and its push group.
struct Cascade {
    target: wgpu::TextureView,
    push: wgpu::BindGroup,
}

/// What the shadow pass binds of the scene.
pub(super) struct ShadowScene<'a> {
    /// The shadow block the main pass also reads.
    pub(super) uniforms: &'a wgpu::Buffer,
    /// The object records.
    pub(super) objects: &'a wgpu::Buffer,
    /// The vertices, read as floats by a planet tile's morph.
    pub(super) vertices: &'a wgpu::Buffer,
}

impl CascadeShadows {
    /// A map of square cascades `size` texels across, drawn by `vertex` over
    /// `scene`, each cascade's push block written through `queue` with its
    /// index.
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vertex: &wgpu::ShaderModule,
        size: u32,
        scene: &ShadowScene<'_>,
    ) -> Self {
        let layers = u32::saturating_from(NUM_SHADOW_CASCADES);
        let map = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cascade shadows"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: CASCADE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let sampled = map.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let stride = push_stride(device.limits().min_uniform_buffer_offset_alignment);
        let pushes = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cascade pushes"),
            size: stride * u64::from(layers),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vertex_stage = wgpu::ShaderStages::VERTEX;
        let uniform = wgpu::BufferBindingType::Uniform;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let (global_layout, global) = group(
            device,
            "shadow global",
            &[(0, vertex_stage, Entry::buffer(uniform, scene.uniforms))],
        );
        let (surface_layout, surfaces) = group(
            device,
            "shadow surfaces",
            &[
                (0, vertex_stage, Entry::buffer(read, scene.objects)),
                (3, vertex_stage, Entry::buffer(read, scene.vertices)),
            ],
        );
        let (empty_layout, empty) = group(device, "shadow empty", &[]);
        let push_entry = |cascade: u64| {
            [(
                0,
                vertex_stage,
                Entry::Buffer(
                    uniform,
                    wgpu::BufferBinding {
                        buffer: &pushes,
                        offset: cascade * stride,
                        size: wgpu::BufferSize::new(size_of::<ShadowPassPush>() as u64),
                    },
                ),
            )]
        };
        let push_layout = layout(device, "cascade push", &push_entry(0));
        for (cascade_idx, layer) in (0..layers).zip(0u64..) {
            let push = ShadowPassPush {
                cascade_idx,
                _pad: [0; 3],
                tile_morph: TileMorphView::default(),
            };
            queue.write_buffer(&pushes, layer * stride, bytemuck::bytes_of(&push));
        }
        let cascades = (0..layers)
            .map(|layer| Cascade {
                target: map.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("cascade"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                }),
                push: bind(
                    device,
                    "cascade push",
                    &push_layout,
                    &push_entry(u64::from(layer)),
                ),
            })
            .collect();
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
                format: CASCADE_FORMAT,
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
            groups: [global, surfaces, empty],
            cascades,
            pushes,
            stride,
            sampled,
        }
    }

    /// The map as the main pass samples it, every cascade a layer.
    pub(super) fn sampled(&self) -> &wgpu::TextureView {
        &self.sampled
    }

    /// Queue cascade `cascade`'s camera that planet tiles morph by.
    pub(super) fn write_tile_morph(
        &self,
        queue: &wgpu::Queue,
        cascade: usize,
        tile_morph: TileMorphView,
    ) {
        let at = cascade as u64 * self.stride + offset_of!(ShadowPassPush, tile_morph) as u64;
        queue.write_buffer(&self.pushes, at, bytemuck::bytes_of(&tile_morph));
    }

    /// Begin cascade `cascade`'s pass on `encoder`, clearing its layer, or
    /// `None` past the last cascade.
    pub(super) fn begin<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        cascade: usize,
    ) -> Option<wgpu::RenderPass<'e>> {
        let target = &self.cascades.get(cascade)?.target;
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

    /// Draw every slot of `slots` from cascade `cascade`'s `lists`, over
    /// `vertices` and `indices`, on `encoder`, a render pass or a bundle.
    pub(super) fn draw<'a>(
        &'a self,
        encoder: &mut impl wgpu::util::RenderEncoder<'a>,
        cascade: usize,
        geometry: (&'a wgpu::Buffer, &'a wgpu::Buffer),
        lists: &'a wgpu::Buffer,
        slots: StreamSlots,
    ) {
        let Some(cascade) = self.cascades.get(cascade) else {
            return;
        };
        let (vertices, indices) = geometry;
        encoder.set_pipeline(&self.pipeline);
        for (index, group) in (0u32..).zip(&self.groups) {
            encoder.set_bind_group(index, Some(group), &[]);
        }
        encoder.set_bind_group(
            concinnity_shader::PUSH_CONSTANT_GROUP,
            Some(&cascade.push),
            &[],
        );
        encoder.set_vertex_buffer(0, Some(vertices.slice(..)));
        encoder.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
        draw_slots(encoder, lists, slots);
    }
}

// The bytes between cascades' push blocks: the block, rounded up to the
// device's uniform offset alignment.
fn push_stride(alignment: u32) -> u64 {
    (size_of::<ShadowPassPush>() as u64).next_multiple_of(u64::from(alignment.max(1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_push_block_starts_on_the_alignment() {
        assert_eq!(push_stride(256), 256);
        assert_eq!(push_stride(16), 48);
        assert_eq!(push_stride(0), 48);
    }
}
