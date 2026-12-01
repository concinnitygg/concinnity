//! The text and UI overlay, drawn over the composited image: the glyph and
//! sprite atlases, the frame's geometry in one buffer, and each call drawn from
//! its range of it under its own scissor.
//!
//! The bindings follow `text.hlsl`: the atlas and its sampler in group 0 at 0
//! and 1, the overlay size as a uniform buffer in the push group.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::render_types::{TextDrawCall, TextUniforms, TextVertex};
use concinnity_engine::render::buffers::align_up;
use concinnity_engine::render::fullscreen::{self, TextBindCache, TextRange};
use concinnity_engine::render::shader::programs::shared;

use super::programs::Programs;
use super::texture;
use super::uniform::{self, Uniform};

// Where each call's blocks start in the geometry buffer: the alignment a
// vertex buffer offset and a write into a buffer both need.
const GEOMETRY_ALIGN: u64 = 4;

// The smallest geometry buffer made, so a HUD's first frames do not regrow it.
const MIN_GEOMETRY_BYTES: u64 = 16 * 1024;

const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    0 => Float32x2,
    1 => Float32x2,
    2 => Float32x3,
    3 => Float32,
];

/// The overlay's pipeline, its atlases, and the frame's geometry.
pub(super) struct TextPass {
    // `None` without an atlas, which leaves the overlay nothing to draw with.
    pipeline: Option<wgpu::RenderPipeline>,
    // One bind group per atlas, by the index a call's `atlas_slot` names.
    atlases: Vec<wgpu::BindGroup>,
    uniforms: Uniform<TextUniforms>,
    // Every call's vertices and indices, grown when a frame outgrows it.
    geometry: Option<wgpu::Buffer>,
    // The frame's geometry as written, and each call's range of it. Kept
    // across frames so a steady frame allocates nothing.
    staged: Vec<u8>,
    ranges: Vec<TextRange>,
}

impl TextPass {
    /// The pass writing `format`, sampling `atlases`: each atlas's width,
    /// height and RGBA8 texels.
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        programs: &Programs,
        format: wgpu::TextureFormat,
        atlases: &[(u32, u32, Vec<u8>)],
    ) -> Self {
        let atlas_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("text atlas"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let uniforms = Uniform::new(device, "text uniforms", wgpu::ShaderStages::VERTEX);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("text"),
            bind_group_layouts: &uniform::with_push([&atlas_layout], uniforms.layout()),
            immediate_size: 0,
        });
        let pipeline = (!atlases.is_empty()).then(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("text"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &programs.text_vert,
                    entry_point: Some(shared::TEXT_VERT.entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<TextVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &VERTEX_ATTRIBUTES,
                    })],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &programs.text_frag,
                    entry_point: Some(shared::TEXT_FRAG.entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        let sampler = texture::linear_sampler(device, "text atlas");
        let max_side = device.limits().max_texture_dimension_2d;
        let atlases = atlases
            .iter()
            .map(|(width, height, texels)| {
                // An atlas whose texels do not fill it draws blank, keeping
                // every later atlas at the index calls name it by.
                let (width, height, texels) =
                    if texture::holds_rgba8(*width, *height, texels.len(), max_side) {
                        (*width, *height, texels.as_slice())
                    } else {
                        tracing::warn!(
                            "WebGPU: a {width}x{height} text atlas with {} bytes is short or past the device's {max_side}-texel limit; it draws blank",
                            texels.len()
                        );
                        (1, 1, [0; 4].as_slice())
                    };
                let view = texture::rgba8(
                    device,
                    queue,
                    "text atlas",
                    wgpu::TextureDimension::D2,
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    texels,
                );
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("text atlas"),
                    layout: &atlas_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                    ],
                })
            })
            .collect();
        Self {
            pipeline,
            atlases,
            uniforms,
            geometry: None,
            staged: Vec::new(),
            ranges: Vec::new(),
        }
    }

    /// Write the overlay size `logical` and every call's geometry for the next
    /// pass, growing the geometry buffer when the frame outgrew it.
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        calls: &[TextDrawCall],
        logical: (f32, f32),
    ) {
        self.uniforms.write(
            queue,
            &TextUniforms {
                win_width: logical.0,
                win_height: logical.1,
                _pad: [0.0; 2],
            },
        );

        if self.atlases.is_empty() {
            // `begin` draws nothing without an atlas.
            return;
        }
        let used = fullscreen::plan_text_upload(calls, GEOMETRY_ALIGN, &mut self.ranges);
        if used == 0 {
            return;
        }
        stage(calls, &self.ranges, used, &mut self.staged);
        let needed = self.staged.len() as u64;
        let have = self.geometry.as_ref().map_or(0, wgpu::Buffer::size);
        if needed > have {
            self.geometry = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("text geometry"),
                size: needed.next_power_of_two().max(MIN_GEOMETRY_BYTES),
                usage: wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::INDEX
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(geometry) = &self.geometry {
            queue.write_buffer(geometry, 0, &self.staged);
        }
    }

    /// Bind the overlay's pipeline and size in `pass`, or `false` when there
    /// is nothing to draw text with.
    pub(super) fn begin(&self, pass: &mut wgpu::RenderPass<'_>) -> bool {
        let Some(pipeline) = &self.pipeline else {
            return false;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(uniform::PUSH_GROUP, self.uniforms.group(), &[]);
        true
    }

    /// Draw `call`, the frame's call at `idx`, in `pass` onto `target`,
    /// binding only what `cache` says changed. A call's clip rectangle scales
    /// from the overlay's units to the target's pixels.
    pub(super) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        idx: usize,
        call: &TextDrawCall,
        target: Target,
        cache: &mut TextBindCache,
    ) {
        let Some(binds) =
            fullscreen::text_call_binds(call, target.logical, target.attach, self.atlases.len())
        else {
            return;
        };
        let (Some(geometry), Some(range), Some(atlas)) = (
            &self.geometry,
            self.ranges.get(idx),
            self.atlases.get(binds.atlas),
        ) else {
            return;
        };
        if cache.scissor_changed(binds.scissor) {
            let (x, y, width, height) = binds.scissor;
            pass.set_scissor_rect(
                u32::saturating_from(x),
                u32::saturating_from(y),
                width,
                height,
            );
        }
        if cache.atlas_changed(binds.atlas) {
            pass.set_bind_group(0, atlas, &[]);
        }
        let vertex_end = range.vertex_offset + size_of_val(call.vertices.as_slice());
        let index_end = range.index_offset + size_of_val(call.indices.as_slice());
        pass.set_vertex_buffer(
            0,
            geometry.slice(range.vertex_offset as u64..vertex_end as u64),
        );
        pass.set_index_buffer(
            geometry.slice(range.index_offset as u64..index_end as u64),
            wgpu::IndexFormat::Uint16,
        );
        pass.draw_indexed(0..u32::saturating_from(call.indices.len()), 0, 0..1);
    }
}

/// The overlay's size in its logical units and the target's in pixels.
#[derive(Clone, Copy)]
pub(super) struct Target {
    pub(super) logical: (f32, f32),
    pub(super) attach: (u32, u32),
}

// Copy every call's vertices and indices to its range in `staged`, which ends
// up `used` bytes long rounded up to the alignment a buffer write needs.
fn stage(calls: &[TextDrawCall], ranges: &[TextRange], used: usize, staged: &mut Vec<u8>) {
    let aligned = usize::saturating_from(align_up(used as u64, GEOMETRY_ALIGN));
    staged.clear();
    staged.resize(aligned, 0);
    debug_assert_eq!(ranges.len(), calls.len(), "one range per call");
    for (call, range) in calls.iter().zip(ranges) {
        let vertices: &[u8] = bytemuck::cast_slice(&call.vertices);
        let indices: &[u8] = bytemuck::cast_slice(&call.indices);
        staged[range.vertex_offset..range.vertex_offset + vertices.len()].copy_from_slice(vertices);
        staged[range.index_offset..range.index_offset + indices.len()].copy_from_slice(indices);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(vertices: usize, indices: usize) -> TextDrawCall {
        TextDrawCall {
            vertices: vec![
                TextVertex {
                    pos: [1.0, 2.0],
                    uv: [0.5; 2],
                    color: [1.0; 3],
                    mode: 0.0,
                };
                vertices
            ],
            indices: (0..indices).map(u16::saturating_from).collect(),
            atlas_slot: 0,
            clip_rect: None,
            layer: 0,
            rank: 0,
        }
    }

    // Each call's blocks land where its range says, and the whole is padded
    // to a length a buffer write takes.
    #[test]
    fn staging_writes_every_block_at_its_range() {
        let calls = [call(4, 6), call(0, 0), call(4, 3)];
        let mut ranges = Vec::new();
        let used = fullscreen::plan_text_upload(&calls, GEOMETRY_ALIGN, &mut ranges);
        let mut staged = Vec::new();
        stage(&calls, &ranges, used, &mut staged);
        assert_eq!(staged.len() % 4, 0);
        assert!(staged.len() >= used);
        for (call, range) in calls.iter().zip(&ranges) {
            let vertices: &[u8] = bytemuck::cast_slice(&call.vertices);
            let indices: &[u8] = bytemuck::cast_slice(&call.indices);
            assert_eq!(
                &staged[range.vertex_offset..range.vertex_offset + vertices.len()],
                vertices
            );
            assert_eq!(
                &staged[range.index_offset..range.index_offset + indices.len()],
                indices
            );
            assert_eq!(range.vertex_offset % 4, 0);
        }
    }

    // The attribute layout the pipeline reads matches the Rust vertex.
    #[test]
    fn the_vertex_attributes_follow_the_text_vertex() {
        let offsets: Vec<u64> = VERTEX_ATTRIBUTES.iter().map(|a| a.offset).collect();
        assert_eq!(
            offsets,
            [
                std::mem::offset_of!(TextVertex, pos) as u64,
                std::mem::offset_of!(TextVertex, uv) as u64,
                std::mem::offset_of!(TextVertex, color) as u64,
                std::mem::offset_of!(TextVertex, mode) as u64,
            ]
        );
        let locations: Vec<u32> = VERTEX_ATTRIBUTES
            .iter()
            .map(|a| a.shader_location)
            .collect();
        assert_eq!(locations, [0, 1, 2, 3]);
    }
}
