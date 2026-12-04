//! The main pass on WebGPU: the bindless surface program over the cull's
//! lists, shading into the HDR scene target and writing its own depth. Its
//! bindings follow `main_resources.hlsl`'s default branch: group 0 the view,
//! the lights and what the lighting reads, group 1 the object records, the
//! vertices and the texture classes. A sampled texture is visible to the
//! fragment stage alone and a buffer only to the stages that read it, which
//! keeps the fragment stage within the default limits of 8 storage buffers
//! and 16 sampled textures.

use concinnity_engine::gfx::mesh_payload::Vertex;
use concinnity_engine::gfx::render_types::StreamSlots;
use concinnity_engine::render::depth::DEPTH_WRITE_COMPARE;

use super::bind::{Entry, group};
use super::environment::Environment;
use super::fallbacks::FallbackBindings;
use super::indirect::draw_slots;
use super::lights::LightTables;
use super::scene_compare;
use crate::webgpu::texture_pool::TexturePool;

/// The depth format the scene draws with.
pub(super) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

// Each `Vertex` attribute by shader location: position, normal, tangent,
// color, then texture coordinates.
const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x3,
    1 => Float32x3,
    2 => Float32x3,
    3 => Float32x3,
    4 => Float32x2,
];

/// The pass's uniform blocks, written each frame.
pub(super) struct MainBlocks<'a> {
    pub(super) view: &'a wgpu::Buffer,
    pub(super) lights: &'a wgpu::Buffer,
    pub(super) shadow: &'a wgpu::Buffer,
    pub(super) cluster: &'a wgpu::Buffer,
}

/// What the scene hands the pass: group 1's records, vertices and textures,
/// and the lights, their cluster lists, the shadow maps and the environment
/// group 0 reads.
pub(super) struct MainScene<'a> {
    pub(super) objects: &'a wgpu::Buffer,
    pub(super) vertices: &'a wgpu::Buffer,
    pub(super) pool: &'a TexturePool,
    pub(super) lights: &'a LightTables,
    pub(super) cascades: &'a wgpu::TextureView,
    pub(super) spots: &'a wgpu::TextureView,
    pub(super) clusters: &'a wgpu::Buffer,
    pub(super) environment: &'a Environment,
}

/// The main pass's pipeline and bind groups.
pub(super) struct MainPass {
    pipeline: wgpu::RenderPipeline,
    global: wgpu::BindGroup,
    surfaces: wgpu::BindGroup,
}

/// The programs the main pass draws with.
pub(super) struct MainPrograms<'a> {
    pub(super) vertex: &'a wgpu::ShaderModule,
    pub(super) fragment: &'a wgpu::ShaderModule,
}

impl MainPass {
    /// The pass drawing into `format` with `programs`, binding `blocks`,
    /// `scene` and `fallbacks`.
    pub(super) fn new(
        device: &wgpu::Device,
        programs: &MainPrograms<'_>,
        format: wgpu::TextureFormat,
        blocks: &MainBlocks<'_>,
        scene: &MainScene<'_>,
        fallbacks: &FallbackBindings,
    ) -> Self {
        use Entry::{Sampler, Texture};
        use wgpu::ShaderStages as S;
        use wgpu::TextureViewDimension as D;
        let fragment = S::FRAGMENT;
        let both = S::VERTEX_FRAGMENT;
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let depth = wgpu::TextureSampleType::Depth;
        let uniform = wgpu::BufferBindingType::Uniform;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let filtering = wgpu::SamplerBindingType::Filtering;
        let global_entries = [
            (0, both, Entry::buffer(uniform, blocks.view)),
            (1, fragment, Entry::buffer(uniform, blocks.lights)),
            (2, fragment, Entry::buffer(uniform, blocks.shadow)),
            (3, fragment, Texture(depth, D::D2Array, scene.cascades)),
            (
                4,
                fragment,
                Texture(float, D::Cube, scene.environment.irradiance()),
            ),
            (
                5,
                fragment,
                Texture(float, D::Cube, scene.environment.prefilter()),
            ),
            (6, fragment, Texture(float, D::D2, &fallbacks.white)),
            (7, fragment, Entry::buffer(uniform, &fallbacks.probe_set)),
            (
                8,
                fragment,
                Texture(float, D::CubeArray, &fallbacks.probe_cubes),
            ),
            (9, fragment, Entry::buffer(read, &scene.lights.local)),
            (10, fragment, Entry::buffer(uniform, blocks.cluster)),
            (11, fragment, Entry::buffer(read, scene.clusters)),
            (12, fragment, Texture(depth, D::D2Array, scene.spots)),
            (13, fragment, Entry::buffer(read, &scene.lights.spot)),
            (14, fragment, Entry::buffer(read, &scene.lights.area)),
            (
                15,
                fragment,
                Texture(float, D::D2, &scene.lights.ltc_matrix),
            ),
            (
                16,
                fragment,
                Texture(float, D::D2, &scene.lights.ltc_magnitude),
            ),
            (17, fragment, Entry::buffer(read, &fallbacks.storage)),
            (
                18,
                fragment,
                Sampler(
                    wgpu::SamplerBindingType::Comparison,
                    &fallbacks.shadow_sampler,
                ),
            ),
            (
                19,
                fragment,
                Sampler(filtering, scene.environment.sampler()),
            ),
            (20, fragment, Sampler(filtering, &fallbacks.linear_sampler)),
            (23, fragment, Texture(float, D::D2, &fallbacks.white)),
            (24, fragment, Texture(depth, D::D2, &fallbacks.depth)),
        ];
        let mut surface_entries = vec![
            (0, both, Entry::buffer(read, scene.objects)),
            (1, fragment, Entry::buffer(read, &scene.pool.layers)),
            (3, S::VERTEX, Entry::buffer(read, scene.vertices)),
        ];
        for (binding, class) in (4..).zip(&scene.pool.classes) {
            surface_entries.push((binding, fragment, Texture(float, D::D2Array, class)));
        }
        let (global_layout, global) = group(device, "main global", &global_entries);
        let (surface_layout, surfaces) = group(device, "main surfaces", &surface_entries);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("main"),
            bind_group_layouts: &[Some(&global_layout), Some(&surface_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("main"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: programs.vertex,
                entry_point: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRIBUTES,
                })],
            },
            // No back-face culling, as on the native backends, so meshes with
            // mixed winding render from both sides.
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(scene_compare(DEPTH_WRITE_COMPARE)),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: programs.fragment,
                entry_point: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            global,
            surfaces,
        }
    }

    /// Draw every slot of `slots` from `lists`, over `vertices` and `indices`,
    /// on `encoder`, a render pass or a bundle.
    pub(super) fn draw<'a>(
        &'a self,
        encoder: &mut impl wgpu::util::RenderEncoder<'a>,
        geometry: (&'a wgpu::Buffer, &'a wgpu::Buffer),
        lists: &'a wgpu::Buffer,
        slots: StreamSlots,
    ) {
        let (vertices, indices) = geometry;
        encoder.set_pipeline(&self.pipeline);
        encoder.set_bind_group(0, Some(&self.global), &[]);
        encoder.set_bind_group(1, Some(&self.surfaces), &[]);
        encoder.set_vertex_buffer(0, Some(vertices.slice(..)));
        encoder.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
        draw_slots(encoder, lists, slots);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    // Each attribute reads its `Vertex` field, within the stride.
    #[test]
    fn the_vertex_attributes_follow_the_vertex() {
        let offsets: Vec<u64> = VERTEX_ATTRIBUTES.iter().map(|a| a.offset).collect();
        let fields = [
            offset_of!(Vertex, pos),
            offset_of!(Vertex, normal),
            offset_of!(Vertex, tangent),
            offset_of!(Vertex, color),
            offset_of!(Vertex, uv),
        ]
        .map(|offset| offset as u64);
        assert_eq!(offsets, fields);
        let last = VERTEX_ATTRIBUTES[4];
        assert_eq!(last.offset + last.format.size(), size_of::<Vertex>() as u64);
    }
}
