//! The composite pass: tonemap the scene target onto the output, with the
//! inputs a frame without them (bloom, the color grade, the G-buffer channels)
//! bound to neutral stand-ins.
//!
//! The bindings follow `composite.hlsl`: the eight textures in group 0 at 0..7
//! and their samplers at 8..15, the parameters as a uniform buffer in the push
//! group.

use concinnity_engine::gfx::render_types::CompositeParams;
use concinnity_engine::render::output::color_lut::{IDENTITY_LUT, IDENTITY_LUT_SIZE};
use concinnity_engine::render::shader::programs::shared;

use super::programs::Programs;
use super::texture;
use super::uniform::{self, Uniform};

// The composite's texture inputs, by binding: the scene, then bloom, the color
// grade, and the five G-buffer channels the channel views read.
const TEXTURES: u32 = 8;
const SCENE_BINDING: u32 = 0;
const LUT_BINDING: u32 = 2;

/// The composite pipeline and what it binds.
pub(super) struct CompositePass {
    pipeline: wgpu::RenderPipeline,
    inputs_layout: wgpu::BindGroupLayout,
    inputs: wgpu::BindGroup,
    params: Uniform<CompositeParams>,
    sampler: wgpu::Sampler,
    black: wgpu::TextureView,
    lut: wgpu::TextureView,
}

impl CompositePass {
    /// The pass writing `format`, reading `scene`.
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        programs: &Programs,
        format: wgpu::TextureFormat,
        scene: &wgpu::TextureView,
    ) -> Self {
        let inputs_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite inputs"),
            entries: &inputs_layout_entries(),
        });
        let params = Uniform::new(device, "composite params", wgpu::ShaderStages::FRAGMENT);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("composite"),
            bind_group_layouts: &uniform::with_push([&inputs_layout], params.layout()),
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("composite"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &programs.fullscreen_vert,
                entry_point: Some(shared::FULLSCREEN_VERT.entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &programs.composite_frag,
                entry_point: Some(shared::COMPOSITE_FRAG.entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = texture::linear_sampler(device, "composite");
        let black = texture::rgba8(
            device,
            queue,
            "composite black",
            wgpu::TextureDimension::D2,
            wgpu::Extent3d::default(),
            &[0, 0, 0, 255],
        );
        let lut = texture::rgba8(
            device,
            queue,
            "identity color grade",
            wgpu::TextureDimension::D3,
            wgpu::Extent3d {
                width: IDENTITY_LUT_SIZE,
                height: IDENTITY_LUT_SIZE,
                depth_or_array_layers: IDENTITY_LUT_SIZE,
            },
            &IDENTITY_LUT,
        );
        let inputs = inputs_group(device, &inputs_layout, &sampler, scene, &black, &lut);
        Self {
            pipeline,
            inputs_layout,
            inputs,
            params,
            sampler,
            black,
            lut,
        }
    }

    /// Read `scene` from now on, after the scene target was rebuilt.
    pub(super) fn set_scene(&mut self, device: &wgpu::Device, scene: &wgpu::TextureView) {
        self.inputs = inputs_group(
            device,
            &self.inputs_layout,
            &self.sampler,
            scene,
            &self.black,
            &self.lut,
        );
    }

    /// Take `params` for the next draw, writing them only when they changed.
    pub(super) fn prepare(&mut self, queue: &wgpu::Queue, params: &CompositeParams) {
        self.params.write(queue, params);
    }

    /// Tonemap the scene over the whole of `pass`'s target.
    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.inputs, &[]);
        pass.set_bind_group(uniform::PUSH_GROUP, self.params.group(), &[]);
        // A fullscreen triangle: three vertices, no vertex buffer.
        pass.draw(0..3, 0..1);
    }
}

// Every texture filterable float, the color grade a 3D one, then a filtering
// sampler for each.
fn inputs_layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let textures = (0..TEXTURES).map(|binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: if binding == LUT_BINDING {
                wgpu::TextureViewDimension::D3
            } else {
                wgpu::TextureViewDimension::D2
            },
            multisampled: false,
        },
        count: None,
    });
    let samplers = (0..TEXTURES).map(|binding| wgpu::BindGroupLayoutEntry {
        binding: TEXTURES + binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    });
    textures.chain(samplers).collect()
}

fn inputs_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    scene: &wgpu::TextureView,
    black: &wgpu::TextureView,
    lut: &wgpu::TextureView,
) -> wgpu::BindGroup {
    let view = |binding| match binding {
        SCENE_BINDING => scene,
        LUT_BINDING => lut,
        _ => black,
    };
    let entries: Vec<_> = (0..TEXTURES)
        .map(|binding| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view(binding)),
        })
        .chain((0..TEXTURES).map(|binding| wgpu::BindGroupEntry {
            binding: TEXTURES + binding,
            resource: wgpu::BindingResource::Sampler(sampler),
        }))
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("composite inputs"),
        layout,
        entries: &entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Each texture binding has its sampler `TEXTURES` bindings on, and only the
    // color grade is a volume.
    #[test]
    fn every_texture_has_its_sampler_a_texture_count_on() {
        let entries = inputs_layout_entries();
        let (textures, samplers) = entries.split_at(TEXTURES as usize);
        assert_eq!(samplers.len(), textures.len());
        for entry in textures {
            let wgpu::BindingType::Texture { view_dimension, .. } = entry.ty else {
                panic!("binding {} is a texture", entry.binding);
            };
            let volume = view_dimension == wgpu::TextureViewDimension::D3;
            assert_eq!(volume, entry.binding == LUT_BINDING, "{}", entry.binding);
        }
        for (binding, entry) in (TEXTURES..).zip(samplers) {
            assert_eq!(entry.binding, binding);
            assert!(matches!(entry.ty, wgpu::BindingType::Sampler(_)));
        }
    }
}
