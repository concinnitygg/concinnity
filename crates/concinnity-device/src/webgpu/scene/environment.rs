//! The world's environment map on WebGPU: its irradiance and prefiltered cubes,
//! which the main pass lights surfaces by, and the sky pass that draws it
//! behind the scene (`sky.hlsl`'s default branch). The map's faces come as
//! 32-bit floats, which a browser filters only behind a feature, so they go up
//! as half floats, clamped to the largest finite one. Without a map both cubes
//! are a dim gray, as on the native backends.

use concinnity_core::math::{f16_bits, saturating_u32};
use concinnity_engine::bake::environment_map;
use concinnity_engine::gfx::view_modes::ViewMode;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::depth::DEPTH_INCLUSIVE_COMPARE;
use concinnity_engine::render::environment::sky;

use super::bind::{Entry, group};
use super::main_pass::DEPTH_FORMAT;
use super::scene_compare;

// The cubes' format: a filterable float format every device samples.
const CUBE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

// The cubes without a map: a dim gray, the native backends' fallback.
const FALLBACK: [f32; 4] = [0.05, 0.05, 0.05, 1.0];

// The largest finite half float, past which a texel would turn infinite and
// filter to NaN.
const HALF_MAX: f32 = 65504.0;

/// The environment's cubes and the sampler that reads them, and the sky pass
/// where the world draws the map behind the scene.
pub(super) struct Environment {
    irradiance: wgpu::TextureView,
    prefilter: wgpu::TextureView,
    prefilter_mips: u32,
    sampler: wgpu::Sampler,
    background: bool,
    sky: Option<SkyPass>,
}

// The sky's pipeline and its view, cube and sampler group.
struct SkyPass {
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
}

/// What the sky pass is drawn with.
pub(super) struct SkyInit<'a> {
    /// The fullscreen triangle at the far plane.
    pub(super) vertex: &'a wgpu::ShaderModule,
    /// The map's sharpest mip along each pixel's ray.
    pub(super) fragment: &'a wgpu::ShaderModule,
    /// The view block the main pass reads.
    pub(super) view: &'a wgpu::Buffer,
    /// The scene target's format.
    pub(super) format: wgpu::TextureFormat,
}

impl Environment {
    /// The cubes of the `EnvironmentMap` payload `map`, or the fallback
    /// without one, and the sky pass where `background` asks for it and a map
    /// is loaded.
    ///
    /// # Errors
    ///
    /// Returns an error if `map` is not an environment-map payload.
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        map: Option<&[u8]>,
        background: bool,
        sky: &SkyInit<'_>,
    ) -> RenderResult<Self> {
        let (irradiance, prefilter, prefilter_mips) = if let Some(bytes) = map {
            let view = environment_map::read_for_upload(bytes)?;
            (
                cube(
                    device,
                    queue,
                    view.irradiance_face,
                    &[view.irradiance_bytes],
                ),
                cube(
                    device,
                    queue,
                    view.prefilter_face,
                    &view.prefilter_mip_bytes,
                ),
                saturating_u32(view.prefilter_mip_bytes.len()),
            )
        } else {
            let texel: Vec<u8> = bytemuck::cast_slice(&FALLBACK.repeat(6)).to_vec();
            (
                cube(device, queue, 1, &[&texel]),
                cube(device, queue, 1, &[&texel]),
                0,
            )
        };
        let clamp = wgpu::AddressMode::ClampToEdge;
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cube"),
            address_mode_u: clamp,
            address_mode_v: clamp,
            address_mode_w: clamp,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let sky = (prefilter_mips > 0 && background)
            .then(|| SkyPass::new(device, sky, &prefilter, &sampler));
        Ok(Self {
            irradiance,
            prefilter,
            prefilter_mips,
            sampler,
            background,
            sky,
        })
    }

    /// The irradiance cube the main pass reads diffuse light from.
    pub(super) fn irradiance(&self) -> &wgpu::TextureView {
        &self.irradiance
    }

    /// The prefiltered cube the main pass reads reflections from.
    pub(super) fn prefilter(&self) -> &wgpu::TextureView {
        &self.prefilter
    }

    /// The sampler the cubes are read through.
    pub(super) fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// The prefiltered cube's mips; 0 without a map.
    pub(super) fn prefilter_mips(&self) -> u32 {
        self.prefilter_mips
    }

    /// The view block's irradiance lane: whether the irradiance cube holds
    /// the environment's diffuse light.
    pub(super) fn irradiance_lane(&self) -> f32 {
        sky::irradiance_lane(self.prefilter_mips > 0, false)
    }

    /// Draw the sky behind what `pass` drew, where the world shows the map and
    /// a view in `mode` draws it.
    pub(super) fn draw_sky(&self, pass: &mut wgpu::RenderPass<'_>, mode: ViewMode) {
        if !sky::draws_sky(self.prefilter_mips > 0, self.background, mode) {
            return;
        }
        let Some(sky) = &self.sky else {
            return;
        };
        pass.set_pipeline(&sky.pipeline);
        pass.set_bind_group(0, &sky.group, &[]);
        pass.draw(0..3, 0..1);
    }
}

impl SkyPass {
    // The sky drawn by `init`'s programs from `prefilter`, read through
    // `sampler`.
    fn new(
        device: &wgpu::Device,
        init: &SkyInit<'_>,
        prefilter: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> Self {
        use wgpu::ShaderStages as S;
        let (layout, group) = group(
            device,
            "sky",
            &[
                (
                    0,
                    S::VERTEX_FRAGMENT,
                    Entry::buffer(wgpu::BufferBindingType::Uniform, init.view),
                ),
                (
                    1,
                    S::FRAGMENT,
                    Entry::Texture(
                        wgpu::TextureSampleType::Float { filterable: true },
                        wgpu::TextureViewDimension::Cube,
                        prefilter,
                    ),
                ),
                (
                    2,
                    S::FRAGMENT,
                    Entry::Sampler(wgpu::SamplerBindingType::Filtering, sampler),
                ),
            ],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        // At the far plane, tested inclusively without writing, so it lands
        // exactly where no surface did.
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: init.vertex,
                entry_point: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(scene_compare(DEPTH_INCLUSIVE_COMPARE)),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: init.fragment,
                entry_point: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(init.format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline, group }
    }
}

// A cube `face` texels across with one mip per entry of `mips`, each the six
// faces of 32-bit float RGBA texels, uploaded as half floats.
fn cube(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    face: u32,
    mips: &[&[u8]],
) -> wgpu::TextureView {
    let levels = saturating_u32(mips.len()).max(1);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("environment"),
        size: wgpu::Extent3d {
            width: face,
            height: face,
            depth_or_array_layers: 6,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: CUBE_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::Cube),
    });
    for (level, bytes) in (0..levels).zip(mips) {
        let edge = (face >> level).max(1);
        let halves = half_floats(bytes);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&halves),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(edge * 8),
                rows_per_image: Some(edge),
            },
            wgpu::Extent3d {
                width: edge,
                height: edge,
                depth_or_array_layers: 6,
            },
        );
    }
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    })
}

// The 32-bit float texels in `bytes` as half floats, each kept finite.
fn half_floats(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&texel| f16_bits(f32::from_le_bytes(texel).clamp(-HALF_MAX, HALF_MAX)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_faces_go_up_as_half_floats() {
        let bytes: Vec<u8> = [1.0f32, -2.0, 0.5]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(half_floats(&bytes), [0x3C00, 0xC000, 0x3800]);
    }

    // A texel past the half range stays the largest finite half, so the
    // cube never filters an infinity into NaN.
    #[test]
    fn a_texel_past_the_half_range_stays_finite() {
        let bytes: Vec<u8> = [1.0e6f32, f32::INFINITY, -1.0e6]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(half_floats(&bytes), [0x7BFF, 0x7BFF, 0xFBFF]);
    }
}
