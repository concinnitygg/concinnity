//! What the main pass binds for the features this backend has not built:
//! shadow maps, probe cubes, the clustered light lists, the environment cubes,
//! the screen-space indirect light and the cloud shadow. Each reads as the
//! feature being off, as the native backends' fallbacks do: no shadow, no probe
//! and no environment, white indirect light and cloud shadow.

use concinnity_engine::render::depth::DEPTH_INCLUSIVE_COMPARE;
use concinnity_engine::render::uniforms::probe::ProbeSet;

use super::scene_compare;

// Bytes of the storage fallback, past any one record the cluster lists and
// probes hold.
const STORAGE_BYTES: u64 = 4096;

/// The fallbacks and the samplers the main pass binds.
pub(super) struct FallbackBindings {
    pub(super) depth_array: wgpu::TextureView,
    pub(super) depth: wgpu::TextureView,
    pub(super) empty_cube: wgpu::TextureView,
    pub(super) probe_cubes: wgpu::TextureView,
    pub(super) white: wgpu::TextureView,
    pub(super) storage: wgpu::Buffer,
    pub(super) probe_set: wgpu::Buffer,
    pub(super) shadow_sampler: wgpu::Sampler,
    pub(super) cube_sampler: wgpu::Sampler,
    pub(super) linear_sampler: wgpu::Sampler,
}

impl FallbackBindings {
    /// The fallbacks, uploaded through `queue`.
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let depth = |dimension| {
            single_texel(
                device,
                wgpu::TextureFormat::Depth32Float,
                1,
                wgpu::TextureUsages::TEXTURE_BINDING,
            )
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(dimension),
                ..Default::default()
            })
        };
        let color = |layers, texel: [u8; 4], dimension| {
            let texture = single_texel(
                device,
                wgpu::TextureFormat::Rgba8Unorm,
                layers,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            );
            let texels = texel.repeat(layers as usize);
            queue.write_texture(
                texture.as_image_copy(),
                &texels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                texture.size(),
            );
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(dimension),
                ..Default::default()
            })
        };
        let storage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fallback storage"),
            size: STORAGE_BYTES,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let probe_set = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe set"),
            size: size_of::<ProbeSet>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&probe_set, 0, bytemuck::bytes_of(&ProbeSet::EMPTY));
        let clamp = wgpu::AddressMode::ClampToEdge;
        Self {
            depth_array: depth(wgpu::TextureViewDimension::D2Array),
            depth: depth(wgpu::TextureViewDimension::D2),
            empty_cube: color(6, [0; 4], wgpu::TextureViewDimension::Cube),
            probe_cubes: color(6, [0; 4], wgpu::TextureViewDimension::CubeArray),
            white: color(1, [255; 4], wgpu::TextureViewDimension::D2),
            storage,
            probe_set,
            shadow_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("shadow"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                compare: Some(scene_compare(DEPTH_INCLUSIVE_COMPARE)),
                ..Default::default()
            }),
            cube_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("cube"),
                address_mode_u: clamp,
                address_mode_v: clamp,
                address_mode_w: clamp,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            linear_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("surface"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                address_mode_w: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
        }
    }
}

// A one-texel texture of `layers` layers.
fn single_texel(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    layers: u32,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fallback"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}
