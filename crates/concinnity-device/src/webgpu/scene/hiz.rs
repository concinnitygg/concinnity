//! The Hi-Z pyramid on WebGPU: after the main pass, the scene depth reduced to
//! the farthest depth in each texel of a 32-bit float mip chain, a mip at a time
//! (`hiz_build.hlsl`'s init and downsample kernels; the single-pass builds bind
//! more storage textures than a browser allows a stage). The next frame's cull
//! projects each record's bounds through this frame's view and leaves out what
//! lies behind the pyramid.

use concinnity_engine::render::hiz::spd::full_mip_count;
use concinnity_engine::render::shader::programs::abi::hiz::{DOWNSAMPLE_GROUP, INIT_GROUP};
use concinnity_engine::render::uniforms::HizParams;

use super::bind::{Entry, bind, group, layout_of};
use super::shadow_pass::uniform_stride;

// The pyramid's format.
const PYRAMID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

// How the kernels declare each mip they read or write.
const MIP_ACCESS: wgpu::StorageTextureAccess = wgpu::StorageTextureAccess::ReadWrite;

/// The two kernels and the layouts their dispatches bind.
pub(super) struct HizKernels {
    init: wgpu::ComputePipeline,
    downsample: wgpu::ComputePipeline,
    init_layout: wgpu::BindGroupLayout,
    downsample_layout: wgpu::BindGroupLayout,
    params_layout: wgpu::BindGroupLayout,
    empty: wgpu::BindGroup,
}

/// A pyramid over one depth target: its mips, and each dispatch's groups.
pub(super) struct Pyramid {
    full: wgpu::TextureView,
    size: [u32; 2],
    mip_count: u32,
    dispatches: Vec<Dispatch>,
}

// One dispatch: its own group, its parameters' group, and the texels it
// writes.
struct Dispatch {
    group: wgpu::BindGroup,
    params: wgpu::BindGroup,
    size: [u32; 2],
}

impl HizKernels {
    /// The kernels `modules` declares: the init over the depth, then the
    /// downsample.
    pub(super) fn new(
        device: &wgpu::Device,
        modules: (&wgpu::ShaderModule, &wgpu::ShaderModule),
    ) -> Self {
        let (init_module, downsample_module) = modules;
        let compute = wgpu::ShaderStages::COMPUTE;
        let mip = |binding| {
            (
                binding,
                compute,
                wgpu::BindingType::StorageTexture {
                    access: MIP_ACCESS,
                    format: PYRAMID_FORMAT,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
            )
        };
        let depth = (
            0,
            compute,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
        );
        let init_layout = layout_of(device, "hiz init", &[depth, mip(1)]);
        let downsample_layout = layout_of(device, "hiz downsample", &[mip(0), mip(1)]);
        let params_layout = layout_of(
            device,
            "hiz params",
            &[(
                0,
                compute,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<HizParams>() as u64),
                },
            )],
        );
        let (empty_layout, empty) = group(device, "hiz empty", &[]);
        let pipeline = |module: &wgpu::ShaderModule, own: &wgpu::BindGroupLayout, label| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[
                    Some(own),
                    Some(&empty_layout),
                    Some(&empty_layout),
                    Some(&params_layout),
                ],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module,
                entry_point: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        Self {
            init: pipeline(init_module, &init_layout, "hiz init"),
            downsample: pipeline(downsample_module, &downsample_layout, "hiz downsample"),
            init_layout,
            downsample_layout,
            params_layout,
            empty,
        }
    }

    /// Record the pyramid's build from its depth on `encoder`.
    pub(super) fn encode(&self, encoder: &mut wgpu::CommandEncoder, pyramid: &Pyramid) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hiz"),
            timestamp_writes: None,
        });
        for (index, dispatch) in pyramid.dispatches.iter().enumerate() {
            let (pipeline, group) = if index == 0 {
                (&self.init, INIT_GROUP)
            } else {
                (&self.downsample, DOWNSAMPLE_GROUP)
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &dispatch.group, &[]);
            pass.set_bind_group(1, &self.empty, &[]);
            pass.set_bind_group(2, &self.empty, &[]);
            pass.set_bind_group(
                concinnity_shader::PUSH_CONSTANT_GROUP,
                &dispatch.params,
                &[],
            );
            let [x, y, z] = group.groups([dispatch.size[0], dispatch.size[1], 1]);
            pass.dispatch_workgroups(x, y, z);
        }
    }
}

impl Pyramid {
    /// A pyramid over `depth`, `size` texels across, its parameters written
    /// through `queue`.
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        kernels: &HizKernels,
        depth: &wgpu::TextureView,
        size: [u32; 2],
    ) -> Self {
        let size = size.map(|edge| edge.max(1));
        let mip_count = full_mip_count(size[0], size[1]);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hiz"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PYRAMID_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let mips: Vec<wgpu::TextureView> = (0..mip_count)
            .map(|mip| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("hiz mip"),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let stride = uniform_stride(
            size_of::<HizParams>(),
            device.limits().min_uniform_buffer_offset_alignment,
        );
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hiz params"),
            size: stride * u64::from(mip_count),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let compute = wgpu::ShaderStages::COMPUTE;
        let dispatches = (0..mip_count)
            .zip(0u64..)
            .map(|(mip, slot)| {
                let dst = mip_size(size, mip);
                let block = HizParams {
                    dst_width: dst[0],
                    dst_height: dst[1],
                    src_mip: mip.saturating_sub(1),
                    sample_count: 1,
                };
                queue.write_buffer(&params, slot * stride, bytemuck::bytes_of(&block));
                let storage = |view| Entry::StorageTexture(MIP_ACCESS, PYRAMID_FORMAT, view);
                let (layout, source) = if mip == 0 {
                    (
                        &kernels.init_layout,
                        Entry::Texture(
                            wgpu::TextureSampleType::Float { filterable: false },
                            wgpu::TextureViewDimension::D2,
                            depth,
                        ),
                    )
                } else {
                    (&kernels.downsample_layout, storage(&mips[mip as usize - 1]))
                };
                Dispatch {
                    group: bind(
                        device,
                        "hiz",
                        layout,
                        &[
                            (0, compute, source),
                            (1, compute, storage(&mips[mip as usize])),
                        ],
                    ),
                    params: bind(
                        device,
                        "hiz params",
                        &kernels.params_layout,
                        &[(
                            0,
                            compute,
                            Entry::Buffer(
                                wgpu::BufferBindingType::Uniform,
                                wgpu::BufferBinding {
                                    buffer: &params,
                                    offset: slot * stride,
                                    size: wgpu::BufferSize::new(size_of::<HizParams>() as u64),
                                },
                            ),
                        )],
                    ),
                    size: dst,
                }
            })
            .collect();
        Self {
            full: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            size,
            mip_count,
            dispatches,
        }
    }

    /// Every mip, as the cull reads it.
    pub(super) fn view(&self) -> &wgpu::TextureView {
        &self.full
    }

    /// Mip 0's size in texels.
    pub(super) fn size(&self) -> [u32; 2] {
        self.size
    }

    /// How many mips it has.
    pub(super) fn mip_count(&self) -> u32 {
        self.mip_count
    }
}

// The size of mip `mip` of a `base`-sized pyramid, floored at a texel.
fn mip_size(base: [u32; 2], mip: u32) -> [u32; 2] {
    base.map(|edge| (edge >> mip).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_mip_halves_down_to_a_texel() {
        assert_eq!(mip_size([64, 16], 0), [64, 16]);
        assert_eq!(mip_size([64, 16], 2), [16, 4]);
        assert_eq!(mip_size([64, 16], 6), [1, 1]);
        assert_eq!(full_mip_count(64, 16), 7);
    }
}
