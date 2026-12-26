//! Clustered light binning on WebGPU: once a frame, before the main pass,
//! `light_cull.hlsl` bins the local lights into per-cluster lists over the
//! camera's screen-tiled, exponential-depth grid, so a fragment shades only
//! its cluster's lights. It also bins the reflection probes' boxes.

use concinnity_engine::gfx::render_types::{CLUSTER_COUNT, CLUSTER_LIST_LEN};
use concinnity_engine::render::shader::programs::abi::light_cull::CLUSTER_GROUP;
use wgpu::BufferBindingType::{Storage, Uniform};

use super::bind::{Entry, group};

/// The binning kernel, what it binds and the lists it fills.
pub(super) struct LightBins {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    lists: wgpu::Buffer,
}

/// What the kernel bins.
pub(super) struct BinInputs<'a> {
    /// The grid's block, which the main pass also reads.
    pub(super) params: &'a wgpu::Buffer,
    /// The local lights.
    pub(super) lights: &'a wgpu::Buffer,
    /// The reflection probes' records.
    pub(super) probes: &'a wgpu::Buffer,
}

impl LightBins {
    /// The kernel `module` declares, binning `inputs` into its own lists.
    pub(super) fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        inputs: &BinInputs<'_>,
    ) -> Self {
        let lists = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cluster lists"),
            size: list_bytes(),
            usage: wgpu::BufferUsages::STORAGE | super::READ_BACK,
            mapped_at_creation: false,
        });
        let compute = wgpu::ShaderStages::COMPUTE;
        let read = Storage { read_only: true };
        let (layout, group) = group(
            device,
            "light bins",
            &[
                (0, compute, Entry::buffer(Uniform, inputs.params)),
                (1, compute, Entry::buffer(read, inputs.lights)),
                (
                    2,
                    compute,
                    Entry::buffer(Storage { read_only: false }, &lists),
                ),
                (3, compute, Entry::buffer(read, inputs.probes)),
            ],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("light bins"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("light bins"),
            layout: Some(&pipeline_layout),
            module,
            entry_point: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            pipeline,
            group,
            lists,
        }
    }

    /// Every cluster's light list, then every cluster's probe mask. The decal
    /// masks after them are never written here.
    pub(super) fn lists(&self) -> &wgpu::Buffer {
        &self.lists
    }

    /// Record the binning on `encoder`, one invocation per cluster.
    pub(super) fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("light bins"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        let [x, y, z] = CLUSTER_GROUP.groups_1d(CLUSTER_COUNT);
        pass.dispatch_workgroups(x, y, z);
    }
}

// The lists' bytes: a word per entry of every list and mask.
fn list_bytes() -> u64 {
    u64::from(CLUSTER_LIST_LEN) * size_of::<u32>() as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::gfx::projection::look_at;
    use concinnity_engine::gfx::render_types::{
        CLUSTER_LIGHT_LIST_STRIDE, ClusterCamera, ClusterParams, GpuLight,
    };
    use concinnity_engine::render::depth::camera_projection;
    use concinnity_engine::render::shader::programs::shared;

    // The lists after binning a light at each of `at` for a camera on +z
    // looking at the origin; `None` without the compilers or a GPU.
    fn binned(at: &[[f32; 3]]) -> Option<Vec<u8>> {
        if !crate::webgpu::compilers_or_skip() {
            return None;
        }
        let gpu = crate::webgpu::headless_or_skip()?;
        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = crate::webgpu::programs::shipped_module(
            &gpu.device,
            &shared::LIGHT_CULL,
            &crate::webgpu::shipped_artifact,
            None,
        )
        .expect("the binning was shipped");
        let camera = ClusterCamera {
            view: look_at([0.0, 0.0, 5.0], [0.0; 3], [0.0, 1.0, 0.0]),
            proj: camera_projection(1.0, 1.0, 0.1),
            position: [0.0, 0.0, 5.0],
            near: 0.1,
            range: 50.0,
            width: 16,
            height: 16,
        };
        let count = i32::try_from(at.len()).expect("a few lights");
        let params = ClusterParams::for_camera(&camera, count, 0, 0);
        assert_eq!(params.use_clusters, 1);
        let init = wgpu::util::DeviceExt::create_buffer_init;
        let params = init(
            &gpu.device,
            &wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );
        let lights: Vec<GpuLight> = at
            .iter()
            .map(|&position| GpuLight {
                position,
                range: 1.0,
                color: [1.0; 3],
                intensity: 1.0,
                ..GpuLight::ZERO
            })
            .collect();
        let storage = |contents: &[u8]| {
            init(
                &gpu.device,
                &wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                },
            )
        };
        let lights = storage(bytemuck::cast_slice(&lights));
        let probes = storage(&[0; 256]);
        let bins = LightBins::new(
            &gpu.device,
            &module,
            &BinInputs {
                params: &params,
                lights: &lights,
                probes: &probes,
            },
        );
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        bins.encode(&mut encoder);
        let size = list_bytes();
        let bytes = crate::webgpu::read_back(
            &gpu,
            encoder,
            |encoder, readback| encoder.copy_buffer_to_buffer(bins.lists(), 0, readback, 0, size),
            size,
        );
        let error = pollster::block_on(scope.pop());
        assert!(error.is_none(), "{error:?}");
        Some(bytes)
    }

    // Each cluster's count and first light index, and the probe masks after
    // every list.
    fn split(bytes: &[u8]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        let stride = CLUSTER_LIGHT_LIST_STRIDE as usize;
        let (lists, masks) = words.split_at(CLUSTER_COUNT as usize * stride);
        let counts = lists.chunks_exact(stride).map(|list| list[0]).collect();
        let firsts = lists.chunks_exact(stride).map(|list| list[1]).collect();
        (counts, firsts, masks.to_vec())
    }

    // A light in view lands in the lists of the clusters it reaches, by its
    // own index, as the only light there; one far outside the grid lands in
    // none. No probe is masked in.
    #[test]
    fn a_light_lands_in_the_clusters_it_reaches_on_gpu() {
        let far = [1000.0, 0.0, 0.0];
        let (Some(seen), Some(away)) = (binned(&[far, [0.0; 3]]), binned(&[far])) else {
            return;
        };
        let (counts, firsts, masks) = split(&seen);
        assert!(counts.contains(&1));
        assert!(counts.iter().all(|&count| count <= 1), "{counts:?}");
        for (count, first) in counts.iter().zip(&firsts) {
            if *count == 1 {
                assert_eq!(*first, 1, "the light in view");
            }
        }
        assert!(masks.iter().all(|&word| word == 0));
        let (counts, _, masks) = split(&away);
        assert!(counts.iter().all(|&count| count == 0));
        assert!(masks.iter().all(|&word| word == 0));
    }
}
