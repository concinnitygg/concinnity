//! The scene's GPU cull on WebGPU: the cull kernel tests every record against
//! the view and counts what each 64-record group keeps per stream, the scan
//! turns those counts into each group's place in its stream's list, and the
//! scatter writes the kept records' indirect commands there
//! (`cull.hlsl`, `cull_compact.hlsl`).
//!
//! WebGPU draws no list by a GPU-written count, so a pass draws every slot of
//! a list: the lists are zeroed ahead of the scatter, and a slot the cull kept
//! nothing for draws no instances. The occlusion test waits for a depth
//! pyramid, which this pass binds a stand-in for, with the test off.

use concinnity_core::math::saturating_u32;
use concinnity_engine::gfx::cull_status::CullStatus;
use concinnity_engine::gfx::frustum::Frustum;
use concinnity_engine::gfx::render_types::{
    COUNT_SLOT_BYTES, GpuCompactParams, count_slot_offset, group_count_words, scan_groups,
};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::shader::programs::abi::cull::{CULL_GROUP, SCATTER_GROUP};
use concinnity_engine::render::shader::programs::{ShaderProgram, commands, shared};
use concinnity_engine::render::uniforms::cull::{CullHiz, CullView};

use super::super::programs::shipped_module;
use super::READ_BACK;
use super::buffers::SceneBuffers;
use crate::shader::shipped::Shipped;

/// Bytes of one indirect command, as the scatter writes it.
pub(in crate::webgpu) const COMMAND_BYTES: u64 =
    size_of::<wgpu::util::DrawIndexedIndirectArgs>() as u64;

// The bind groups a kernel takes: its own, then its push constants' on the
// WGSL leg.
const GROUPS: usize = concinnity_shader::PUSH_CONSTANT_GROUP as usize + 1;

/// The cull's three kernels.
pub(in crate::webgpu) struct CullPrograms {
    cull: wgpu::ShaderModule,
    scan: wgpu::ShaderModule,
    scatter: wgpu::ShaderModule,
}

impl CullPrograms {
    /// The kernels from the WGSL `artifact` finds for each, as
    /// [`super::super::programs::Programs::load`] finds its own.
    ///
    /// # Errors
    ///
    /// Returns an error if a kernel was not shipped, was compiled from other
    /// source than this build assembles, or is not text.
    pub(in crate::webgpu) fn load<'a>(
        device: &wgpu::Device,
        artifact: impl Fn(&str) -> Option<Shipped<'a>>,
        refusal: Option<&str>,
    ) -> RenderResult<Self> {
        let module = |program: &ShaderProgram| shipped_module(device, program, &artifact, refusal);
        Ok(Self {
            cull: module(&shared::CULL_EARLY)?,
            scan: module(&shared::CULL_SCAN)?,
            scatter: module(&commands::CULL_SCATTER)?,
        })
    }
}

/// The main view's cull: its kernels, what they bind, and the indirect lists
/// they pack.
pub(in crate::webgpu) struct CullPass {
    cull: Kernel,
    scan: Kernel,
    scatter: Kernel,
    view: wgpu::Buffer,
    compact: wgpu::Buffer,
    lists: wgpu::Buffer,
    // The bytes of the lists' commands, ahead of their count slots.
    command_bytes: u64,
    records: u32,
}

// A kernel and its bind groups by group number.
struct Kernel {
    pipeline: wgpu::ComputePipeline,
    groups: Vec<wgpu::BindGroup>,
}

impl CullPass {
    /// The cull over `scene`'s records, into lists of `commands` commands.
    ///
    /// # Errors
    ///
    /// Returns an error if the device cannot draw from an indirect command
    /// with a nonzero first instance, which carries each draw's record.
    pub(in crate::webgpu) fn new(
        device: &wgpu::Device,
        programs: &CullPrograms,
        scene: &SceneBuffers,
        commands: usize,
    ) -> RenderResult<Self> {
        require_first_instance(device.features())?;
        let records = scene.records();
        let storage = wgpu::BufferUsages::STORAGE;
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let status = buffer("cull status", records as u64 * 4, storage);
        let group_counts = buffer(
            "cull group counts",
            group_count_words(saturating_u32(records)) as u64 * 4,
            storage,
        );
        let command_bytes = commands.max(1) as u64 * COMMAND_BYTES;
        let lists = buffer(
            "cull lists",
            count_slot_offset(command_bytes) + COUNT_SLOT_BYTES,
            storage | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST | READ_BACK,
        );
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let view = buffer("cull view", size_of::<CullView>() as u64, uniform);
        let compact = buffer(
            "cull compact",
            size_of::<GpuCompactParams>() as u64,
            uniform,
        );
        let hiz = buffer("cull hiz", size_of::<CullHiz>() as u64, uniform);
        let pyramid = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("cull hiz stand-in"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());

        let commands_range = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &lists,
            offset: 0,
            size: wgpu::BufferSize::new(command_bytes),
        });
        let counts_range = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &lists,
            offset: count_slot_offset(command_bytes),
            size: wgpu::BufferSize::new(COUNT_SLOT_BYTES),
        });
        let cull = Kernel::new(
            device,
            &programs.cull,
            "cull",
            &[
                vec![
                    (0, Access::Read, whole(&scene.objects)),
                    (1, Access::Read, whole(&scene.draw_args)),
                    (2, Access::Write, whole(&group_counts)),
                    (3, Access::Write, whole(&status)),
                    (4, Access::Read, whole(&scene.variants)),
                ],
                vec![
                    (
                        0,
                        Access::Texture,
                        wgpu::BindingResource::TextureView(&pyramid),
                    ),
                    (1, Access::Uniform, whole(&hiz)),
                ],
                Vec::new(),
            ],
            &view,
        );
        let scan = Kernel::new(
            device,
            &programs.scan,
            "cull scan",
            &[
                vec![
                    (0, Access::Read, whole(&scene.variants)),
                    (2, Access::Write, whole(&group_counts)),
                    (5, Access::Write, counts_range),
                ],
                Vec::new(),
                Vec::new(),
            ],
            &compact,
        );
        let scatter = Kernel::new(
            device,
            &programs.scatter,
            "cull scatter",
            &[
                vec![
                    (0, Access::Read, whole(&scene.variants)),
                    (1, Access::Read, whole(&scene.draw_args)),
                    (2, Access::Write, whole(&group_counts)),
                    (3, Access::Write, whole(&status)),
                    (4, Access::Write, commands_range),
                ],
                Vec::new(),
                Vec::new(),
            ],
            &compact,
        );
        Ok(Self {
            cull,
            scan,
            scatter,
            view,
            compact,
            lists,
            command_bytes,
            records: saturating_u32(records),
        })
    }

    /// The lists the passes draw from: the commands, then each stream's count.
    pub(in crate::webgpu) fn lists(&self) -> &wgpu::Buffer {
        &self.lists
    }

    /// Queue `view`'s parameters and record the cull of every record against
    /// it, then the packing of what it keeps into the lists.
    pub(in crate::webgpu) fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: CullFrame,
    ) {
        let params = CullView {
            planes: view.frustum.packed_planes(),
            object_count: self.records,
            bucket_count: view.buckets,
            skinned_base: view.skinned_base,
            exclude_first: 0,
            exclude_end: 0,
            cam_pos: view.cam_pos,
        };
        queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&params));
        let compact = GpuCompactParams {
            object_count: self.records,
            bucket_count: view.buckets,
            skinned_base: view.skinned_base,
            drawn: CullStatus::DRAWN,
            ..Default::default()
        };
        queue.write_buffer(&self.compact, 0, bytemuck::bytes_of(&compact));

        encoder.clear_buffer(&self.lists, 0, Some(self.command_bytes));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cull"),
            timestamp_writes: None,
        });
        let [groups, ..] = CULL_GROUP.groups([self.records, 1, 1]);
        self.cull.dispatch(&mut pass, groups);
        self.scan.dispatch(&mut pass, scan_groups(view.buckets));
        let [groups, ..] = SCATTER_GROUP.groups([self.records, 1, 1]);
        self.scatter.dispatch(&mut pass, groups);
    }
}

/// What one frame's cull sees.
#[derive(Clone, Copy)]
pub(in crate::webgpu) struct CullFrame {
    /// The view's frustum.
    pub(in crate::webgpu) frustum: Frustum,
    /// Where the camera is.
    pub(in crate::webgpu) cam_pos: [f32; 3],
    /// The shader buckets records route between.
    pub(in crate::webgpu) buckets: u32,
    /// The first skinned record.
    pub(in crate::webgpu) skinned_base: u32,
}

// How a kernel reads a binding.
#[derive(Clone, Copy)]
enum Access {
    Read,
    Write,
    Uniform,
    Texture,
}

impl Access {
    fn ty(self) -> wgpu::BindingType {
        let storage = |read_only| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        match self {
            Self::Read => storage(true),
            Self::Write => storage(false),
            Self::Uniform => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            Self::Texture => wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
        }
    }
}

// The whole of `buffer`, as a binding.
fn whole(buffer: &wgpu::Buffer) -> wgpu::BindingResource<'_> {
    buffer.as_entire_binding()
}

// One binding: its number, how the kernel reads it, and what it reads.
type Binding<'a> = (u32, Access, wgpu::BindingResource<'a>);

impl Kernel {
    // The kernel `module` declares, binding `own` as its groups before the
    // push group and `push` as its push constants.
    fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        label: &str,
        own: &[Vec<Binding<'_>>; GROUPS - 1],
        push: &wgpu::Buffer,
    ) -> Self {
        let mut groups = own.to_vec();
        groups.push(vec![(0, Access::Uniform, whole(push))]);
        let layouts: Vec<wgpu::BindGroupLayout> = groups
            .iter()
            .map(|entries| {
                let entries: Vec<wgpu::BindGroupLayoutEntry> = entries
                    .iter()
                    .map(|(binding, access, _)| wgpu::BindGroupLayoutEntry {
                        binding: *binding,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: access.ty(),
                        count: None,
                    })
                    .collect();
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(label),
                    entries: &entries,
                })
            })
            .collect();
        let layout_refs: Vec<Option<&wgpu::BindGroupLayout>> = layouts.iter().map(Some).collect();
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &layout_refs,
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            module,
            entry_point: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let groups = groups
            .iter()
            .zip(&layouts)
            .map(|(entries, layout)| {
                let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
                    .iter()
                    .map(|(binding, _, resource)| wgpu::BindGroupEntry {
                        binding: *binding,
                        resource: resource.clone(),
                    })
                    .collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries: &entries,
                })
            })
            .collect();
        Self { pipeline, groups }
    }

    // Run the kernel over `groups` groups.
    fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, groups: u32) {
        pass.set_pipeline(&self.pipeline);
        for (index, group) in (0u32..).zip(&self.groups) {
            pass.set_bind_group(index, group, &[]);
        }
        pass.dispatch_workgroups(groups, 1, 1);
    }
}

// The scene's draws carry their record as an indirect command's first
// instance, which only a device with the feature honors: without it such a
// draw silently draws nothing.
fn require_first_instance(features: wgpu::Features) -> RenderResult<()> {
    if features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE) {
        Ok(())
    } else {
        Err(RenderError::Other(
            "drawing a scene needs the GPU feature indirect-first-instance, which this \
             browser's device lacks"
                .into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_without_first_instance_cannot_draw_a_scene() {
        let error = require_first_instance(wgpu::Features::empty()).expect_err("refused");
        assert!(
            error.to_string().contains("indirect-first-instance"),
            "{error}"
        );
        assert!(require_first_instance(wgpu::Features::INDIRECT_FIRST_INSTANCE).is_ok());
    }
}
