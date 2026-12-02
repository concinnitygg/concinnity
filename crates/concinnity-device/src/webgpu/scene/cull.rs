//! The scene's GPU cull on WebGPU: the cull kernel tests every record against
//! a view and counts what each 64-record group keeps per stream, the scan
//! turns those counts into each group's place in its stream's list, and the
//! scatter writes the kept records' indirect commands there
//! (`cull.hlsl`, `cull_compact.hlsl`). The camera's view and each shadow
//! view, a sun cascade or a spot's slice, have their own lists; a shadow view
//! culls against the light alone, into one stream.
//!
//! WebGPU draws no list by a GPU-written count, so a pass draws every slot of
//! a list: the lists are zeroed ahead of the scatter, and a slot the cull kept
//! nothing for draws no instances. The camera's cull also leaves out what lies
//! behind the depth pyramid the last frame built, once there is one.

use concinnity_core::math::saturating_u32;
use concinnity_engine::gfx::cull_status::CullStatus;
use concinnity_engine::gfx::frustum::Frustum;
use concinnity_engine::gfx::render_types::{
    COUNT_SLOT_BYTES, GpuCompactParams, count_slot_offset, group_count_words, scan_groups,
};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::shader::programs::abi::cull::{CULL_GROUP, SCATTER_GROUP};
use concinnity_engine::render::shader::programs::{ShaderProgram, commands, shared};
use concinnity_engine::render::uniforms::cull::{CullHiz, CullView, ShadowCullParams};
use wgpu::BufferBindingType::{Storage, Uniform};

use super::super::programs::shipped_module;
use super::READ_BACK;
use super::bind::{Entry, bind, layout_of};
use super::buffers::SceneBuffers;
use crate::shader::shipped::Shipped;

/// Bytes of one indirect command, as the scatter writes it.
pub(in crate::webgpu) const COMMAND_BYTES: u64 =
    size_of::<wgpu::util::DrawIndexedIndirectArgs>() as u64;

// The bind groups a kernel takes: its own, then its push constants' on the
// WGSL leg.
const GROUPS: usize = concinnity_shader::PUSH_CONSTANT_GROUP as usize + 1;

/// The cull's kernels.
pub(in crate::webgpu) struct CullPrograms {
    cull: wgpu::ShaderModule,
    shadow: wgpu::ShaderModule,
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
            shadow: module(&shared::CULL_SHADOW)?,
            scan: module(&shared::CULL_SCAN)?,
            scatter: module(&commands::CULL_SCATTER)?,
        })
    }
}

/// The scene's culls: the kernels and each view's lists and scratch.
pub(in crate::webgpu) struct CullPass {
    cull: Kernel,
    shadow: Kernel,
    scan: Kernel,
    scatter: Kernel,
    main: View,
    shadow_views: Vec<View>,
    hiz: wgpu::Buffer,
    records: u32,
    buckets: u32,
    skinned_base: u32,
}

/// What the culls read beside the scene: the depth pyramid the camera's tests
/// against, and how many shadow views cull.
#[derive(Clone, Copy)]
pub(in crate::webgpu) struct CullViews<'a> {
    pub(in crate::webgpu) pyramid: &'a wgpu::TextureView,
    pub(in crate::webgpu) shadow_views: usize,
}

/// The shape of the camera's lists: their commands, the shader buckets
/// records route between, and the first skinned record.
#[derive(Clone, Copy)]
pub(in crate::webgpu) struct CullShape {
    pub(in crate::webgpu) commands: usize,
    pub(in crate::webgpu) buckets: u32,
    pub(in crate::webgpu) skinned_base: u32,
}

// A kernel's pipeline and the layouts of the groups it binds.
struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layouts: Vec<wgpu::BindGroupLayout>,
}

// One view's lists, the blocks its cull and packing read, and the scratch
// the cull writes for its packing.
struct ViewBuffers {
    lists: wgpu::Buffer,
    params: wgpu::Buffer,
    compact: wgpu::Buffer,
    status: wgpu::Buffer,
    group_counts: wgpu::Buffer,
    // The bytes of the lists' commands, ahead of their count slots.
    command_bytes: u64,
}

// A view's buffers and each kernel's bind groups over them.
struct View {
    buffers: ViewBuffers,
    cull: Vec<wgpu::BindGroup>,
    scan: Vec<wgpu::BindGroup>,
    scatter: Vec<wgpu::BindGroup>,
}

// One binding of a kernel: its number and what it holds.
type Binding<'a> = (u32, Entry<'a>);

// A kernel's own groups, ahead of its push group.
type Groups<'a> = [Vec<Binding<'a>>; GROUPS - 1];

// What the kernels bind beside a view's own buffers.
struct Shared<'a> {
    scene: &'a SceneBuffers,
    pyramid: &'a wgpu::TextureView,
    hiz: &'a wgpu::Buffer,
}

impl Shared<'_> {
    // The camera's cull: every record against its frustum and the depth
    // pyramid.
    fn early<'a>(&'a self, view: &'a ViewBuffers) -> Groups<'a> {
        [
            self.records_and_scratch(view, true),
            vec![
                (
                    0,
                    Entry::Texture(
                        wgpu::TextureSampleType::Float { filterable: false },
                        wgpu::TextureViewDimension::D2,
                        self.pyramid,
                    ),
                ),
                (1, Entry::buffer(Uniform, self.hiz)),
            ],
            Vec::new(),
        ]
    }

    // A shadow view's cull: every record against the light.
    fn light<'a>(&'a self, view: &'a ViewBuffers) -> Groups<'a> {
        [
            self.records_and_scratch(view, false),
            Vec::new(),
            Vec::new(),
        ]
    }

    // The records, `view`'s scratch and, where the kernel routes by them, the
    // variants.
    fn records_and_scratch<'a>(
        &'a self,
        view: &'a ViewBuffers,
        variants: bool,
    ) -> Vec<Binding<'a>> {
        let mut entries = vec![
            (0, read(&self.scene.objects)),
            (1, read(&self.scene.draw_args)),
            (2, write(&view.group_counts)),
            (3, write(&view.status)),
        ];
        if variants {
            entries.push((4, read(&self.scene.variants)));
        }
        entries
    }

    // The scan into `view`'s count slots.
    fn scan<'a>(&'a self, view: &'a ViewBuffers) -> Groups<'a> {
        [
            vec![
                (0, read(&self.scene.variants)),
                (2, write(&view.group_counts)),
                (
                    5,
                    range(
                        &view.lists,
                        count_slot_offset(view.command_bytes),
                        COUNT_SLOT_BYTES,
                    ),
                ),
            ],
            Vec::new(),
            Vec::new(),
        ]
    }

    // The scatter into `view`'s commands.
    fn scatter<'a>(&'a self, view: &'a ViewBuffers) -> Groups<'a> {
        [
            vec![
                (0, read(&self.scene.variants)),
                (1, read(&self.scene.draw_args)),
                (2, write(&view.group_counts)),
                (3, write(&view.status)),
                (4, range(&view.lists, 0, view.command_bytes)),
            ],
            Vec::new(),
            Vec::new(),
        ]
    }

    // `buffers`' bind groups: its cull through `cull`, the camera's or a
    // shadow view's, then its packing.
    fn view(
        &self,
        device: &wgpu::Device,
        kernels: [&Kernel; 3],
        camera: bool,
        buffers: ViewBuffers,
    ) -> View {
        let [cull, scan, scatter] = kernels;
        let groups = if camera {
            self.early(&buffers)
        } else {
            self.light(&buffers)
        };
        View {
            cull: cull.bind(device, "cull", groups, &buffers.params),
            scan: scan.bind(device, "cull scan", self.scan(&buffers), &buffers.compact),
            scatter: scatter.bind(
                device,
                "cull scatter",
                self.scatter(&buffers),
                &buffers.compact,
            ),
            buffers,
        }
    }
}

impl CullPass {
    /// The culls over `scene`'s records: the camera's into lists `shape`
    /// lays out, and `shadow_views` shadow views', each with a command per
    /// record in one stream. The packing's blocks are written through `queue`
    /// once, since the shape never changes.
    ///
    /// # Errors
    ///
    /// Returns an error if the device cannot draw from an indirect command
    /// with a nonzero first instance, which carries each draw's record.
    pub(in crate::webgpu) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        programs: &CullPrograms,
        scene: &SceneBuffers,
        shape: CullShape,
        views: CullViews<'_>,
    ) -> RenderResult<Self> {
        require_first_instance(device.features())?;
        let records = scene.records();
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let hiz = buffer(device, "cull hiz", size_of::<CullHiz>() as u64, uniform);
        let shared = Shared {
            scene,
            pyramid: views.pyramid,
            hiz: &hiz,
        };
        let main = ViewBuffers::new(
            device,
            "cull view",
            shape.commands,
            size_of::<CullView>(),
            records,
        );
        let kernel =
            |module, label, own: Groups<'_>| Kernel::new(device, module, label, &types(own));
        let cull = kernel(&programs.cull, "cull", shared.early(&main));
        let shadow = kernel(&programs.shadow, "shadow cull", shared.light(&main));
        let scan = kernel(&programs.scan, "cull scan", shared.scan(&main));
        let scatter = kernel(&programs.scatter, "cull scatter", shared.scatter(&main));
        let records = saturating_u32(records);
        let compact = |buckets| GpuCompactParams {
            object_count: records,
            bucket_count: buckets,
            skinned_base: shape.skinned_base,
            drawn: CullStatus::DRAWN,
            ..Default::default()
        };
        queue.write_buffer(
            &main.compact,
            0,
            bytemuck::bytes_of(&compact(shape.buckets)),
        );
        let main = shared.view(device, [&cull, &scan, &scatter], true, main);
        let shadow_views = (0..views.shadow_views)
            .map(|_| {
                let buffers = ViewBuffers::new(
                    device,
                    "shadow cull params",
                    scene.records(),
                    size_of::<ShadowCullParams>(),
                    scene.records(),
                );
                queue.write_buffer(&buffers.compact, 0, bytemuck::bytes_of(&compact(1)));
                shared.view(device, [&shadow, &scan, &scatter], false, buffers)
            })
            .collect();
        Ok(Self {
            cull,
            shadow,
            scan,
            scatter,
            main,
            shadow_views,
            hiz,
            records,
            buckets: shape.buckets,
            skinned_base: shape.skinned_base,
        })
    }

    /// Bind the camera's cull to `pyramid`, a rebuilt pyramid over `scene`'s
    /// new depth target.
    pub(in crate::webgpu) fn rebind_pyramid(
        &mut self,
        device: &wgpu::Device,
        scene: &SceneBuffers,
        pyramid: &wgpu::TextureView,
    ) {
        let shared = Shared {
            scene,
            pyramid,
            hiz: &self.hiz,
        };
        let groups = shared.early(&self.main.buffers);
        self.main.cull = self
            .cull
            .bind(device, "cull", groups, &self.main.buffers.params);
    }

    /// The lists the camera's passes draw from: the commands, then each
    /// stream's count.
    pub(in crate::webgpu) fn lists(&self) -> &wgpu::Buffer {
        &self.main.buffers.lists
    }

    /// The lists shadow view `view` draws from, one command per record.
    pub(in crate::webgpu) fn shadow_lists(&self, view: usize) -> Option<&wgpu::Buffer> {
        self.shadow_views.get(view).map(|view| &view.buffers.lists)
    }

    /// Queue `view`'s parameters and record the cull of every record against
    /// its frustum and the depth pyramid, then the packing of what it keeps
    /// into the camera's lists.
    pub(in crate::webgpu) fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: CullFrame,
    ) {
        let params = CullView {
            planes: view.frustum.packed_planes(),
            object_count: self.records,
            bucket_count: self.buckets,
            skinned_base: self.skinned_base,
            exclude_first: 0,
            exclude_end: 0,
            cam_pos: view.cam_pos,
        };
        queue.write_buffer(&self.main.buffers.params, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.hiz, 0, bytemuck::bytes_of(&view.hiz));
        encoder.clear_buffer(
            &self.main.buffers.lists,
            0,
            Some(self.main.buffers.command_bytes),
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cull"),
            timestamp_writes: None,
        });
        self.dispatch(&mut pass, &self.cull, &self.main, self.buckets);
    }

    /// Queue each shadow view's parameters and record its cull against the
    /// light frustum `frusta` holds for it, then its packing; a view without
    /// one keeps its lists.
    pub(in crate::webgpu) fn encode_shadow_views(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frusta: &[Option<Frustum>],
    ) {
        let culled = || {
            self.shadow_views
                .iter()
                .zip(frusta)
                .filter_map(|(view, frustum)| frustum.map(|frustum| (view, frustum)))
        };
        for (view, frustum) in culled() {
            let params = ShadowCullParams::new(&frustum, self.records, self.skinned_base, 0.0);
            queue.write_buffer(&view.buffers.params, 0, bytemuck::bytes_of(&params));
            encoder.clear_buffer(&view.buffers.lists, 0, Some(view.buffers.command_bytes));
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("shadow cull"),
            timestamp_writes: None,
        });
        for (view, _) in culled() {
            self.dispatch(&mut pass, &self.shadow, view, 1);
        }
    }

    // Record `view`'s cull through `cull`, then its scan and scatter over
    // `buckets` buckets.
    fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, cull: &Kernel, view: &View, buckets: u32) {
        let [groups, ..] = CULL_GROUP.groups([self.records, 1, 1]);
        cull.dispatch(pass, &view.cull, groups);
        self.scan.dispatch(pass, &view.scan, scan_groups(buckets));
        let [groups, ..] = SCATTER_GROUP.groups([self.records, 1, 1]);
        self.scatter.dispatch(pass, &view.scatter, groups);
    }
}

/// What one frame's camera cull sees.
#[derive(Clone, Copy)]
pub(in crate::webgpu) struct CullFrame {
    /// The view's frustum.
    pub(in crate::webgpu) frustum: Frustum,
    /// Where the camera is.
    pub(in crate::webgpu) cam_pos: [f32; 3],
    /// How the records are tested against the depth pyramid.
    pub(in crate::webgpu) hiz: CullHiz,
}

impl ViewBuffers {
    // A view's lists of `commands` commands, its blocks, the cull's `params`
    // bytes long and labeled `label`, and its scratch over `records` records.
    fn new(
        device: &wgpu::Device,
        label: &str,
        commands: usize,
        params: usize,
        records: usize,
    ) -> Self {
        let command_bytes = commands.max(1) as u64 * COMMAND_BYTES;
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        Self {
            lists: buffer(
                device,
                "cull lists",
                count_slot_offset(command_bytes) + COUNT_SLOT_BYTES,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST
                    | READ_BACK,
            ),
            params: buffer(device, label, params as u64, uniform),
            compact: buffer(
                device,
                "cull compact",
                size_of::<GpuCompactParams>() as u64,
                uniform,
            ),
            status: buffer(
                device,
                "cull status",
                records as u64 * 4,
                wgpu::BufferUsages::STORAGE,
            ),
            group_counts: buffer(
                device,
                "cull group counts",
                group_count_words(saturating_u32(records)) as u64 * 4,
                wgpu::BufferUsages::STORAGE,
            ),
            command_bytes,
        }
    }
}

impl Kernel {
    // The kernel `module` declares, its own groups laid out as `own` declares
    // them, then its push group.
    fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        label: &str,
        own: &[Vec<(u32, wgpu::BindingType)>],
    ) -> Self {
        let push = [(0, uniform_type())];
        let layouts: Vec<_> = own
            .iter()
            .map(Vec::as_slice)
            .chain([push.as_slice()])
            .map(|entries| {
                let entries: Vec<_> = entries
                    .iter()
                    .map(|&(binding, ty)| (binding, wgpu::ShaderStages::COMPUTE, ty))
                    .collect();
                layout_of(device, label, &entries)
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
        Self { pipeline, layouts }
    }

    // The kernel's groups binding `own`, then `push` as its push constants.
    fn bind(
        &self,
        device: &wgpu::Device,
        label: &str,
        own: Groups<'_>,
        push: &wgpu::Buffer,
    ) -> Vec<wgpu::BindGroup> {
        own.into_iter()
            .chain([push_group(push)])
            .zip(&self.layouts)
            .map(|(entries, layout)| bind(device, label, layout, &compute(entries)))
            .collect()
    }

    // Run the kernel over `groups` workgroups with `bind_groups` bound.
    fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bind_groups: &[wgpu::BindGroup],
        groups: u32,
    ) {
        pass.set_pipeline(&self.pipeline);
        for (index, group) in (0u32..).zip(bind_groups) {
            pass.set_bind_group(index, group, &[]);
        }
        pass.dispatch_workgroups(groups, 1, 1);
    }
}

// `entries` as the compute stage reads them.
fn compute(entries: Vec<Binding<'_>>) -> Vec<(u32, wgpu::ShaderStages, Entry<'_>)> {
    entries
        .into_iter()
        .map(|(binding, entry)| (binding, wgpu::ShaderStages::COMPUTE, entry))
        .collect()
}

// How each of `groups`' bindings is declared.
fn types(groups: Groups<'_>) -> [Vec<(u32, wgpu::BindingType)>; GROUPS - 1] {
    groups.map(|entries| {
        entries
            .iter()
            .map(|(binding, entry)| (*binding, entry.ty()))
            .collect()
    })
}

// A uniform buffer's declaration, as a push group binds one.
fn uniform_type() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

// The push group, binding `push`.
fn push_group(push: &wgpu::Buffer) -> Vec<Binding<'_>> {
    vec![(0, Entry::buffer(Uniform, push))]
}

fn read(buffer: &wgpu::Buffer) -> Entry<'_> {
    Entry::buffer(Storage { read_only: true }, buffer)
}

fn write(buffer: &wgpu::Buffer) -> Entry<'_> {
    Entry::buffer(Storage { read_only: false }, buffer)
}

// `size` bytes of `buffer` from `offset`, written by a kernel.
fn range(buffer: &wgpu::Buffer, offset: u64, size: u64) -> Entry<'_> {
    Entry::Buffer(
        Storage { read_only: false },
        wgpu::BufferBinding {
            buffer,
            offset,
            size: wgpu::BufferSize::new(size),
        },
    )
}

// A buffer of at least 16 bytes.
fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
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
