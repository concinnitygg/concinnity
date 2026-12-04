//! The convolution half of a runtime reflection-probe bake on DirectX: the three
//! compute PSOs built from `probe_prefilter.hlsl`, their root signatures, the
//! capture cube one bake works from, and the dispatches that turn six captured
//! faces into the prefiltered radiance cube the specular term samples.
//! Mirrors `metal::probe_prefilter` and `vulkan::probe_prefilter`.
//!
//! The capture cube collects the six rendered faces (one array slice each) and
//! carries a mip chain the `probe_downsample` kernel fills; the probe cube is
//! the result, one cube of the probe cube array: mip 0 a firefly-clamped copy
//! of the capture and every mip after it a GGX convolution at that mip's
//! roughness. Both are `R16G16B16A16_FLOAT`: the faces are rendered as halfs, the
//! clamp caps luminance well inside the format's range, and it halves what a
//! probe costs against an R32G32B32A32 cube.
//!
//! Nothing reads back. The whole convolution stays on the direct queue, so the
//! frames that sample the finished cube are ordered after the dispatches that
//! wrote it by submission order alone.
//!
//! Resource states, which the barriers below are the whole of: the capture arrives
//! in `COPY_DEST` (the per-face copies write it), moves to `UNORDERED_ACCESS` for the
//! pyramid build, then to `NON_PIXEL_SHADER_RESOURCE` for the GGX dispatches that
//! sample it. The probe's cube of the array moves from `PIXEL_SHADER_RESOURCE` to
//! `UNORDERED_ACCESS` for the dispatches that write it and back after the last one,
//! one subresource at a time, so the cubes other frames sample never move.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::probe::capture::PrefilterPlan;
use concinnity_engine::render::shader::programs::abi::probe::PREFILTER_GROUP;
use concinnity_engine::render::uniforms::ProbePrefilterParams;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::builtin_shaders::CompileProgram;
use super::com;
use super::context::DxContext;
use super::probe_set::{CubeResource, create_cube_resource, write_cube_mip_uav};
use super::pso::compute_pso;
use crate::directx::descriptor_slot::{DescriptorTables, SrvSlot};
use crate::directx::root_constants::RootConstants;
use crate::directx::root_sig::{RootSig, SamplerState, Visibility};

/// Color format of the capture and the probe cube array.
pub(in crate::directx) const PROBE_CUBE_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;

/// Upper bound on a probe cube's mip count, sizing the descriptor block the SRV
/// heap reserves for one bake. `PrefilterPlan` stops at 4x4 faces, so 12 covers a
/// capture up to 8192 px on an edge.
pub(in crate::directx) const PROBE_MAX_MIPS: usize = 12;

/// Where one convolution's descriptors sit in the SRV heap: the capture's
/// all-mips SRV, a UAV per capture mip, a UAV per destination mip, and the
/// mirror copy's (capture mip 0, destination mip 0) pair, which neither
/// per-cube block can supply contiguously.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::directx) struct PrefilterSlots {
    pub capture_srv: usize,
    pub capture_uav_base: usize,
    pub cube_uav_base: usize,
    pub mip0_pair: usize,
}

impl PrefilterSlots {
    /// Slots one convolution over `mips` levels takes in a block of its own.
    pub(in crate::directx) const fn span(mips: u32) -> usize {
        1 + 2 * mips as usize + 2
    }

    /// The slots of a block of [`PrefilterSlots::span`] from `base`, in the
    /// order the fields are declared.
    pub(in crate::directx) const fn block(base: usize, mips: u32) -> Self {
        let mips = mips as usize;
        Self {
            capture_srv: base,
            capture_uav_base: base + 1,
            cube_uav_base: base + 1 + mips,
            mip0_pair: base + 1 + 2 * mips,
        }
    }

    // The block the reflection-probe bakes share.
    pub(in crate::directx) fn probes(ctx: &DxContext) -> Self {
        let l = &ctx.descriptors.layout;
        Self {
            capture_srv: l.probe_capture_srv_slot,
            capture_uav_base: l.probe_capture_uav_base_slot,
            cube_uav_base: l.probe_cube_uav_base_slot,
            mip0_pair: l.probe_mip0_pair_slot,
        }
    }
}

/// Write every descriptor a convolution from `capture` binds into `slots`:
/// `cpu` turns a slot into its handle, and `dest_mip_uav` writes the
/// destination's mip UAV at a handle.
pub(in crate::directx) fn write_prefilter_views(
    device: &ID3D12Device,
    slots: PrefilterSlots,
    cpu: impl Fn(usize) -> D3D12_CPU_DESCRIPTOR_HANDLE,
    capture: &ID3D12Resource,
    mips: u32,
    dest_mip_uav: impl Fn(u32, D3D12_CPU_DESCRIPTOR_HANDLE),
) {
    write_cube_srv(device, capture, mips, cpu(slots.capture_srv));
    for mip in 0..mips {
        write_cube_mip_uav(
            device,
            capture,
            0,
            mip,
            cpu(slots.capture_uav_base + mip as usize),
        );
        dest_mip_uav(mip, cpu(slots.cube_uav_base + mip as usize));
    }
    write_cube_mip_uav(device, capture, 0, 0, cpu(slots.mip0_pair));
    dest_mip_uav(0, cpu(slots.mip0_pair + 1));
}

/// The convolution PSOs and the two root signatures they bind. Built once at init
/// and reused by every bake.
pub(in crate::directx) struct ProbePrefilterPipelines {
    // The mirror-mip copy and the pyramid reduction bind the same shape (root
    // constants plus a two-descriptor UAV table), so they share a root signature;
    // the GGX kernel adds an SRV table and a static sampler.
    mip_root: ID3D12RootSignature,
    ggx_root: ID3D12RootSignature,
    pub(in crate::directx) kernels: PrefilterKernels,
}

/// The kernels a bake dispatches: the mirror-mip copy, the pyramid reduction
/// and the GGX convolution.
pub(in crate::directx) struct PrefilterKernels {
    mip0: ID3D12PipelineState,
    downsample: ID3D12PipelineState,
    ggx: ID3D12PipelineState,
}

/// Whether the device can load `R16G16B16A16_FLOAT` through an unordered-access
/// view. `probe_mip0` and `probe_downsample` both read their source mip as a
/// `RWTexture2DArray<float4>`, and D3D12 guarantees typed UAV loads for only four
/// formats without this optional capability. A device without it cannot run the
/// convolution at all, so the caller leaves the pipelines unbuilt and probes fall
/// back to the sky prefilter.
pub(in crate::directx) fn typed_uav_load_supported(device: &ID3D12Device) -> bool {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a query on a live COM object; the descriptor it reads and the out-parameters it fills
    // are live locals that outlive the call.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast::<std::ffi::c_void>(),
            u32::saturating_from(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>()),
        )
    };
    ok.is_ok() && options.TypedUAVLoadAdditionalFormats.as_bool()
}

impl ProbePrefilterPipelines {
    pub(in crate::directx) fn new(device: &ID3D12Device, hot_reload: bool) -> RenderResult<Self> {
        let mip_root = create_mip_root_signature(device)?;
        let ggx_root = create_ggx_root_signature(device)?;
        let kernels = build_prefilter_kernels(device, &mip_root, &ggx_root, hot_reload)?;
        Ok(Self {
            mip_root,
            ggx_root,
            kernels,
        })
    }

    /// The kernels over this set's root signatures, from the sources
    /// `hot_reload` selects.
    pub(in crate::directx) fn build_kernels(
        &self,
        device: &ID3D12Device,
        hot_reload: bool,
    ) -> RenderResult<PrefilterKernels> {
        build_prefilter_kernels(device, &self.mip_root, &self.ggx_root, hot_reload)
    }
}

// The three kernels over the mip and GGX root signatures, from the sources
// `hot_reload` selects. Init and a shader reload both build through it.
fn build_prefilter_kernels(
    device: &ID3D12Device,
    mip_root: &ID3D12RootSignature,
    ggx_root: &ID3D12RootSignature,
    hot_reload: bool,
) -> RenderResult<PrefilterKernels> {
    use super::builtin_shaders;
    let kernel =
        |root, program: &concinnity_engine::render::shader::programs::ShaderProgram, label| {
            compute_pso(device, root, &program.compile(hot_reload)?, label)
        };
    Ok(PrefilterKernels {
        mip0: kernel(mip_root, &builtin_shaders::PROBE_MIP0, "probe_mip0")?,
        downsample: kernel(
            mip_root,
            &builtin_shaders::PROBE_DOWNSAMPLE,
            "probe_downsample",
        )?,
        ggx: kernel(ggx_root, &builtin_shaders::PROBE_GGX, "probe_ggx")?,
    })
}

/// One bake's capture cube and the probe-array cube it convolves into. Their
/// descriptors live in the SRV heap's reserved probe-prefilter block, which [`PrefilterGpu::new`]
/// rewrites for each bake. One block for every bake is what serializes them on
/// this backend: a capture starts only once the prefiltering slot is empty, and
/// the install that empties it is gated on the fence covering the prior bake's
/// last dispatch, so nothing in flight still binds the block when it is
/// rewritten.
pub(in crate::directx) struct PrefilterGpu {
    capture: ID3D12Resource,
    // The cube of the probe cube array the convolution writes.
    cube: usize,
    mips: u32,
    // Where the convolution's descriptors sit, and the state the faces leave
    // the capture in.
    slots: PrefilterSlots,
    arrival: D3D12_RESOURCE_STATES,
}

/// How a capture's faces reach it and where its convolution's descriptors sit.
#[derive(Clone, Copy)]
pub(in crate::directx) struct CaptureSetup {
    /// The descriptor block the convolution binds.
    pub slots: PrefilterSlots,
    /// The state the capture is created in.
    pub initial: D3D12_RESOURCE_STATES,
    /// The state the faces leave it in, which the pyramid build takes it from.
    pub arrival: D3D12_RESOURCE_STATES,
    /// Whether the faces render straight into it.
    pub render_target: bool,
}

impl CaptureSetup {
    /// A capture the per-face copies write into, convolved through `slots`.
    pub(in crate::directx) fn copied(slots: PrefilterSlots) -> Self {
        Self {
            slots,
            initial: D3D12_RESOURCE_STATE_COPY_DEST,
            arrival: D3D12_RESOURCE_STATE_COPY_DEST,
            render_target: false,
        }
    }
}

impl PrefilterGpu {
    /// Allocate the capture and write every descriptor the convolution's
    /// dispatches bind, writing into cube `cube` of `cubes` from the plan's
    /// first mip.
    pub(in crate::directx) fn new(
        ctx: &DxContext,
        plan: &PrefilterPlan,
        cubes: &super::probe_set::ProbeCubeArray,
        cube: usize,
        setup: CaptureSetup,
    ) -> RenderResult<Self> {
        let mips = plan.mips();
        let first_mip = plan.first_mip();
        if mips as usize > PROBE_MAX_MIPS {
            return Err(RenderError::Other(format!(
                "probe: {mips} mips exceeds the {PROBE_MAX_MIPS} descriptors reserved for one bake"
            )));
        }
        if cube >= cubes.capacity() || cubes.mips() < first_mip + mips {
            return Err(RenderError::Other(format!(
                "probe: the cube array has no cube {cube} at mips {first_mip}..{}",
                first_mip + mips
            )));
        }
        let capture = create_cube_resource(
            &ctx.hw.device,
            CubeResource {
                face_size: plan.face_size(),
                mips,
                cubes: 1,
                state: setup.initial,
                render_target: setup.render_target,
                label: "probe capture cube",
            },
        )?;

        let device = &ctx.hw.device;
        write_prefilter_views(
            device,
            setup.slots,
            |slot| cpu_slot(ctx, slot),
            &capture,
            mips,
            |mip, handle| cubes.write_mip_uav(device, cube, first_mip + mip, handle),
        );

        Ok(Self {
            capture,
            cube,
            mips,
            slots: setup.slots,
            arrival: setup.arrival,
        })
    }

    /// The capture resource the six face copies write into.
    pub(in crate::directx) fn capture(&self) -> &ID3D12Resource {
        &self.capture
    }

    /// The cube of the probe cube array being written.
    pub(in crate::directx) fn cube(&self) -> usize {
        self.cube
    }

    /// Mip levels the capture carries, which the face copies address it by.
    pub(in crate::directx) fn mips(&self) -> u32 {
        self.mips
    }
}

impl DxContext {
    /// Record the cheap half of the convolution: the capture moves from where
    /// its faces left it into `UNORDERED_ACCESS` and the probe's cube of
    /// the array into `UNORDERED_ACCESS` too, the mirror mip is copied through with
    /// the firefly clamp, the source pyramid is reduced level by level, and the
    /// capture ends in `NON_PIXEL_SHADER_RESOURCE` for the GGX dispatches that
    /// follow.
    ///
    /// All of it goes in one command list: the reductions are a few taps per texel
    /// and each depends on the one before, so spreading them over frames would only
    /// lengthen the bake.
    pub(in crate::directx) fn encode_probe_pyramid(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        gpu: &PrefilterGpu,
        plan: &PrefilterPlan,
    ) -> RenderResult<()> {
        let pipelines =
            self.probe.prefilter.as_ref().ok_or_else(|| {
                RenderError::Other("probe: prefilter pipelines missing".to_string())
            })?;
        let mut barriers = vec![super::texture::transition_barrier(
            gpu.capture(),
            gpu.arrival,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )];
        barriers.extend(self.probe.gpu.bound_cubes().cube_barriers(
            gpu.cube(),
            super::probe_set::PROBE_CUBES_STATE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
        // SAFETY: the command list is in the recording state, and every resource, descriptor and
        // slice these commands name is live for the call.
        unsafe { cmd.ResourceBarrier(&barriers) };
        self.record_prefilter_pyramid(cmd, pipelines, gpu.slots, gpu.capture(), plan);
        // SAFETY: as above.
        unsafe {
            cmd.ResourceBarrier(&[super::texture::transition_barrier(
                gpu.capture(),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
        Ok(())
    }

    /// Record the GGX convolution producing probe-cube mip `dst_mip`, sampling the
    /// finished pyramid. Nothing else writes that mip, and the capture is read-only
    /// from here on, so consecutive mips need no barrier between them.
    pub(in crate::directx) fn encode_probe_ggx_mip(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        gpu: &PrefilterGpu,
        plan: &PrefilterPlan,
        dst_mip: u32,
    ) -> RenderResult<()> {
        let pipelines =
            self.probe.prefilter.as_ref().ok_or_else(|| {
                RenderError::Other("probe: prefilter pipelines missing".to_string())
            })?;
        self.record_prefilter_ggx(cmd, pipelines, gpu.slots, plan, dst_mip);
        Ok(())
    }

    /// Record the mirror-mip copy and the pyramid reduction between the
    /// descriptors `slots` names. The capture and the destination must be in
    /// `UNORDERED_ACCESS`; both are left there.
    pub(in crate::directx) fn record_prefilter_pyramid(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        pipelines: &ProbePrefilterPipelines,
        slots: PrefilterSlots,
        capture: &ID3D12Resource,
        plan: &PrefilterPlan,
    ) {
        // SAFETY: the command list is in the recording state and the root signature is live.
        unsafe { cmd.SetComputeRootSignature(&pipelines.mip_root) };
        Self::dispatch_prefilter(
            cmd,
            &pipelines.kernels.mip0,
            gpu_slot(self, slots.mip0_pair),
            None,
            &plan.mip0_params(),
            plan.face_size(),
        );
        for mip in 1..plan.mips() {
            // Each level reads the one the previous dispatch wrote.
            uav_barrier(cmd, capture);
            Self::dispatch_prefilter(
                cmd,
                &pipelines.kernels.downsample,
                gpu_slot(self, slots.capture_uav_base + (mip - 1) as usize),
                None,
                &plan.downsample_params(mip),
                plan.mip_face_size(mip),
            );
        }
    }

    /// Record the GGX convolution producing destination mip `dst_mip` from
    /// the capture pyramid `slots` names. The capture must be readable by
    /// non-pixel shaders and the destination in `UNORDERED_ACCESS`. Nothing else
    /// writes that mip, so consecutive mips need no barrier between them.
    pub(in crate::directx) fn record_prefilter_ggx(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        pipelines: &ProbePrefilterPipelines,
        slots: PrefilterSlots,
        plan: &PrefilterPlan,
        dst_mip: u32,
    ) {
        // SAFETY: the command list is in the recording state and the root signature is live.
        unsafe { cmd.SetComputeRootSignature(&pipelines.ggx_root) };
        Self::dispatch_prefilter(
            cmd,
            &pipelines.kernels.ggx,
            gpu_slot(self, slots.cube_uav_base + dst_mip as usize),
            Some(gpu_slot(self, slots.capture_srv)),
            &plan.ggx_params(dst_mip),
            plan.mip_face_size(dst_mip),
        );
    }

    // Bind, push and dispatch one prefilter kernel over a `size`-square cube face,
    // six faces deep. The kernels bounds-guard against `dst_size`, so the
    // rounded-up remainder returns early. `srv_table` is the GGX kernel's sampled
    // capture; the mip kernels bind none.
    fn dispatch_prefilter(
        cmd: &ID3D12GraphicsCommandList,
        pso: &ID3D12PipelineState,
        uav_table: SrvSlot,
        srv_table: Option<SrvSlot>,
        params: &ProbePrefilterParams,
        size: u32,
    ) {
        let size = size.max(1);
        let [x, y, z] = PREFILTER_GROUP.groups([size, size, 6]);
        // SAFETY: the list is recording, and the caller's prefilter PSO is live for the call.
        unsafe { cmd.SetPipelineState(pso) };
        // SAFETY: the bound signature's root-constant count is derived from
        // `ProbePrefilterParams`, the same type `params` borrows for the call.
        unsafe { cmd.set_compute_root_constants(0, params) };
        match srv_table {
            Some(srv) => {
                // SAFETY: the GGX signature declares the sampled capture's table at 1, and the
                // capture's descriptor is live.
                unsafe { cmd.set_compute_srv_table(1, srv) };
                // SAFETY: the GGX signature declares the UAV table at 2, and its slots are live.
                unsafe { cmd.set_compute_srv_table(2, uav_table) };
            }
            None => {
                // SAFETY: the mip signature declares the UAV pair table at 1, and its slots are
                // live.
                unsafe { cmd.set_compute_srv_table(1, uav_table) };
            }
        }
        // SAFETY: the pipeline, constants and tables the kernel reads are bound above.
        unsafe { cmd.Dispatch(x, y, z) };
    }
}

// Root signature for the mirror-copy and downsample kernels: root constants
// plus one two-descriptor UAV table (the source mip, then the destination). The
// per-mip UAVs are contiguous in the heap, which is what lets one range cover the
// pair.
fn create_mip_root_signature(device: &ID3D12Device) -> RenderResult<ID3D12RootSignature> {
    use concinnity_engine::render::shader::programs::abi::probe::dx::mip;
    RootSig::new()
        .constants::<ProbePrefilterParams>(mip::PARAMS, Visibility::All)
        // The source mip and the destination after it.
        .uav_table(mip::SRC_MIP, 2, Visibility::All)
        .build(device, "probe prefilter mip root sig")
}

// Root signature for the GGX kernel: root constants, the capture pyramid, the
// destination mip, and a static trilinear clamp sampler for the fractional lod.
fn create_ggx_root_signature(device: &ID3D12Device) -> RenderResult<ID3D12RootSignature> {
    use Visibility::All;
    use concinnity_engine::render::shader::programs::abi::probe::dx::ggx;
    RootSig::new()
        .constants::<ProbePrefilterParams>(ggx::PARAMS, All)
        .srv_table(ggx::SRC_CUBE, 1, All)
        .uav_table(ggx::DST_MIP, 1, All)
        .static_sampler(SamplerState::LinearClamp, ggx::SRC_SAMPLER, All)
        .build(device, "probe prefilter ggx root sig")
}

/// All-mips TEXTURECUBE SRV, the shape a sampler reads.
pub(in crate::directx) fn write_cube_srv(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    mips: u32,
    srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: PROBE_CUBE_FORMAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            TextureCube: D3D12_TEXCUBE_SRV {
                MostDetailedMip: 0,
                MipLevels: mips,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    // SAFETY: the view descriptor and the resource it names are live for the call, and the
    // destination handle addresses a slot this context reserved for the view in a heap it owns.
    unsafe { device.CreateShaderResourceView(resource, Some(&raw const desc), srv_cpu) };
}

/// Order one dispatch's writes to `resource` before the next dispatch's reads.
pub(in crate::directx) fn uav_barrier(cmd: &ID3D12GraphicsCommandList, resource: &ID3D12Resource) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: com::borrowed(resource),
            }),
        },
    };
    // SAFETY: the command list is in the recording state, and the barrier and the resource it
    // borrows are live for the call.
    unsafe { cmd.ResourceBarrier(&[barrier]) };
}

fn cpu_slot(ctx: &DxContext, slot: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    // SAFETY: a property query on a live descriptor heap; it only reads.
    let base = unsafe {
        ctx.descriptors
            .srv_heap
            .GetCPUDescriptorHandleForHeapStart()
    };
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base.ptr + slot * ctx.descriptors.srv_descriptor_size,
    }
}

fn gpu_slot(ctx: &DxContext, slot: usize) -> SrvSlot {
    SrvSlot::at(
        &ctx.descriptors.srv_heap,
        ctx.descriptors.srv_descriptor_size,
        slot,
    )
}
