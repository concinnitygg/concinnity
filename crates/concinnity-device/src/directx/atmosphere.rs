//! The atmosphere for the D3D12 backend (see `concinnity_engine::render::environment::atmosphere`):
//! the tables, the compute pass that builds them, the haze pass that blends
//! the aerial volume over the opaque scene, and the sky pipeline that draws
//! the sky-view table behind it. The irradiance cube the last kernel writes
//! takes the environment's irradiance SRV slot, and the sky cube the
//! reflection prefilter convolves takes its prefilter slot, so every table
//! that reaches the environment's light reads the atmosphere's. Like every
//! texture the GPU writes, the tables and the cubes are committed resources.
//!
//! Every table and the cube rest readable by any shader stage; each kernel
//! opens its output for unordered access and closes it again inside the pass,
//! so nothing crosses the node boundary in a different state.
//!
//! Mirrors src/metal/atmosphere.rs and src/vulkan/atmosphere.rs.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::render::probe::radiance::FaceStorage;
use concinnity_engine::render::shader::programs::abi::atmosphere::{
    AERIAL_GROUP, SKY_CUBE_GROUP, SKY_VIEW_GROUP, TRANSMITTANCE_GROUP,
};
use concinnity_engine::render::uniforms::{DaylightBlock, FaceShading};
use std::cell::Cell;

use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::environment::atmosphere::{
    AERIAL_SIZE, AirTables, AtmosphereFrame, AtmosphereParams, AtmosphereSettings, AtmosphereView,
    IRRADIANCE_FACE, MULTISCATTER_SIZE, SKY_CUBE_FACE, SKY_CUBE_PLAN, SKY_VIEW_HEIGHT,
    SKY_VIEW_WIDTH, SkyCubeKey, SkyCubeSchedule, TRANSMITTANCE_HEIGHT, TRANSMITTANCE_WIDTH,
    TableReadiness,
};
use concinnity_engine::render::shader::programs::ShaderProgram;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::allocator::{DeviceAllocator, PooledBuffer};
use super::builtin_shaders::{
    AERIAL_PERSPECTIVE_FRAG, ATMOSPHERE_AERIAL, ATMOSPHERE_IRRADIANCE, ATMOSPHERE_MULTISCATTER,
    ATMOSPHERE_SKY_CUBE, ATMOSPHERE_SKY_VIEW, ATMOSPHERE_TRANSMITTANCE, CompileProgram,
    FULLSCREEN_VERT, SKY_ATMOSPHERE_FRAG,
};
use super::clouds::{CloudState, MarchInputs};
use super::com;
use super::context::{DxContext, align256};
use super::descriptor_slot::{DescriptorTables, SrvSlot};
use super::error::map_hresult;
use super::pipeline_env::DxPipelineEnv;
use super::probe_prefilter::{
    PrefilterKernels, PrefilterSlots, ProbePrefilterPipelines, typed_uav_load_supported,
    uav_barrier, write_cube_srv as write_mips_cube_srv, write_prefilter_views,
};
use super::probe_set::{CubeResource, create_cube_resource, write_cube_mip_uav};
use super::pso::{Blend, GraphicsPso, Raster, compute_pso};
use super::root_sig::{RootSig, SamplerState, Visibility};
use super::texture::{HDR_FORMAT, transition_barrier};

const TABLE_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
// The raymarch pass views the environment's irradiance cube as RGBA32F, so the
// atmosphere's matches it.
const CUBE_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R32G32B32A32_FLOAT;
const RESTING: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;

/// The heap slots the atmosphere owns: the four tables' SRVs (transmittance,
/// multiple scattering, sky view, aerial volume, contiguous so one table of
/// three covers the kernels' inputs) and five UAVs (the four tables and the
/// irradiance cube's faces).
pub(in crate::directx) const ATMOSPHERE_SRV_SLOTS: usize = 4;
/// See [`ATMOSPHERE_SRV_SLOTS`].
pub(in crate::directx) const ATMOSPHERE_UAV_SLOTS: usize = 5;
/// The heap slots the sky cube's convolution takes, laid out by
/// `PrefilterSlots::block`.
pub(in crate::directx) const SKY_CUBE_SLOTS: usize = PrefilterSlots::span(SKY_CUBE_PLAN.mips());

// The CPU and GPU handles of the atmosphere's heap slots, the environment's
// irradiance slot, and the main depth SRV the haze pass reads.
#[derive(Clone, Copy)]
pub(in crate::directx) struct AtmosphereSlots {
    pub srv_cpu: [D3D12_CPU_DESCRIPTOR_HANDLE; ATMOSPHERE_SRV_SLOTS],
    pub srv_gpu: [SrvSlot; ATMOSPHERE_SRV_SLOTS],
    pub uav_cpu: [D3D12_CPU_DESCRIPTOR_HANDLE; ATMOSPHERE_UAV_SLOTS],
    pub uav_gpu: [SrvSlot; ATMOSPHERE_UAV_SLOTS],
    pub irradiance_srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub depth_srv_gpu: SrvSlot,
}

// The air's pipelines, rebuilt together.
pub(in crate::directx) struct AtmospherePipelines {
    air: AirPipelines,
    // The sky cube's kernel and the kernels it convolves with.
    sky_cube: Option<(ID3D12PipelineState, PrefilterKernels)>,
    clouds: Option<super::clouds::CloudPipelines>,
}

// The table kernels, the sky behind the scene, and the aerial perspective
// over it.
struct AirPipelines {
    kernels: [ID3D12PipelineState; 5],
    sky: ID3D12PipelineState,
    aerial: ID3D12PipelineState,
}

// The air's pipelines over their root signatures, from the sources
// `hot_reload` selects. Init and a shader reload both build through it.
fn build_air_pipelines(
    env: &DxPipelineEnv,
    kernel_root_sig: &ID3D12RootSignature,
    sky_root_sig: &ID3D12RootSignature,
    aerial_root_sig: &ID3D12RootSignature,
    hot_reload: bool,
) -> RenderResult<AirPipelines> {
    Ok(AirPipelines {
        kernels: kernels(&env.device, kernel_root_sig, hot_reload)?,
        sky: super::sky::build_sky_pso(env, &SKY_ATMOSPHERE_FRAG, sky_root_sig, hot_reload)?,
        aerial: aerial_pso(&env.device, aerial_root_sig, env.msaa_samples, hot_reload)?,
    })
}

pub(in crate::directx) struct AtmosphereState {
    settings: AtmosphereSettings,
    // This frame's inputs; `None` leaves the passes out of the graph.
    pub(in crate::directx) frame: Option<AtmosphereFrame>,
    // The constants built from them for this frame's view, set while the frame
    // records.
    pub(in crate::directx) params: Cell<Option<AtmosphereParams>>,
    // Transmittance, multiple scattering, sky view, aerial volume.
    tables: [ID3D12Resource; 4],
    irradiance: ID3D12Resource,
    irradiance_srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    params_buffers: Vec<PooledBuffer>,
    params_ptrs: Vec<*mut u8>,
    srv_gpu: [SrvSlot; ATMOSPHERE_SRV_SLOTS],
    uav_gpu: [SrvSlot; ATMOSPHERE_UAV_SLOTS],
    depth_srv_gpu: SrvSlot,
    kernel_root_sig: ID3D12RootSignature,
    sky_root_sig: ID3D12RootSignature,
    aerial_root_sig: ID3D12RootSignature,
    air: AirPipelines,
    // `None` on a device that cannot load the capture's format through a
    // UAV, which the prefilter needs; the surfaces then reflect no sky.
    sky_cube: Option<SkyCube>,
    // The clouds, when the air has cloud layers.
    pub(in crate::directx) clouds: Option<CloudState>,
    // The ground the tables that depend on the air alone were built over.
    air_tables: AirTables,
    // The frames that recorded the tables, for work recorded outside the frame.
    readiness: TableReadiness,
}

/// The sky drawn into a capture cube and convolved by the reflection-probe
/// kernels into the cube whose SRV takes the environment's prefilter slot,
/// whenever the sky moves. Both cubes rest readable by any shader stage.
pub(in crate::directx) struct SkyCube {
    kernel: ID3D12PipelineState,
    prefilter: ProbePrefilterPipelines,
    capture: ID3D12Resource,
    cube: ID3D12Resource,
    slots: PrefilterSlots,
    prefilter_srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    schedule: Cell<SkyCubeSchedule>,
    // Whether this frame redraws the cube, planned when its constants are.
    redraw: Cell<bool>,
}

impl SkyCube {
    /// The two cubes and their descriptors in `slots`, the cube's SRV in the
    /// environment's prefilter slot `prefilter_srv_cpu`. `None` when the
    /// device cannot run the prefilter.
    pub(in crate::directx) fn new(
        device: &ID3D12Device,
        slots: PrefilterSlots,
        cpu: impl Fn(usize) -> D3D12_CPU_DESCRIPTOR_HANDLE,
        prefilter_srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
        hot_reload: bool,
    ) -> RenderResult<Option<Self>> {
        if !typed_uav_load_supported(device) {
            return Ok(None);
        }
        let cube_resource = |label: &'static str| {
            create_cube_resource(
                device,
                CubeResource {
                    face_size: SKY_CUBE_PLAN.face_size(),
                    mips: SKY_CUBE_PLAN.mips(),
                    cubes: 1,
                    state: RESTING,
                    render_target: false,
                    label,
                },
            )
        };
        let capture = cube_resource("atmosphere sky capture")?;
        let cube = cube_resource("atmosphere sky cube")?;
        let mips = SKY_CUBE_PLAN.mips();
        write_prefilter_views(device, slots, cpu, &capture, mips, |mip, handle| {
            write_cube_mip_uav(device, &cube, 0, mip, handle);
        });
        write_mips_cube_srv(device, &cube, mips, prefilter_srv_cpu);
        let kernel_root_sig = kernel_root_sig(device)?;
        Ok(Some(Self {
            kernel: kernel(device, &kernel_root_sig, &ATMOSPHERE_SKY_CUBE, hot_reload)?,
            prefilter: ProbePrefilterPipelines::new(device, hot_reload)?,
            capture,
            cube,
            slots,
            prefilter_srv_cpu,
            schedule: Cell::new(SkyCubeSchedule::default()),
            redraw: Cell::new(false),
        }))
    }
}

fn create_texture(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    label: &str,
) -> RenderResult<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: the create descriptor and every pointer it borrows are live for the call, and the
    // new COM object lands in a binding that owns it.
    unsafe {
        device.CreateCommittedResource(
            &raw const heap,
            D3D12_HEAP_FLAG_NONE,
            desc,
            RESTING,
            None,
            &raw mut out,
        )
    }
    .map_err(|e| map_hresult(e.code(), &format!("create atmosphere {label}")))?;
    out.ok_or_else(|| RenderError::Other(format!("create atmosphere {label} returned None")))
}

fn table_desc(extent: [u32; 3]) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: if extent[2] > 1 {
            D3D12_RESOURCE_DIMENSION_TEXTURE3D
        } else {
            D3D12_RESOURCE_DIMENSION_TEXTURE2D
        },
        Width: u64::from(extent[0]),
        Height: extent[1],
        DepthOrArraySize: u16::saturating_from(extent[2]),
        MipLevels: 1,
        Format: TABLE_FORMAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

// SRV + UAV of one table.
fn write_table_views(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    volume: bool,
    srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    uav_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let srv = if volume {
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: TABLE_FORMAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    ResourceMinLODClamp: 0.0,
                },
            },
        }
    } else {
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: TABLE_FORMAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        }
    };
    let uav = if volume {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: TABLE_FORMAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV {
                    MipSlice: 0,
                    FirstWSlice: 0,
                    WSize: AERIAL_SIZE,
                },
            },
        }
    } else {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: TABLE_FORMAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV {
                    MipSlice: 0,
                    PlaneSlice: 0,
                },
            },
        }
    };
    // SAFETY: `srv` and `resource` are live for the call, and `srv_cpu` addresses a slot this
    // context reserved in a heap it owns.
    unsafe { device.CreateShaderResourceView(resource, Some(&raw const srv), srv_cpu) };
    // SAFETY: `uav` and `resource` are live for the call, and `uav_cpu` is another reserved slot
    // in that same owned heap.
    unsafe { device.CreateUnorderedAccessView(resource, None, Some(&raw const uav), uav_cpu) };
}

// The irradiance cube's SRV, at `srv_cpu`.
fn write_cube_srv(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: CUBE_FORMAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            TextureCube: D3D12_TEXCUBE_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    // SAFETY: the view descriptor and the resource it names are live for the call, and the
    // destination handle addresses a slot this context reserved in a heap it owns.
    unsafe { device.CreateShaderResourceView(resource, Some(&raw const srv), srv_cpu) };
}

// The irradiance cube: its cube SRV in the environment's slot and a UAV over
// its six faces.
fn write_cube_views(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    uav_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    write_cube_srv(device, resource, srv_cpu);
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: CUBE_FORMAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                MipSlice: 0,
                FirstArraySlice: 0,
                ArraySize: 6,
                PlaneSlice: 0,
            },
        },
    };
    // SAFETY: as `write_cube_srv`.
    unsafe { device.CreateUnorderedAccessView(resource, None, Some(&raw const uav), uav_cpu) };
}

// The kernels' root signature:
//   [0] root CBV   AtmosphereParams
//   [1] table      transmittance, multiple scattering, sky view
//   [2] table      the table the kernel writes
//   [3] table      the clouds' panorama the cubes are drawn behind
// A static linear-clamp sampler.
fn kernel_root_sig(device: &ID3D12Device) -> RenderResult<ID3D12RootSignature> {
    use concinnity_engine::render::shader::programs::abi::atmosphere::dx::kernel;
    RootSig::new()
        .cbv(kernel::ATMOSPHERE, Visibility::All)
        .srv_table(kernel::TRANSMITTANCE, 3, Visibility::All)
        .uav_table(kernel::OUTPUT, 1, Visibility::All)
        .srv_table(kernel::CLOUD_PANORAMA, 1, Visibility::All)
        .static_sampler(
            SamplerState::LinearClamp,
            kernel::LUT_SAMPLER,
            Visibility::All,
        )
        .build(device, "atmosphere kernel root sig")
}

// The atmosphere sky's root signature:
//   [0] root CBV   ViewUniforms of the pass it completes
//   [1] root CBV   AtmosphereParams
//   [2] table      the sky-view table
// A static linear-clamp sampler.
fn sky_root_sig(device: &ID3D12Device) -> RenderResult<ID3D12RootSignature> {
    use concinnity_engine::render::shader::programs::abi::atmosphere::dx::sky;
    RootSig::new()
        .cbv(sky::VIEW, Visibility::All)
        .cbv(sky::ATMOSPHERE, Visibility::Pixel)
        .srv_table(sky::SKY_VIEW, 1, Visibility::Pixel)
        .static_sampler(
            SamplerState::LinearClamp,
            sky::LUT_SAMPLER,
            Visibility::Pixel,
        )
        .build(device, "atmosphere sky root sig")
}

// The haze pass's root signature:
//   [0] root CBV   AtmosphereParams
//   [1] table      scene depth
//   [2] table      aerial volume
//   [3] table      transmittance and multiple scattering
// A static linear-clamp sampler.
fn aerial_root_sig(device: &ID3D12Device) -> RenderResult<ID3D12RootSignature> {
    use concinnity_engine::render::shader::programs::abi::atmosphere::dx::aerial;
    RootSig::new()
        .cbv(aerial::ATMOSPHERE, Visibility::Pixel)
        .srv_table(aerial::SCENE_DEPTH, 1, Visibility::Pixel)
        .srv_table(aerial::AERIAL_VOLUME, 1, Visibility::Pixel)
        .srv_table(aerial::TRANSMITTANCE, 2, Visibility::Pixel)
        .static_sampler(
            SamplerState::LinearClamp,
            aerial::LUT_SAMPLER,
            Visibility::Pixel,
        )
        .build(device, "aerial perspective root sig")
}

fn kernel(
    device: &ID3D12Device,
    root_sig: &ID3D12RootSignature,
    program: &ShaderProgram,
    hot_reload: bool,
) -> RenderResult<ID3D12PipelineState> {
    compute_pso(
        device,
        root_sig,
        &program.compile(hot_reload)?,
        program.label,
    )
}

fn kernels(
    device: &ID3D12Device,
    root_sig: &ID3D12RootSignature,
    hot_reload: bool,
) -> RenderResult<[ID3D12PipelineState; 5]> {
    Ok([
        kernel(device, root_sig, &ATMOSPHERE_TRANSMITTANCE, hot_reload)?,
        kernel(device, root_sig, &ATMOSPHERE_MULTISCATTER, hot_reload)?,
        kernel(device, root_sig, &ATMOSPHERE_SKY_VIEW, hot_reload)?,
        kernel(device, root_sig, &ATMOSPHERE_AERIAL, hot_reload)?,
        kernel(device, root_sig, &ATMOSPHERE_IRRADIANCE, hot_reload)?,
    ])
}

// `(in-scatter, 1 - T)` over the resolved scene -> `scene * T + in-scatter`.
fn aerial_pso(
    device: &ID3D12Device,
    root_sig: &ID3D12RootSignature,
    msaa_samples: u32,
    hot_reload: bool,
) -> RenderResult<ID3D12PipelineState> {
    let vs = FULLSCREEN_VERT.compile(hot_reload)?;
    let ps = AERIAL_PERSPECTIVE_FRAG
        .at(msaa_samples > 1)
        .compile(hot_reload)?;
    GraphicsPso::fullscreen(root_sig, &vs, &ps, HDR_FORMAT, Blend::PremultipliedOver)
        .raster(Raster {
            depth_clip: false,
            ..Raster::default()
        })
        .build(device, "aerial perspective")
}

impl AtmosphereState {
    // The tables, pipelines and parameter ring, and the irradiance cube,
    // whose SRV replaces the environment's in its slot.
    #[expect(
        clippy::large_types_passed_by_value,
        reason = "stored, so a borrow would only add a copy"
    )]
    pub(in crate::directx) fn new(
        alloc: &DeviceAllocator,
        settings: AtmosphereSettings,
        slots: AtmosphereSlots,
        sky_cube: Option<SkyCube>,
        clouds: Option<CloudState>,
        env: &DxPipelineEnv,
        hot_reload: bool,
    ) -> RenderResult<Self> {
        let device = alloc.device();
        let extents = [
            [TRANSMITTANCE_WIDTH, TRANSMITTANCE_HEIGHT, 1],
            [MULTISCATTER_SIZE, MULTISCATTER_SIZE, 1],
            [SKY_VIEW_WIDTH, SKY_VIEW_HEIGHT, 1],
            [AERIAL_SIZE, AERIAL_SIZE, AERIAL_SIZE],
        ];
        let labels = [
            "transmittance",
            "multiple scattering",
            "sky view",
            "aerial volume",
        ];
        let mut tables = Vec::with_capacity(4);
        for (i, extent) in extents.iter().enumerate() {
            let table = create_texture(device, &table_desc(*extent), labels[i])?;
            write_table_views(
                device,
                &table,
                extent[2] > 1,
                slots.srv_cpu[i],
                slots.uav_cpu[i],
            );
            tables.push(table);
        }
        let tables: [ID3D12Resource; 4] = tables
            .try_into()
            .map_err(|_| RenderError::Other("atmosphere: four tables".into()))?;
        let irradiance = create_texture(
            device,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(IRRADIANCE_FACE),
                Height: IRRADIANCE_FACE,
                DepthOrArraySize: 6,
                MipLevels: 1,
                Format: CUBE_FORMAT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            "irradiance cube",
        )?;
        write_cube_views(
            device,
            &irradiance,
            slots.irradiance_srv_cpu,
            slots.uav_cpu[4],
        );

        let size = align256(size_of::<AtmosphereParams>() as u64);
        let mut params_buffers = Vec::new();
        let mut params_ptrs = Vec::new();
        for _ in 0..alloc.frames_in_flight() {
            let buf = alloc.alloc_buffer(
                size,
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )?;
            let mut ptr = std::ptr::null_mut::<std::ffi::c_void>();
            // SAFETY: the resource is a live CPU-visible buffer, and the out-parameter is a live
            // local that receives the mapping.
            unsafe { buf.Map(0, None, Some(&raw mut ptr)) }
                .map_err(|e| map_hresult(e.code(), "map atmosphere params"))?;
            params_ptrs.push(ptr.cast::<u8>());
            params_buffers.push(buf);
        }

        let kernel_root_sig = kernel_root_sig(device)?;
        let sky_root_sig = sky_root_sig(device)?;
        let aerial_root_sig = aerial_root_sig(device)?;
        let air = env.checked(build_air_pipelines(
            env,
            &kernel_root_sig,
            &sky_root_sig,
            &aerial_root_sig,
            hot_reload,
        ))?;
        Ok(Self {
            settings,
            frame: None,
            params: Cell::new(None),
            tables,
            irradiance,
            irradiance_srv_cpu: slots.irradiance_srv_cpu,
            params_buffers,
            params_ptrs,
            srv_gpu: slots.srv_gpu,
            uav_gpu: slots.uav_gpu,
            depth_srv_gpu: slots.depth_srv_gpu,
            kernel_root_sig,
            sky_root_sig,
            aerial_root_sig,
            air,
            sky_cube,
            clouds,
            air_tables: AirTables::default(),
            readiness: TableReadiness::default(),
        })
    }

    // The irradiance cube, for a pass that views it in its own slots.
    pub(in crate::directx) fn irradiance(&self) -> &ID3D12Resource {
        &self.irradiance
    }

    // The prefiltered sky cube and its mip count, for a pass that views it in
    // its own slots; `None` when the device has none.
    pub(in crate::directx) fn prefilter(&self) -> Option<(&ID3D12Resource, u32)> {
        self.sky_cube
            .as_ref()
            .map(|c| (&c.cube, SKY_CUBE_PLAN.mips()))
    }

    // Write the cubes' SRVs back into the environment's slots, after an
    // environment reload wrote the map's there.
    pub(in crate::directx) fn reclaim_environment_slots(&self, device: &ID3D12Device) {
        write_cube_srv(device, &self.irradiance, self.irradiance_srv_cpu);
        if let Some(c) = &self.sky_cube {
            write_mips_cube_srv(device, &c.cube, SKY_CUBE_PLAN.mips(), c.prefilter_srv_cpu);
        }
    }

    // The air's kernels, sky and aerial pipelines, the sky cube's kernels and
    // the clouds', rebuilt from the current sources over the live root
    // signatures.
    pub(in crate::directx) fn build_pipelines(
        &self,
        env: &DxPipelineEnv,
        hot_reload: bool,
    ) -> RenderResult<AtmospherePipelines> {
        Ok(AtmospherePipelines {
            air: build_air_pipelines(
                env,
                &self.kernel_root_sig,
                &self.sky_root_sig,
                &self.aerial_root_sig,
                hot_reload,
            )?,
            sky_cube: self
                .sky_cube
                .as_ref()
                .map(|cube| -> RenderResult<_> {
                    Ok((
                        kernel(
                            &env.device,
                            &self.kernel_root_sig,
                            &ATMOSPHERE_SKY_CUBE,
                            hot_reload,
                        )?,
                        cube.prefilter.build_kernels(&env.device, hot_reload)?,
                    ))
                })
                .transpose()?,
            clouds: self
                .clouds
                .as_ref()
                .map(|c| c.build_pipelines(env, hot_reload))
                .transpose()?,
        })
    }

    // Install rebuilt pipelines; the tables and the sky cube are rebuilt with
    // the new kernels.
    pub(in crate::directx) fn swap_pipelines(&mut self, p: AtmospherePipelines) {
        self.air = p.air;
        if let (Some(cube), Some((kernel, prefilter))) = (self.sky_cube.as_mut(), p.sky_cube) {
            cube.kernel = kernel;
            cube.prefilter.kernels = prefilter;
            cube.schedule.get_mut().reset();
        }
        if let (Some(clouds), Some(pipelines)) = (self.clouds.as_mut(), p.clouds) {
            clouds.swap_pipelines(pipelines);
        }
        self.air_tables.invalidate();
    }

    fn params_gva(&self, frame_idx: usize) -> Option<u64> {
        self.params_buffers.get(frame_idx).map(|b| com::gpu_va(b))
    }

    // What the transparent pass hazes through in frame slot `frame_idx`: this
    // frame's constant block and the table of the four tables' SRVs, once a
    // frame carries the atmosphere's inputs.
    pub(in crate::directx) fn transparent_air(&self, frame_idx: usize) -> Option<(u64, SrvSlot)> {
        self.frame.as_ref()?;
        Some((self.params_gva(frame_idx)?, self.srv_gpu[0]))
    }

    // What the clouds' march reads of the atmosphere in frame slot
    // `frame_idx`.
    pub(in crate::directx) fn cloud_inputs(&self, frame_idx: usize) -> Option<MarchInputs> {
        Some(MarchInputs {
            atmo_params_gva: self.params_gva(frame_idx)?,
            depth_srv: self.depth_srv_gpu,
            aerial_srv: self.srv_gpu[3],
            tables_srv: self.srv_gpu[0],
            sky_view_srv: self.srv_gpu[2],
        })
    }
}

impl DxContext {
    // This frame's atmosphere constants for `view`, written into the frame
    // slot's ring.
    pub(in crate::directx) fn prepare_atmosphere(&self, frame_idx: usize, view: AtmosphereView) {
        let Some(atmo) = self.atmosphere.as_ref() else {
            return;
        };
        let params = atmo
            .frame
            .map(|f| AtmosphereParams::new(&atmo.settings, &f, &view));
        atmo.params.set(params);
        if let Some(cube) = &atmo.sky_cube {
            let mut schedule = cube.schedule.get();
            cube.redraw.set(atmo.frame.is_some_and(|f| {
                schedule.plan(SkyCubeKey::new(&atmo.settings, &f, &view.sky_rot))
            }));
            cube.schedule.set(schedule);
        }
        if let (Some(params), Some(&ptr)) = (params, atmo.params_ptrs.get(frame_idx)) {
            // SAFETY: the destination is the persistent mapping of an UPLOAD-heap constant buffer
            // init sized for this block, and the source is a separate live value.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (&raw const params).cast::<u8>(),
                    ptr,
                    size_of::<AtmosphereParams>(),
                );
            }
        }
        if let Some(clouds) = &atmo.clouds {
            clouds.prepare(&atmo.settings, atmo.frame.as_ref(), &view, frame_idx);
        }
    }

    // March the clouds into their target.
    pub(in crate::directx) fn encode_atmosphere_clouds(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        frame_idx: usize,
    ) {
        let Some(atmo) = self.atmosphere.as_ref() else {
            return;
        };
        if let (Some(clouds), Some(inputs)) = (&atmo.clouds, atmo.cloud_inputs(frame_idx)) {
            self.encode_clouds(cmd, clouds, inputs, frame_idx);
        }
    }

    // Blend the clouds over the hazed scene.
    pub(in crate::directx) fn encode_atmosphere_cloud_composite(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        frame_idx: usize,
    ) {
        let Some(atmo) = self.atmosphere.as_ref() else {
            return;
        };
        if let Some(clouds) = &atmo.clouds {
            self.encode_cloud_composite(cmd, clouds, atmo.depth_srv_gpu, frame_idx);
        }
    }

    // Build this frame's tables: the sky view, the aerial volume and the
    // irradiance cube, after the transmittance and multiple-scattering tables
    // when the ground they are built over has changed; then this frame's steps
    // of the sky cube.
    pub(in crate::directx) fn encode_atmosphere(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        frame_idx: usize,
    ) {
        let Some(atmo) = self.atmosphere.as_ref() else {
            return;
        };
        let Some(params_gva) = atmo.params_gva(frame_idx) else {
            return;
        };
        let ground = atmo.params.get().map_or(0.0, |p| p.radii[0]);
        let open = |r: &ID3D12Resource| {
            transition_barrier(r, RESTING, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
        };
        let close = |r: &ID3D12Resource| {
            transition_barrier(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, RESTING)
        };
        let dispatch = |k: usize, groups: [u32; 3]| {
            // SAFETY: the command list is recording and `atmo.air.kernels[k]` is a PSO the atmosphere
            // owns for as long as it records.
            unsafe { cmd.SetPipelineState(&atmo.air.kernels[k]) };
            // SAFETY: the kernel root signature bound below declares table 2, and the UAV slot
            // lives in the shader-visible heap set alongside it.
            unsafe { cmd.set_compute_srv_table(2, atmo.uav_gpu[k]) };
            // SAFETY: the pipeline, root signature and tables this dispatch reads were all bound
            // just above.
            unsafe { cmd.Dispatch(groups[0], groups[1], groups[2]) };
        };
        let [transmittance, multiscatter, sky_view, aerial] = &atmo.tables;
        atmo.readiness.note_recorded();
        // SAFETY: the command list is recording and the kernel root signature is owned by `atmo`.
        unsafe { cmd.SetComputeRootSignature(&atmo.kernel_root_sig) };
        // SAFETY: the descriptor heap is owned by `self.descriptors` and outlives the frame.
        unsafe { cmd.SetDescriptorHeaps(&[Some(self.descriptors.srv_heap.clone())]) };
        // SAFETY: `params_gva` addresses this frame's live constant buffer, and root parameter 0
        // is a CBV in the kernel root signature bound above.
        unsafe { cmd.SetComputeRootConstantBufferView(0, params_gva) };
        // SAFETY: table 1 of the bound root signature takes the table inputs, which live in the
        // heap set above.
        unsafe { cmd.set_compute_srv_table(1, atmo.srv_gpu[0]) };
        if atmo.air_tables.take_rebuild(ground) {
            // SAFETY: the transmittance table rests in `RESTING` and is owned by `atmo`.
            unsafe { cmd.ResourceBarrier(&[open(transmittance)]) };
            dispatch(
                0,
                TRANSMITTANCE_GROUP.groups_2d([TRANSMITTANCE_WIDTH, TRANSMITTANCE_HEIGHT]),
            );
            // SAFETY: transmittance was opened for unordered access above; multiscatter rests in
            // `RESTING`.
            unsafe { cmd.ResourceBarrier(&[close(transmittance), open(multiscatter)]) };
            dispatch(1, [MULTISCATTER_SIZE, MULTISCATTER_SIZE, 1]);
            // SAFETY: multiscatter was opened for unordered access by the barrier above.
            unsafe { cmd.ResourceBarrier(&[close(multiscatter)]) };
        }
        // SAFETY: the sky-view and aerial tables rest in `RESTING` and are owned by `atmo`.
        unsafe { cmd.ResourceBarrier(&[open(sky_view), open(aerial)]) };
        dispatch(
            2,
            SKY_VIEW_GROUP.groups_2d([SKY_VIEW_WIDTH, SKY_VIEW_HEIGHT]),
        );
        dispatch(3, AERIAL_GROUP.groups_2d([AERIAL_SIZE, AERIAL_SIZE]));
        // SAFETY: sky view and aerial were opened above; the irradiance cube rests in `RESTING`.
        unsafe { cmd.ResourceBarrier(&[close(sky_view), close(aerial), open(&atmo.irradiance)]) };
        // The clouds' maps, behind the aerial volume they read, under their own
        // root signature; the kernels' is bound again after them. Without
        // clouds the panorama is never read, and the sky view holds its table.
        let panorama = match (&atmo.clouds, atmo.cloud_inputs(frame_idx)) {
            (Some(clouds), Some(inputs)) => {
                clouds.encode_maps(cmd, inputs, frame_idx);
                // SAFETY: the kernel root signature is owned by `atmo`.
                unsafe { cmd.SetComputeRootSignature(&atmo.kernel_root_sig) };
                // SAFETY: `params_gva` addresses this frame's live constant buffer at parameter 0.
                unsafe { cmd.SetComputeRootConstantBufferView(0, params_gva) };
                // SAFETY: table 1 takes the table inputs, which live in the bound heap.
                unsafe { cmd.set_compute_srv_table(1, atmo.srv_gpu[0]) };
                clouds.panorama_srv()
            }
            _ => atmo.srv_gpu[2],
        };
        // SAFETY: table 3 of the kernel root signature takes the panorama's slot in the bound heap.
        unsafe { cmd.set_compute_srv_table(3, panorama) };
        dispatch(4, [1, 1, 1]);
        // SAFETY: the irradiance cube was opened for unordered access by the barrier above.
        unsafe { cmd.ResourceBarrier(&[close(&atmo.irradiance)]) };
        if let Some(cube) = &atmo.sky_cube {
            self.encode_sky_cube(cmd, cube);
        }
    }

    // This frame's redraw of the sky cube, if any: the sky drawn into the
    // capture's top mip, the mirror copy and the pyramid, then every GGX mip.
    // Both are open for unordered access only while they are written.
    fn encode_sky_cube(&self, cmd: &ID3D12GraphicsCommandList, cube: &SkyCube) {
        if !cube.redraw.get() {
            return;
        }
        let open = |r: &ID3D12Resource| {
            transition_barrier(r, RESTING, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
        };
        let close = |r: &ID3D12Resource| {
            transition_barrier(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, RESTING)
        };
        let [x, y, z] = SKY_CUBE_GROUP.groups([SKY_CUBE_FACE, SKY_CUBE_FACE, 6]);
        // SAFETY: the command list is recording, and the capture and cube rest in `RESTING`.
        unsafe { cmd.ResourceBarrier(&[open(&cube.capture), open(&cube.cube)]) };
        // SAFETY: the sky-cube kernel is owned by `cube`, which outlives the recording.
        unsafe { cmd.SetPipelineState(&cube.kernel) };
        let capture_uav = self.descriptors.slot_gpu(cube.slots.capture_uav_base);
        // SAFETY: the atmosphere's kernel root signature is still bound and declares table 2;
        // the capture UAV slot is live in the shader-visible heap.
        unsafe { cmd.set_compute_srv_table(2, capture_uav) };
        // SAFETY: the constants and table inputs are still bound from the atmosphere's kernels,
        // and the capture UAV table was set just above.
        unsafe { cmd.Dispatch(x, y, z) };
        uav_barrier(cmd, &cube.capture);
        self.record_prefilter_pyramid(
            cmd,
            &cube.prefilter,
            cube.slots,
            &cube.capture,
            &SKY_CUBE_PLAN,
        );
        // SAFETY: the capture was opened for unordered access by the barrier above.
        unsafe { cmd.ResourceBarrier(&[close(&cube.capture)]) };
        for mip in 1..SKY_CUBE_PLAN.mips() {
            self.record_prefilter_ggx(cmd, &cube.prefilter, cube.slots, &SKY_CUBE_PLAN, mip);
        }
        // SAFETY: the cube was opened for unordered access by the barrier above.
        unsafe { cmd.ResourceBarrier(&[close(&cube.cube)]) };
    }

    // Blend the air in front of each opaque surface over the resolved scene.
    pub(in crate::directx) fn encode_aerial_perspective(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        frame_idx: usize,
    ) {
        let Some(atmo) = self.atmosphere.as_ref() else {
            return;
        };
        let Some(params_gva) = atmo.params_gva(frame_idx) else {
            return;
        };
        // The scene spine and the main depth are graph resources: the executor
        // has put the scene in RENDER_TARGET and the depth in a shader-resource
        // state for this pass.
        let scene_rtv = self.hdr_scene_rtv();
        let w = self.targets.extent.render_width;
        let h = self.targets.extent.render_height;
        let viewport = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: w as f32,
            Height: h as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let scissor = RECT {
            left: 0,
            top: 0,
            right: i32::saturating_from(w),
            bottom: i32::saturating_from(h),
        };
        // SAFETY: the command list is recording, and `scene_rtv` is a live descriptor the
        // executor has put in RENDER_TARGET for this pass.
        unsafe { cmd.OMSetRenderTargets(1, Some(&raw const scene_rtv), false, None) };
        // SAFETY: the viewport slice is a local that outlives the call.
        unsafe { cmd.RSSetViewports(&[viewport]) };
        // SAFETY: the scissor slice is a local that outlives the call.
        unsafe { cmd.RSSetScissorRects(&[scissor]) };
        // SAFETY: setting the topology only needs a recording command list.
        unsafe { cmd.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST) };
        // SAFETY: the aerial PSO is owned by `atmo` and outlives the recording.
        unsafe { cmd.SetPipelineState(&atmo.air.aerial) };
        // SAFETY: the aerial root signature is owned by `atmo` and matches the PSO set above.
        unsafe { cmd.SetGraphicsRootSignature(&atmo.aerial_root_sig) };
        // SAFETY: the descriptor heap is owned by `self.descriptors` and outlives the frame.
        unsafe { cmd.SetDescriptorHeaps(&[Some(self.descriptors.srv_heap.clone())]) };
        // SAFETY: `params_gva` addresses this frame's live constant buffer, and root parameter 0
        // of the aerial root signature is a CBV.
        unsafe { cmd.SetGraphicsRootConstantBufferView(0, params_gva) };
        // SAFETY: the depth SRV slot lives in the heap set above, and the executor has put the
        // depth in a shader-resource state.
        unsafe { cmd.set_graphics_srv_table(1, atmo.depth_srv_gpu) };
        // SAFETY: the aerial volume's SRV slot lives in the heap set above.
        unsafe { cmd.set_graphics_srv_table(2, atmo.srv_gpu[3]) };
        // SAFETY: the transmittance and multiple-scattering SRVs sit next to each other in the
        // heap set above, so the table starting at the first covers both.
        unsafe { cmd.set_graphics_srv_table(3, atmo.srv_gpu[0]) };
        // SAFETY: the target, pipeline, root signature and every table the draw reads are bound
        // above.
        unsafe { cmd.DrawInstanced(3, 1, 0, 0) };
    }

    // Draw the atmosphere's sky in place of the environment map's, when a
    // frame has carried its inputs. `false` leaves the caller to draw the map.
    pub(in crate::directx) fn encode_atmosphere_sky(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        view_gva: u64,
        frame_idx: usize,
    ) -> bool {
        let Some(atmo) = self.atmosphere.as_ref() else {
            return false;
        };
        let Some(params_gva) = atmo.params.get().and_then(|_| atmo.params_gva(frame_idx)) else {
            return false;
        };
        // SAFETY: the command list is recording, and the sky PSO is owned by `atmo`.
        unsafe { cmd.SetPipelineState(&atmo.air.sky) };
        // SAFETY: the sky root signature is owned by `atmo` and declares the two CBVs and the
        // table set below.
        unsafe { cmd.SetGraphicsRootSignature(&atmo.sky_root_sig) };
        // SAFETY: `view_gva` is the caller's live view block, bound to the CBV at parameter 0.
        unsafe { cmd.SetGraphicsRootConstantBufferView(0, view_gva) };
        // SAFETY: `params_gva` addresses this frame's live atmosphere constants at parameter 1.
        unsafe { cmd.SetGraphicsRootConstantBufferView(1, params_gva) };
        // SAFETY: the CBV/SRV/UAV heap is already set, and the sky-view table slot lives in it.
        unsafe { cmd.set_graphics_srv_table(2, atmo.srv_gpu[2]) };
        // SAFETY: setting the topology only needs a recording command list.
        unsafe { cmd.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST) };
        // SAFETY: the pipeline, root signature, constants and table the draw reads are bound above.
        unsafe { cmd.DrawInstanced(3, 1, 0, 0) };
        self.inc_draw_calls(1);
        true
    }

    // The view block's `irradiance` lane.
    pub(in crate::directx) fn irradiance_lane(&self) -> f32 {
        concinnity_engine::render::environment::sky::irradiance_lane(
            self.scene.env_map.prefilter_mip_count > 0,
            self.atmosphere.is_some(),
        )
    }

    // How a probe face or mirror is shaded at `elapsed` seconds under the
    // bound IBL, written at `storage`'s scale and lit by `daylight`.
    pub(in crate::directx) fn face_shading(
        &self,
        elapsed: f32,
        storage: FaceStorage,
        daylight: &DaylightBlock,
    ) -> FaceShading {
        self.state.view.face_shading(
            elapsed,
            self.scene.env_map.prefilter_mip_count,
            self.irradiance_lane(),
            storage,
            daylight,
        )
    }

    // Whether work recorded outside the frame graph, such as a probe face,
    // reads tables this atmosphere has written. Always true without one.
    pub(in crate::directx) fn atmosphere_tables_ready(&self) -> bool {
        self.atmosphere
            .as_ref()
            .is_none_or(|atmo| atmo.readiness.ready(self.hw.frames()))
    }
}
