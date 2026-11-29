//! The simulated ocean on Metal (see `concinnity_engine::environment::water::ocean`):
//! the cascade arrays the water draw samples, and the `WaterSim` node that
//! fills them each frame from the shared `water_fft.hlsl` kernels. Every
//! resource here is device-created and hazard-tracked, and the kernels run
//! in one serial compute encoder, so each dispatch sees the last one's writes.
//! The foam buffer outlives frames; the next frame's node waits for this
//! one's through `graph_events::plan_frame`.
#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_engine::environment::water::ocean::OceanPlan;
use concinnity_engine::environment::water::ocean::initial::initial_spectrum;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::environment::water::ocean_steps::{
    OceanArrayShape, OceanKernel, OceanSchedule, OceanStep,
};
use concinnity_engine::render::render_graph::PassId;
use concinnity_engine::render::shader::programs::abi::group::ThreadGroup;
use concinnity_engine::render::shader::programs::abi::ocean::metal as ocean;
use concinnity_engine::render::shader::programs::abi::ocean::{FFT_GROUP, MIP_GROUP};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, ns_string};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLComputePassDescriptor, MTLComputePipelineState, MTLDevice,
    MTLPixelFormat, MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor,
    MTLSamplerMinMagFilter, MTLSamplerMipFilter, MTLSamplerState, MTLStorageMode, MTLTexture,
    MTLTextureType, MTLTextureUsage,
};

use super::builtin_shaders::{
    WATER_FFT_COLUMNS, WATER_FFT_COLUMNS_FOAM, WATER_FFT_ROWS, WATER_MIP, compute_pipeline,
};
use super::context::MtlContext;
use super::descriptors::TextureDesc;
use super::dispatch::dispatch_groups;
use super::encode::ComputeEncode;
use super::error::allocation_failed;
use super::scoped_encoder::ScopedEncoder;
use super::water_wake::{WakeSim, stand_in_field};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Kernel = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

const CASCADE_FORMAT: MTLPixelFormat = MTLPixelFormat::RGBA16Float;

// Slots pinned by `water_fft.hlsl`'s registers.
const PARAMS_INDEX: usize = ocean::PARAMS.index;
const SPECTRUM_INDEX: usize = ocean::SPECTRUM.index;
const ROWS_INDEX: usize = ocean::ROWS.index;
const FOAM_INDEX: usize = ocean::FOAM.index;
const SRC_DISPLACEMENT_INDEX: usize = ocean::SRC_DISPLACEMENT.index;
const SRC_SLOPES_INDEX: usize = ocean::SRC_SLOPES.index;
const DST_DISPLACEMENT_INDEX: usize = ocean::DST_DISPLACEMENT.index;
const DST_SLOPES_INDEX: usize = ocean::DST_SLOPES.index;

// What the water draw samples: both cascade arrays, the wake's field (a
// stand-in where none runs) and their sampler.
pub(in crate::metal) struct OceanArrays {
    pub(in crate::metal) displacement: Texture,
    pub(in crate::metal) slopes: Texture,
    pub(in crate::metal) wake: Texture,
    pub(in crate::metal) sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
}

// The world's simulated oceans, or a stand-in pair of arrays for a world
// whose water is all summed, which the water draw binds and never samples.
pub(in crate::metal) struct OceanSim {
    pub(in crate::metal) arrays: OceanArrays,
    kernels: Option<OceanKernels>,
    // The wake a planet sea runs, `Some` when the plan asks for one.
    wake: Option<WakeSim>,
}

struct OceanKernels {
    schedule: OceanSchedule,
    rows: Kernel,
    columns: Kernel,
    // The columns kernel that also steps the foam, for a whitecapping sea.
    columns_foam: Kernel,
    mip: Kernel,
    // Every layer's initial spectrum, layer after layer.
    spectrum: Buffer,
    // Every layer's row transforms, two float4 per texel.
    row_data: Buffer,
    // Every layer's foam, one float per texel, kept across frames.
    foam: Buffer,
    // One view per mip level of each array, every layer.
    displacement_mips: Vec<Texture>,
    slope_mips: Vec<Texture>,
}

impl OceanKernels {
    // The pipeline that runs `kernel`, and its group.
    fn pipeline(&self, kernel: OceanKernel) -> (&Kernel, ThreadGroup) {
        match kernel {
            OceanKernel::Rows => (&self.rows, FFT_GROUP),
            OceanKernel::Columns => (&self.columns, FFT_GROUP),
            OceanKernel::ColumnsFoam => (&self.columns_foam, FFT_GROUP),
            OceanKernel::Mip => (&self.mip, MIP_GROUP),
        }
    }
}

impl OceanSim {
    // One-texel arrays in the cascades' shape, which a draw or a trace binds
    // and never samples: for a world whose water is all summed, or a world
    // without water that ray traces.
    pub(in crate::metal) fn stand_in(device: &ProtocolObject<dyn MTLDevice>) -> RenderResult<Self> {
        Ok(Self {
            arrays: OceanArrays {
                displacement: cascade_array(device, OceanArrayShape::STAND_IN)?,
                slopes: cascade_array(device, OceanArrayShape::STAND_IN)?,
                wake: stand_in_field(device)?,
                sampler: build_sampler(device)?,
            },
            kernels: None,
            wake: None,
        })
    }

    pub(in crate::metal) fn build(
        device: &ProtocolObject<dyn MTLDevice>,
        plan: &OceanPlan,
        hot_reload: bool,
    ) -> RenderResult<Self> {
        if plan.is_empty() {
            return Self::stand_in(device);
        }
        let sampler = build_sampler(device)?;
        let wake = plan
            .wake
            .then(|| WakeSim::build(device, hot_reload))
            .transpose()?;
        let wake_field = match &wake {
            Some(w) => w.field().clone(),
            None => stand_in_field(device)?,
        };
        let shape = OceanArrayShape::of(plan);
        let displacement = cascade_array(device, shape)?;
        let slopes = cascade_array(device, shape)?;
        let displacement_mips = (0..shape.mips)
            .map(|m| mip_view(&displacement, m, shape.layers))
            .collect::<RenderResult<_>>()?;
        let slope_mips = (0..shape.mips)
            .map(|m| mip_view(&slopes, m, shape.layers))
            .collect::<RenderResult<_>>()?;
        let texels: Vec<[f32; 4]> = plan
            .simulations
            .iter()
            .flat_map(|sim| {
                (0..sim.cascades.count())
                    .flat_map(move |c| initial_spectrum(&sim.sea, &sim.cascades, c))
            })
            .collect();
        let spectrum = buffer_with(device, bytemuck::cast_slice(&texels), "ocean spectrum")?;
        let row_bytes = texels.len() * 2 * size_of::<[f32; 4]>();
        let row_data = device
            .newBufferWithLength_options(row_bytes, MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| allocation_failed("the ocean row transforms"))?;
        let foam = device
            .newBufferWithLength_options(
                texels.len() * size_of::<f32>(),
                MTLResourceOptions::StorageModePrivate,
            )
            .ok_or_else(|| allocation_failed("the ocean foam"))?;
        Ok(Self {
            arrays: OceanArrays {
                displacement,
                slopes,
                wake: wake_field,
                sampler,
            },
            wake,
            kernels: Some(OceanKernels {
                schedule: OceanSchedule::new(plan.clone()),
                rows: compute_pipeline(device, &WATER_FFT_ROWS, hot_reload)?,
                columns: compute_pipeline(device, &WATER_FFT_COLUMNS, hot_reload)?,
                columns_foam: compute_pipeline(device, &WATER_FFT_COLUMNS_FOAM, hot_reload)?,
                mip: compute_pipeline(device, &WATER_MIP, hot_reload)?,
                spectrum,
                row_data,
                foam,
                displacement_mips,
                slope_mips,
            }),
        })
    }

    // The longest wave the simulations hold, in meters; `None` when no body
    // simulates an ocean, which keeps `WaterSim` out of the graph.
    pub(in crate::metal) fn longest_wave(&self) -> Option<f32> {
        self.kernels
            .as_ref()
            .and_then(|k| k.schedule.plan().longest_wave())
    }

    // Whether a planet sea runs a wake.
    pub(in crate::metal) fn wakes(&self) -> bool {
        self.wake.is_some()
    }
}

// A `layers`-deep array of `size`-square cascades with `mips` levels.
fn cascade_array(
    device: &ProtocolObject<dyn MTLDevice>,
    OceanArrayShape { size, layers, mips }: OceanArrayShape,
) -> RenderResult<Texture> {
    let desc = TextureDesc {
        kind: MTLTextureType::Type2DArray,
        format: CASCADE_FORMAT,
        width: size as usize,
        height: size as usize,
        array_length: layers as usize,
        mip_count: mips as usize,
        usage: MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite,
        storage: MTLStorageMode::Private,
        ..Default::default()
    }
    .build();
    device
        .newTextureWithDescriptor(&desc)
        .ok_or_else(|| allocation_failed("an ocean cascade array"))
}

// Mip `level` of `array`, every layer, for a kernel to read or write.
fn mip_view(array: &Texture, level: u32, layers: u32) -> RenderResult<Texture> {
    // SAFETY: the view covers one existing level and every layer of the array
    // and keeps its format, so it reinterprets nothing.
    unsafe {
        array.newTextureViewWithPixelFormat_textureType_levels_slices(
            CASCADE_FORMAT,
            MTLTextureType::Type2DArray,
            NSRange::new(level as usize, 1),
            NSRange::new(0, layers as usize),
        )
    }
    .ok_or_else(|| RenderError::Other("failed to view an ocean cascade mip".into()))
}

fn buffer_with(
    device: &ProtocolObject<dyn MTLDevice>,
    bytes: &[u8],
    label: &str,
) -> RenderResult<Buffer> {
    let ptr = std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void)
        .ok_or_else(|| RenderError::Other(format!("{label}: source pointer is null")))?;
    // SAFETY: the pointer and length describe the live `bytes`, which Metal
    // copies into the new buffer before the call returns.
    unsafe {
        device.newBufferWithBytes_length_options(
            ptr,
            bytes.len(),
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or_else(|| allocation_failed(label))
}

// Trilinear, anisotropic and wrapping: a cascade tiles the sea.
fn build_sampler(
    device: &ProtocolObject<dyn MTLDevice>,
) -> RenderResult<Retained<ProtocolObject<dyn MTLSamplerState>>> {
    let desc = MTLSamplerDescriptor::new();
    desc.setMinFilter(MTLSamplerMinMagFilter::Linear);
    desc.setMagFilter(MTLSamplerMinMagFilter::Linear);
    desc.setMipFilter(MTLSamplerMipFilter::Linear);
    desc.setSAddressMode(MTLSamplerAddressMode::Repeat);
    desc.setTAddressMode(MTLSamplerAddressMode::Repeat);
    desc.setMaxAnisotropy(16);
    device
        .newSamplerStateWithDescriptor(&desc)
        .ok_or_else(|| RenderError::Other("failed to create the ocean sampler".into()))
}

impl MtlContext {
    // Encode the `WaterSim` node: for every simulation, evolve and transform
    // its rows, then its columns into mip 0, then reduce down the mips; then
    // run the wake one frame forward when a sea runs one.
    pub(in crate::metal) fn encode_water_sim(
        &self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
        time: f64,
    ) -> RenderResult<()> {
        let Some(k) = self.water.ocean.as_ref().and_then(|o| o.kernels.as_ref()) else {
            return Ok(());
        };
        let desc = MTLComputePassDescriptor::new();
        if let Some(t) = &self.diagnostics.pass_timing {
            t.attach_compute(&desc, PassId::WaterSim);
        }
        let enc = ScopedEncoder::new(
            cmd_buf
                .computeCommandEncoderWithDescriptor(&desc)
                .ok_or_else(|| RenderError::Other("failed to get ocean compute encoder".into()))?,
            ns_string!("water sim"),
        );
        enc.set_buffer(&k.spectrum, 0, SPECTRUM_INDEX);
        enc.set_buffer(&k.row_data, 0, ROWS_INDEX);
        enc.set_buffer(&k.foam, 0, FOAM_INDEX);
        let mut group = FFT_GROUP;
        for step in k.schedule.steps(time) {
            match step {
                OceanStep::Rows(params) => enc.set_value(&params, PARAMS_INDEX),
                OceanStep::Columns { .. } => {
                    enc.set_texture(&k.displacement_mips[0], DST_DISPLACEMENT_INDEX);
                    enc.set_texture(&k.slope_mips[0], DST_SLOPES_INDEX);
                }
                OceanStep::Reduce { level, params } => {
                    let level = level as usize;
                    enc.set_value(&params, PARAMS_INDEX);
                    enc.set_texture(&k.displacement_mips[level - 1], SRC_DISPLACEMENT_INDEX);
                    enc.set_texture(&k.slope_mips[level - 1], SRC_SLOPES_INDEX);
                    enc.set_texture(&k.displacement_mips[level], DST_DISPLACEMENT_INDEX);
                    enc.set_texture(&k.slope_mips[level], DST_SLOPES_INDEX);
                }
                OceanStep::Finished { .. } => {}
            }
            if let Some(kernel) = step.kernel_to_bind() {
                let (pipeline, kernel_group) = k.pipeline(kernel);
                enc.set_pipeline(pipeline);
                group = kernel_group;
            }
            if let Some(groups) = step.groups() {
                dispatch_groups(&enc, groups, group);
            }
        }
        let ocean = self.water.ocean.as_ref();
        if let (Some(wake), Some(frame)) =
            (ocean.and_then(|o| o.wake.as_ref()), self.water.wake.frame())
            && wake.encode(&enc, &frame.params)
        {
            self.water.wake.ran();
        }
        Ok(())
    }
}
