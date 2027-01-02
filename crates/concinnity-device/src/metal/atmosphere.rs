//! The atmosphere (see `concinnity_engine::render::environment::atmosphere`): its tables, the
//! compute pass that builds them, the haze pass that blends the aerial volume
//! over the opaque scene, and the sky pipeline that draws the sky-view table
//! behind it. The irradiance cube the last kernel writes is the environment's
//! irradiance cube, and the sky cube the reflection prefilter convolves is
//! its prefiltered cube, so every pass that takes ambient light or
//! reflections from the environment takes the atmosphere's.
#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::environment::atmosphere::{
    AERIAL_SIZE, AirTables, AtmosphereFrame, AtmosphereParams, AtmosphereSettings, AtmosphereView,
    IRRADIANCE_FACE, MULTISCATTER_SIZE, SKY_CUBE_FACE, SKY_CUBE_PLAN, SKY_VIEW_HEIGHT,
    SKY_VIEW_WIDTH, SkyCubeKey, SkyCubeSchedule, TRANSMITTANCE_HEIGHT, TRANSMITTANCE_WIDTH,
    TableReadiness,
};
use concinnity_engine::render::probe::radiance::FaceStorage;
use concinnity_engine::render::shader::programs::abi::atmosphere::metal::{aerial, kernel};
use concinnity_engine::render::shader::programs::abi::atmosphere::{
    AERIAL_GROUP, IRRADIANCE_GROUP, MULTISCATTER_GROUP, SKY_CUBE_GROUP, SKY_VIEW_GROUP,
    TRANSMITTANCE_GROUP,
};
use concinnity_engine::render::shader::programs::abi::clouds::metal::march;
use concinnity_engine::render::uniforms::{DaylightBlock, FaceShading};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, ns_string};
use objc2_metal::{
    MTLCommandBuffer, MTLComputePipelineState, MTLDevice, MTLLoadAction, MTLPixelFormat,
    MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineState,
    MTLStoreAction, MTLTexture, MTLTextureType, MTLTextureUsage,
};

use super::allocator::{DeviceAllocator, PooledTexture};
use super::builtin_shaders::{
    AERIAL_PERSPECTIVE_FRAG, ATMOSPHERE_AERIAL, ATMOSPHERE_IRRADIANCE, ATMOSPHERE_MULTISCATTER,
    ATMOSPHERE_SKY_CUBE, ATMOSPHERE_SKY_VIEW, ATMOSPHERE_TRANSMITTANCE, SKY_ATMOSPHERE_FRAG,
    compute_pipeline,
};
use super::clouds::{CloudPipelines, CloudState, build_cloud_pipelines};
use super::context::MtlContext;
use super::descriptors::TextureDesc;
use super::dispatch::{dispatch_groups, dispatch_threads};
use super::encode::{ComputeEncode, RenderEncode};
use super::error::allocation_failed;
use super::pipeline_env::MtlPipelineEnv;
use super::post::fullscreen::{build_fullscreen_pipeline, set_fragment_sampler_range};
use super::probe_prefilter::{
    PROBE_CUBE_FORMAT, PrefilterGpu, ProbePrefilterPipelines, create_capture_cube, encode_ggx_mip,
    encode_pyramid,
};
use super::pso::Blend;
use super::scoped_encoder::ScopedEncoder;

// The format every table and the irradiance cube are stored in.
const TABLE_FORMAT: MTLPixelFormat = MTLPixelFormat::RGBA16Float;
// Absolute radiance, which a night sky takes below half float's range: the
// environment maps' irradiance cubes are full float too.
const IRRADIANCE_FORMAT: MTLPixelFormat = MTLPixelFormat::RGBA32Float;

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Kernel = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

// The atmosphere of a world that declares one.
pub(super) struct AtmosphereState {
    pub(super) settings: AtmosphereSettings,
    // This frame's inputs, set before the frame is planned. The passes are left
    // out of the graph of a frame without them.
    pub(super) frame: Option<AtmosphereFrame>,
    // This frame's constants, `None` on a frame without inputs.
    pub(super) params: Option<AtmosphereParams>,
    transmittance: Texture,
    multiscatter: Texture,
    pub(super) sky_view: Texture,
    aerial: Texture,
    // The clouds, when the air has cloud layers.
    pub(super) clouds: Option<CloudState>,
    // The environment's irradiance cube seen as six array slices, for the
    // kernel to write.
    irradiance_slices: Texture,
    pub(super) pipelines: AtmospherePipelines,
    sky_cube: SkyCube,
    // The ground the tables that depend on the air alone were built over.
    air_tables: AirTables,
    // The frames that recorded the tables, for work recorded outside the frame.
    readiness: TableReadiness,
}

// The sky drawn into a capture cube and convolved by the reflection-probe
// kernels into the environment's prefiltered cube, whenever the sky moves.
struct SkyCube {
    gpu: PrefilterGpu,
    schedule: SkyCubeSchedule,
    // Whether this frame redraws the cube, planned when its constants are.
    redraw: bool,
}

/// The cubes an atmosphere writes, which the caller installs as the
/// environment's before anything binds them.
pub(super) struct AtmosphereCubes {
    pub(super) irradiance: PooledTexture,
    pub(super) prefilter: PooledTexture,
}

struct Kernels {
    transmittance: Kernel,
    multiscatter: Kernel,
    sky_view: Kernel,
    aerial: Kernel,
    irradiance: Kernel,
    sky_cube: Kernel,
}

// The table kernels, the sky drawn behind the scene, the aerial perspective
// over it, and the convolution of the sky cube.
pub(super) struct AtmospherePipelines {
    kernels: Kernels,
    pub(super) sky: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    aerial: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    prefilter: ProbePrefilterPipelines,
}

// The atmosphere's pipelines from the sources `hot_reload` selects. Init and a
// shader reload both build through it.
fn build_atmosphere_pipelines(
    env: &MtlPipelineEnv,
    hot_reload: bool,
) -> RenderResult<AtmospherePipelines> {
    let device = &*env.device;
    Ok(AtmospherePipelines {
        kernels: Kernels {
            transmittance: compute_pipeline(device, &ATMOSPHERE_TRANSMITTANCE, hot_reload)?,
            multiscatter: compute_pipeline(device, &ATMOSPHERE_MULTISCATTER, hot_reload)?,
            sky_view: compute_pipeline(device, &ATMOSPHERE_SKY_VIEW, hot_reload)?,
            aerial: compute_pipeline(device, &ATMOSPHERE_AERIAL, hot_reload)?,
            irradiance: compute_pipeline(device, &ATMOSPHERE_IRRADIANCE, hot_reload)?,
            sky_cube: compute_pipeline(device, &ATMOSPHERE_SKY_CUBE, hot_reload)?,
        },
        sky: super::sky::build_sky_pipeline(
            device,
            &SKY_ATMOSPHERE_FRAG,
            env.sample_count,
            hot_reload,
        )?,
        // `(in-scatter, 1 - T)` over the scene -> `scene * T + in-scatter`.
        aerial: build_fullscreen_pipeline(
            device,
            &AERIAL_PERSPECTIVE_FRAG,
            MTLPixelFormat::RGBA16Float,
            Blend::PremultipliedOver,
            hot_reload,
        )?,
        prefilter: ProbePrefilterPipelines::new(device, hot_reload)?,
    })
}

impl AtmosphereState {
    // The tables, the pipelines, and the cubes the atmosphere writes.
    pub(super) fn build(
        env: &MtlPipelineEnv,
        allocator: &DeviceAllocator,
        settings: &AtmosphereSettings,
        hot_reload: bool,
    ) -> RenderResult<(Self, AtmosphereCubes)> {
        let device = &*env.device;
        let table = |kind, width: u32, height: u32, depth: u32, label: &str| {
            let desc = TextureDesc {
                kind,
                format: TABLE_FORMAT,
                width: width as usize,
                height: height as usize,
                depth: depth as usize,
                usage: MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite,
                ..Default::default()
            }
            .build();
            device
                .newTextureWithDescriptor(&desc)
                .ok_or_else(|| allocation_failed(format_args!("the atmosphere {label} table")))
        };
        let transmittance = table(
            MTLTextureType::Type2D,
            TRANSMITTANCE_WIDTH,
            TRANSMITTANCE_HEIGHT,
            1,
            "transmittance",
        )?;
        let multiscatter = table(
            MTLTextureType::Type2D,
            MULTISCATTER_SIZE,
            MULTISCATTER_SIZE,
            1,
            "multiple-scattering",
        )?;
        let sky_view = table(
            MTLTextureType::Type2D,
            SKY_VIEW_WIDTH,
            SKY_VIEW_HEIGHT,
            1,
            "sky-view",
        )?;
        let aerial = table(
            MTLTextureType::Type3D,
            AERIAL_SIZE,
            AERIAL_SIZE,
            AERIAL_SIZE,
            "aerial-perspective",
        )?;
        let irradiance = allocator.alloc_texture(
            &TextureDesc {
                kind: MTLTextureType::TypeCube,
                format: IRRADIANCE_FORMAT,
                width: IRRADIANCE_FACE as usize,
                height: IRRADIANCE_FACE as usize,
                usage: MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite,
                ..Default::default()
            }
            .build(),
        )?;
        // SAFETY: the view covers the cube's one level and its six faces, and
        // keeps the cube's own format, so it reinterprets nothing.
        let irradiance_slices = unsafe {
            irradiance.newTextureViewWithPixelFormat_textureType_levels_slices(
                IRRADIANCE_FORMAT,
                MTLTextureType::Type2DArray,
                NSRange::new(0, 1),
                NSRange::new(0, 6),
            )
        }
        .ok_or_else(|| RenderError::Other("failed to view the irradiance cube's faces".into()))?;
        let prefilter = allocator.alloc_texture(
            &TextureDesc {
                kind: MTLTextureType::TypeCube,
                format: PROBE_CUBE_FORMAT,
                width: SKY_CUBE_FACE as usize,
                height: SKY_CUBE_FACE as usize,
                mip_count: SKY_CUBE_PLAN.mips() as usize,
                usage: MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite,
                ..Default::default()
            }
            .build(),
        )?;
        let sky_cube = SkyCube {
            gpu: PrefilterGpu::new(
                create_capture_cube(device, &SKY_CUBE_PLAN)?,
                &prefilter,
                0,
                &SKY_CUBE_PLAN,
            )?,
            schedule: SkyCubeSchedule::default(),
            redraw: false,
        };
        let clouds = settings
            .clouds
            .is_some()
            .then(|| CloudState::build(device, hot_reload))
            .transpose()?;
        let state = Self {
            settings: *settings,
            frame: None,
            params: None,
            transmittance,
            multiscatter,
            sky_view,
            aerial,
            clouds,
            irradiance_slices,
            pipelines: build_atmosphere_pipelines(env, hot_reload)?,
            sky_cube,
            air_tables: AirTables::default(),
            readiness: TableReadiness::default(),
        };
        Ok((
            state,
            AtmosphereCubes {
                irradiance,
                prefilter,
            },
        ))
    }
}

impl AtmosphereState {
    // The atmosphere's pipelines and its clouds', from the sources
    // `hot_reload` selects.
    pub(super) fn build_pipelines(
        &self,
        env: &MtlPipelineEnv,
        hot_reload: bool,
    ) -> RenderResult<(AtmospherePipelines, Option<CloudPipelines>)> {
        let clouds = self
            .clouds
            .as_ref()
            .map(|_| build_cloud_pipelines(&env.device, hot_reload))
            .transpose()?;
        Ok((build_atmosphere_pipelines(env, hot_reload)?, clouds))
    }

    // Install rebuilt pipelines; the tables and the sky cube are rebuilt with
    // the new kernels.
    pub(super) fn swap_pipelines(
        &mut self,
        (air, clouds): (AtmospherePipelines, Option<CloudPipelines>),
    ) {
        self.pipelines = air;
        if let (Some(state), Some(pipelines)) = (self.clouds.as_mut(), clouds) {
            state.swap_pipelines(pipelines);
        }
        self.air_tables.invalidate();
        self.sky_cube.schedule.reset();
    }

    // The tables the clouds' march hazes them with.
    pub(super) fn aerial(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.aerial
    }

    pub(super) fn transmittance(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.transmittance
    }

    pub(super) fn multiscatter(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.multiscatter
    }
}

impl MtlContext {
    // Build this frame's tables and sky-cube steps in one hazard-tracked
    // encoder, redoing transmittance and multiple scattering when the ground
    // changed.
    pub(in crate::metal) fn encode_atmosphere(
        &self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> RenderResult<u32> {
        let Some(atmo) = self.atmosphere.as_ref() else {
            return Ok(0);
        };
        let Some(params) = atmo.params.as_ref() else {
            return Ok(0);
        };
        let desc = objc2_metal::MTLComputePassDescriptor::new();
        if let Some(t) = &self.diagnostics.pass_timing {
            t.attach_compute(&desc, super::pass_timing::PassId::Atmosphere);
        }
        let enc = ScopedEncoder::new(
            cmd_buf
                .computeCommandEncoderWithDescriptor(&desc)
                .ok_or_else(|| {
                    RenderError::Other("failed to get atmosphere compute encoder".into())
                })?,
            ns_string!("atmosphere"),
        );
        enc.set_value(params, kernel::ATMOSPHERE.index);
        enc.set_sampler(&self.composite.sampler, kernel::LUT_SAMPLER.index);
        atmo.readiness.note_recorded();
        if atmo.air_tables.take_rebuild(params.radii[0]) {
            enc.set_pipeline(&atmo.pipelines.kernels.transmittance);
            enc.set_texture(&atmo.transmittance, kernel::OUTPUT.index);
            dispatch_threads(
                &enc,
                [TRANSMITTANCE_WIDTH, TRANSMITTANCE_HEIGHT, 1],
                TRANSMITTANCE_GROUP,
            );
            enc.set_pipeline(&atmo.pipelines.kernels.multiscatter);
            enc.set_texture(&atmo.transmittance, kernel::TRANSMITTANCE.index);
            enc.set_texture(&atmo.multiscatter, kernel::OUTPUT.index);
            dispatch_groups(
                &enc,
                [MULTISCATTER_SIZE, MULTISCATTER_SIZE, 1],
                MULTISCATTER_GROUP,
            );
        }
        enc.set_texture(&atmo.transmittance, kernel::TRANSMITTANCE.index);
        enc.set_texture(&atmo.multiscatter, kernel::MULTISCATTER.index);
        enc.set_pipeline(&atmo.pipelines.kernels.sky_view);
        enc.set_texture(&atmo.sky_view, kernel::OUTPUT.index);
        dispatch_threads(&enc, [SKY_VIEW_WIDTH, SKY_VIEW_HEIGHT, 1], SKY_VIEW_GROUP);
        enc.set_pipeline(&atmo.pipelines.kernels.aerial);
        enc.set_texture(&atmo.aerial, kernel::OUTPUT.index);
        dispatch_threads(&enc, [AERIAL_SIZE, AERIAL_SIZE, 1], AERIAL_GROUP);
        // The clouds' maps read the tables at the haze pass's indices; the
        // irradiance and sky-cube kernels read their panorama.
        let panorama = match atmo.clouds.as_ref() {
            Some(clouds) => {
                clouds.encode_maps(&enc, params, |enc| {
                    enc.set_texture(&atmo.aerial, march::AERIAL_VOLUME.index);
                    enc.set_texture(&atmo.transmittance, march::TRANSMITTANCE.index);
                    enc.set_texture(&atmo.multiscatter, march::MULTISCATTER.index);
                });
                enc.set_value(params, kernel::ATMOSPHERE.index);
                enc.set_texture(&atmo.transmittance, kernel::TRANSMITTANCE.index);
                enc.set_texture(&atmo.multiscatter, kernel::MULTISCATTER.index);
                &clouds.panorama
            }
            None => &atmo.sky_view,
        };
        enc.set_texture(panorama, kernel::CLOUD_PANORAMA.index);
        enc.set_pipeline(&atmo.pipelines.kernels.irradiance);
        enc.set_texture(&atmo.sky_view, kernel::SKY_VIEW.index);
        enc.set_texture(&atmo.irradiance_slices, kernel::OUTPUT.index);
        dispatch_groups(&enc, [1, 1, 1], IRRADIANCE_GROUP);
        let cube = &atmo.sky_cube;
        if cube.redraw {
            enc.set_pipeline(&atmo.pipelines.kernels.sky_cube);
            enc.set_texture(cube.gpu.capture_top(), kernel::OUTPUT.index);
            dispatch_threads(&enc, [SKY_CUBE_FACE, SKY_CUBE_FACE, 6], SKY_CUBE_GROUP);
            encode_pyramid(&enc, &atmo.pipelines.prefilter, &cube.gpu, &SKY_CUBE_PLAN);
            for mip in 1..SKY_CUBE_PLAN.mips() {
                encode_ggx_mip(
                    &enc,
                    &atmo.pipelines.prefilter,
                    &self.scene.cube_sampler,
                    &cube.gpu,
                    &SKY_CUBE_PLAN,
                    mip,
                );
            }
        }
        Ok(0)
    }

    // Blend the air in front of each opaque surface over the resolved scene.
    pub(in crate::metal) fn encode_aerial_perspective(
        &self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> RenderResult<u32> {
        let Some(atmo) = self.atmosphere.as_ref() else {
            return Ok(0);
        };
        let Some(params) = atmo.params.as_ref() else {
            return Ok(0);
        };
        let pass_desc = MTLRenderPassDescriptor::new();
        // SAFETY: plain descriptor property setters; the subscripted slot is one this descriptor
        // declares.
        unsafe {
            let ca = pass_desc.colorAttachments().objectAtIndexedSubscript(0);
            ca.setTexture(Some(self.targets.hdr.hdr_resolve.as_ref()));
            ca.setLoadAction(MTLLoadAction::Load);
            ca.setStoreAction(MTLStoreAction::Store);
        }
        if let Some(t) = &self.diagnostics.pass_timing {
            t.attach_render(&pass_desc, super::pass_timing::PassId::AerialPerspective);
        }
        let enc = ScopedEncoder::new(
            cmd_buf
                .renderCommandEncoderWithDescriptor(&pass_desc)
                .ok_or_else(|| {
                    RenderError::Other("failed to get aerial perspective encoder".into())
                })?,
            ns_string!("aerial perspective"),
        );
        enc.set_pipeline(&atmo.pipelines.aerial);
        enc.set_fragment_value(params, aerial::ATMOSPHERE.index);
        enc.set_fragment_texture(
            self.targets.hdr.depth_resolve.as_ref(),
            aerial::SCENE_DEPTH.index,
        );
        enc.set_fragment_texture(&atmo.aerial, aerial::AERIAL_VOLUME.index);
        enc.set_fragment_texture(&atmo.transmittance, aerial::TRANSMITTANCE.index);
        enc.set_fragment_texture(&atmo.multiscatter, aerial::MULTISCATTER.index);
        set_fragment_sampler_range(&enc, &self.composite.sampler, aerial::LUT_SAMPLER.index, 1);
        // SAFETY: the vertex shader generates all three vertices, so the draw reads no bound
        // vertex buffer.
        unsafe {
            enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
        }
        Ok(1)
    }
}

impl MtlContext {
    // This frame's atmosphere constants, from the frame's inputs and the view
    // the scene is drawn from. `runs` is whether the frame runs the atmosphere's
    // pass.
    pub(super) fn prepare_atmosphere(
        &mut self,
        view: AtmosphereView,
        runs: bool,
    ) -> RenderResult<()> {
        if let Some(atmo) = self.atmosphere.as_mut() {
            let frame = atmo.frame.as_ref();
            // A frame that skips the pass draws no clouds, so it leaves their
            // history as the last drawn frame left it.
            if runs && let Some(clouds) = atmo.clouds.as_mut() {
                clouds.prepare(&self.hw.device, &atmo.settings, frame, &view)?;
            }
            atmo.params = frame.map(|f| AtmosphereParams::new(&atmo.settings, f, &view));
            atmo.sky_cube.redraw = frame.is_some_and(|f| {
                atmo.sky_cube
                    .schedule
                    .plan(SkyCubeKey::new(&atmo.settings, f, &view.sky_rot), runs)
            });
        }
        Ok(())
    }
}

impl MtlContext {
    // The view block's `irradiance` lane: whether the irradiance cube holds
    // real diffuse light this run.
    pub(super) fn irradiance_lane(&self) -> f32 {
        concinnity_engine::render::environment::sky::irradiance_lane(
            self.scene.env_map.prefilter_mip_count > 0,
            self.atmosphere.is_some(),
        )
    }

    // How a probe face or mirror is shaded at `elapsed` seconds under the
    // bound IBL, written at `storage`'s scale and lit by `daylight`.
    pub(super) fn face_shading(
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
    pub(super) fn atmosphere_tables_ready(&self) -> bool {
        self.atmosphere
            .as_ref()
            .is_none_or(|atmo| atmo.readiness.ready(self.frames_in_flight))
    }
}

// What the transparent pass hazes its draws through: this frame's atmosphere
// block, the transmittance and multiple-scattering tables and the aerial
// volume.
pub(in crate::metal) struct TransparentAir<'a> {
    params: &'a AtmosphereParams,
    transmittance: &'a ProtocolObject<dyn MTLTexture>,
    multiscatter: &'a ProtocolObject<dyn MTLTexture>,
    aerial: &'a ProtocolObject<dyn MTLTexture>,
}

impl MtlContext {
    // The air the transparent pass hazes through, once a frame has built the
    // atmosphere's tables.
    pub(in crate::metal) fn transparent_air(&self) -> Option<TransparentAir<'_>> {
        let atmo = self.atmosphere.as_ref()?;
        Some(TransparentAir {
            params: atmo.params.as_ref()?,
            transmittance: &atmo.transmittance,
            multiscatter: &atmo.multiscatter,
            aerial: &atmo.aerial,
        })
    }

    // Bind the air's inputs for the transparent pass. Without an atmosphere
    // the view's air flag is off and nothing reads them, so a zeroed block,
    // a 2D table and the color-grading LUT's volume stand in.
    pub(in crate::metal) fn bind_transparent_air(
        &self,
        enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        use concinnity_engine::render::shader::programs::abi::transparent::metal as slots;
        let stand_in = <AtmosphereParams as bytemuck::Zeroable>::zeroed();
        let table: &ProtocolObject<dyn MTLTexture> = &self.scene.ltc_matrix_texture;
        let (params, transmittance, multiscatter, aerial) = match self.transparent_air() {
            Some(air) => (air.params, air.transmittance, air.multiscatter, air.aerial),
            None => (&stand_in, table, table, &*self.scene.color_lut),
        };
        enc.set_fragment_value(params, slots::ATMOSPHERE.index);
        enc.set_fragment_texture(transmittance, slots::TRANSMITTANCE.index);
        enc.set_fragment_texture(multiscatter, slots::MULTISCATTER.index);
        enc.set_fragment_texture(aerial, slots::AERIAL_VOLUME.index);
        set_fragment_sampler_range(enc, &self.composite.sampler, slots::AIR_SAMPLER.index, 1);
    }
}
