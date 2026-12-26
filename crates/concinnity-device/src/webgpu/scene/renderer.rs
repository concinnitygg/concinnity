//! The scene as the frame draws it: its state, its texture pool, buffers,
//! cull and main pass, and the blocks they read, built from what the engine
//! hands a backend. Each frame packs the records, culls them and shades the
//! kept draws into the HDR scene target over the world's background.

use concinnity_core::math::{SaturatingFrom, saturating_u32};
use concinnity_engine::bake::texture::TextureImage;
use concinnity_engine::gfx::auto_exposure::PreExposure;
use concinnity_engine::gfx::render_types::{
    AreaLightData, GpuLight, GpuObjectData, LightUniforms, ShadowUniforms, SpotShadowData,
};
use concinnity_engine::gfx::render_types::{
    ClusterParams, GpuCullVariants, StreamLayout, StreamSlots, region_commands,
};
use concinnity_engine::profile::FrameSpans;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
#[cfg(any(backend_webgpu, test))]
use concinnity_engine::render::backend::init::WorldFx;
use concinnity_engine::render::backend::init::{SceneData, ShadowParams};
use concinnity_engine::render::decal::DecalSet;
use concinnity_engine::render::depth::DEPTH_CLEAR;
use concinnity_engine::render::environment::volumetric_fog::SceneFog;
use concinnity_engine::render::frame::plan::{
    CameraInputs, EffectInputs, FramePlan, PlanInputs, SurfaceInputs,
};
use concinnity_engine::render::light::capacity::LightCapacity;
use concinnity_engine::render::light::lights::LightData;
use concinnity_engine::render::light::state::LightState;
use concinnity_engine::render::material_params::MaterialParamTable;
use concinnity_engine::render::render_graph::{FrameContent, ResidentFeatures};
use concinnity_engine::render::scene_state::{DrawList, SceneState};
use concinnity_engine::render::shader::programs::{ShaderProgram, hiz_chain, shared};
use concinnity_engine::render::shader::world_pipelines::WorldPipelines;
use concinnity_engine::render::uniforms::cull::CullHiz;

use super::buffers::{RecordFrame, SceneBuffers};
use super::cull::{CullFrame, CullPass, CullPrograms, CullShape, CullViews};
use super::environment::{Environment, SkyInit};
use super::fallbacks::FallbackBindings;
use super::hiz::{HizKernels, Pyramid};
use super::light_bins::{BinInputs, LightBins};
use super::lights::{LightTables, Lights};
use super::main_pass::{DEPTH_FORMAT, MainBlocks, MainPass, MainPrograms, MainScene};
use super::shadow_pass::ShadowScene;
use super::shadows::{ShadowDraw, ShadowInit, Shadows, shadow_views};
use crate::record_pack::InstancedState;
use crate::shader::shipped::Shipped;
use crate::webgpu::programs::shipped_module;
use crate::webgpu::texture_pool::TexturePool;

// Frames the engine's per-frame tables keep: the queue orders every write
// before the work that reads it, so one copy serves.
const FRAMES: usize = 1;

/// How a pass issues its per-slot indirect draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::webgpu) enum DrawPath {
    /// Recorded once into a render bundle replayed every frame.
    Bundle,
    /// Issued straight into the pass every frame.
    Direct,
}

/// The programs the scene draws with.
pub(in crate::webgpu) struct ScenePrograms {
    cull: CullPrograms,
    vertex: wgpu::ShaderModule,
    fragment: wgpu::ShaderModule,
    shadow: wgpu::ShaderModule,
    light_cull: wgpu::ShaderModule,
    sky_vertex: wgpu::ShaderModule,
    sky_fragment: wgpu::ShaderModule,
    hiz_init: wgpu::ShaderModule,
    hiz_downsample: wgpu::ShaderModule,
}

impl ScenePrograms {
    /// The scene's programs from the WGSL `artifact` finds for each.
    ///
    /// # Errors
    ///
    /// Returns an error if a program was not shipped, was compiled from other
    /// source than this build assembles, or is not text.
    pub(in crate::webgpu) fn load<'a>(
        device: &wgpu::Device,
        artifact: impl Fn(&str) -> Option<Shipped<'a>> + Copy,
        refusal: Option<&str>,
    ) -> RenderResult<Self> {
        let module = |program: &ShaderProgram| shipped_module(device, program, &artifact, refusal);
        Ok(Self {
            cull: CullPrograms::load(device, artifact, refusal)?,
            vertex: module(&shared::MAIN_BINDLESS_VERT)?,
            fragment: module(&shared::MAIN_BINDLESS_FRAG)?,
            shadow: module(&shared::SHADOW_VERT_BINDLESS)?,
            light_cull: module(&shared::LIGHT_CULL)?,
            sky_vertex: module(&shared::SKY_VERT)?,
            sky_fragment: module(&shared::SKY_FRAG)?,
            hiz_init: module(&hiz_chain::HIZ_INIT_SINGLE)?,
            hiz_downsample: module(&hiz_chain::HIZ_DOWNSAMPLE)?,
        })
    }
}

/// What a frame of the scene is planned from.
pub(in crate::webgpu) struct ScenePlan {
    /// The camera.
    pub(in crate::webgpu) camera: CameraInputs,
    /// Seconds since the world started.
    pub(in crate::webgpu) elapsed: f32,
    /// The scene target's size in pixels.
    pub(in crate::webgpu) size: [u32; 2],
    /// Whether the world is hidden behind a menu.
    pub(in crate::webgpu) world_hidden: bool,
}

/// What a scene is built from, of what the engine hands a backend.
pub(in crate::webgpu) struct SceneInit<'a, 'b> {
    /// The scene's geometry and draws, which the scene takes.
    pub(in crate::webgpu) scene: &'a mut SceneData<'b>,
    /// One image per texture slot.
    pub(in crate::webgpu) textures: &'a [TextureImage],
    /// The fixed lights.
    pub(in crate::webgpu) light_uniforms: LightUniforms,
    /// Every local light.
    pub(in crate::webgpu) local_lights: &'a [GpuLight],
    /// One entry per shadowed spot light.
    pub(in crate::webgpu) spot_shadows: &'a [SpotShadowData],
    /// One entry per rectangular area light.
    pub(in crate::webgpu) area_lights: &'a [AreaLightData],
    /// The lights to make room for, at least the ones above.
    pub(in crate::webgpu) light_capacity: LightCapacity,
    /// The color the scene clears to.
    pub(in crate::webgpu) background: [f32; 4],
    /// The serialized `EnvironmentMap` the scene is lit by, if any.
    pub(in crate::webgpu) environment: Option<&'a [u8]>,
    /// Whether the environment map is drawn behind the scene.
    pub(in crate::webgpu) sky: bool,
    /// The sun's shadow maps and their schedule.
    pub(in crate::webgpu) shadows: ShadowParams,
    /// What the world puts on screen that this backend does not draw yet,
    /// named for the log.
    pub(in crate::webgpu) undrawn: Vec<&'static str>,
}

/// The scene and everything the frame draws it with.
pub(in crate::webgpu) struct SceneRenderer {
    state: SceneState,
    instanced: InstancedState,
    pipelines: WorldPipelines<()>,
    variants: GpuCullVariants,
    stream: StreamSlots,
    buffers: SceneBuffers,
    cull: CullPass,
    main: MainPass,
    blocks: Blocks,
    path: DrawPath,
    bundle: Option<wgpu::RenderBundle>,
    depth: wgpu::TextureView,
    hiz: HizKernels,
    pyramid: Pyramid,
    color_format: wgpu::TextureFormat,
    lights: LightTables,
    shadows: Option<Shadows>,
    bins: LightBins,
    environment: Environment,
}

// The uniform blocks the main pass reads, written each frame.
struct Blocks {
    view: wgpu::Buffer,
    lights: wgpu::Buffer,
    shadow: wgpu::Buffer,
    cluster: wgpu::Buffer,
}

impl SceneRenderer {
    /// The scene `init` describes, whose scene data it takes, shading into
    /// `color_format` with `programs`, its draws issued through `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if the texture pool, the buffers or the cull cannot be
    /// built.
    pub(in crate::webgpu) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        init: SceneInit<'_, '_>,
        programs: &ScenePrograms,
        target: (wgpu::TextureFormat, DrawPath),
    ) -> RenderResult<Self> {
        let (color_format, path) = target;
        if !init.undrawn.is_empty() {
            tracing::warn!(
                "WebGPU does not draw this world's {} yet",
                init.undrawn.join(", ")
            );
        }
        let scene = init.scene;
        let limits = device.limits();
        check_storage("vertices", size_of_val(scene.vertices) as u64, &limits)?;
        check_storage(
            "object records",
            (scene.cull_records() * size_of::<GpuObjectData>()) as u64,
            &limits,
        )?;
        let textures = init.textures;
        let texture_count = saturating_u32(textures.len());
        let pool = TexturePool::new(device, queue, textures)?;
        let buffers = SceneBuffers::new(device, scene, texture_count)?;
        let n_instances = scene.instance_count();
        let pipelines = WorldPipelines::<()>::default();
        let variants = scene.cull_variants(&pipelines);
        let commands = region_commands(&variants.regions, pipelines.bucket_count());
        let cascade_size = init.shadows.map_size.min(limits.max_texture_dimension_2d);
        let records = saturating_u32(buffers.records());
        let hiz = HizKernels::new(device, (&programs.hiz_init, &programs.hiz_downsample));
        let depth = depth_target(device, (1, 1));
        let pyramid = Pyramid::new(device, queue, &hiz, &depth, [1, 1]);
        let cull = CullPass::new(
            device,
            queue,
            &programs.cull,
            &buffers,
            CullShape {
                commands,
                buckets: saturating_u32(pipelines.bucket_count()),
                skinned_base: records,
            },
            CullViews {
                pyramid: pyramid.view(),
                shadow_views: shadow_views(cascade_size, init.light_capacity.spot_slices),
            },
        )?;
        let block = |label, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let blocks = Blocks {
            view: block(
                "view",
                size_of::<concinnity_engine::render::uniforms::ViewUniforms>(),
            ),
            lights: block("lights", size_of::<LightUniforms>()),
            shadow: block("shadow", size_of::<ShadowUniforms>()),
            cluster: block("cluster", size_of::<ClusterParams>()),
        };
        let fallbacks = FallbackBindings::new(device, queue);
        let shadows = Shadows::new(
            device,
            queue,
            &ShadowInit {
                vertex: &programs.shadow,
                cascade_size,
                spots: init.spot_shadows,
                spot_slices: init.light_capacity.spot_slices,
                sun: &blocks.shadow,
                scene: ShadowScene {
                    objects: &buffers.objects,
                    vertices: &buffers.vertices,
                },
                slots: StreamLayout {
                    regions: &variants.regions,
                    bucket_count: 1,
                    skinned_base: records,
                    records,
                }
                .slots(0),
            },
        );
        let lights = LightTables::new(
            device,
            queue,
            &Lights {
                local: init.local_lights,
                area: init.area_lights,
                spot: init.spot_shadows,
            },
            init.light_capacity,
        );
        let environment = Environment::new(
            device,
            queue,
            init.environment,
            init.sky,
            &SkyInit {
                vertex: &programs.sky_vertex,
                fragment: &programs.sky_fragment,
                view: &blocks.view,
                format: color_format,
            },
        )?;
        let bins = LightBins::new(
            device,
            &programs.light_cull,
            &BinInputs {
                params: &blocks.cluster,
                lights: &lights.local,
                probes: &fallbacks.storage,
            },
        );
        let main = MainPass::new(
            device,
            &MainPrograms {
                vertex: &programs.vertex,
                fragment: &programs.fragment,
            },
            color_format,
            &MainBlocks {
                view: &blocks.view,
                lights: &blocks.lights,
                shadow: &blocks.shadow,
                cluster: &blocks.cluster,
            },
            &MainScene {
                objects: &buffers.objects,
                vertices: &buffers.vertices,
                pool: &pool,
                lights: &lights,
                cascades: shadows
                    .as_ref()
                    .and_then(Shadows::cascades)
                    .unwrap_or(&fallbacks.depth_array),
                spots: shadows
                    .as_ref()
                    .and_then(Shadows::spots)
                    .unwrap_or(&fallbacks.depth_array),
                clusters: bins.lists(),
                environment: &environment,
            },
            &fallbacks,
        );
        let stream = StreamLayout {
            regions: &variants.regions,
            bucket_count: saturating_u32(pipelines.bucket_count()),
            skinned_base: records,
            records,
        }
        .slots(0);
        let mut state = SceneState::new(
            DrawList::with_runtime_reserve(
                std::mem::take(&mut scene.draw_objects),
                n_instances,
                scene.n_chunk_max,
            ),
            init.background,
            LightState::new(init.light_uniforms, init.local_lights, FRAMES)
                .with_capacity(init.light_capacity),
            MaterialParamTable::new(std::mem::take(&mut scene.material_params), FRAMES),
            SceneFog::default(),
            DecalSet::none(),
        );
        state.planner.shadow.cadence = init.shadows.cadence;
        let mut renderer = Self {
            state,
            instanced: InstancedState::new(std::mem::take(&mut scene.instanced_clusters)),
            pipelines,
            variants,
            stream,
            buffers,
            cull,
            main,
            blocks,
            path,
            bundle: None,
            depth,
            hiz,
            pyramid,
            color_format,
            lights,
            shadows,
            bins,
            environment,
        };
        renderer.bundle = renderer.record_bundle(device);
        if renderer.path == DrawPath::Bundle
            && let Some(shadows) = renderer.shadows.as_mut()
        {
            let geometry = (&renderer.buffers.vertices, &renderer.buffers.indices);
            shadows.record_bundles(device, &renderer.cull, geometry);
        }
        Ok(renderer)
    }

    /// The scene's state.
    #[cfg(backend_webgpu)]
    pub(in crate::webgpu) fn state(&self) -> &SceneState {
        &self.state
    }

    /// The scene's state, to change.
    #[cfg(any(backend_webgpu, test))]
    pub(in crate::webgpu) fn state_mut(&mut self) -> &mut SceneState {
        &mut self.state
    }

    /// Plan a frame of the scene through the engine's shared planner, with the
    /// features this backend has built resident.
    ///
    /// # Errors
    ///
    /// Returns an error if the planner cannot plan the frame.
    pub(in crate::webgpu) fn plan(&mut self, frame: &ScenePlan) -> RenderResult<FramePlan> {
        let state = &mut self.state;
        let [width, height] = frame.size;
        let inputs = PlanInputs {
            camera: frame.camera,
            elapsed: frame.elapsed,
            render_size: frame.size,
            resident: ResidentFeatures {
                hdr_width: width,
                hdr_height: height,
                hdr_sample_count: 1,
                shadow: self.shadows.as_ref().is_some_and(|s| s.cascade_size() > 0),
                shadow_map_size: self.shadows.as_ref().map_or(0, Shadows::cascade_size),
                cull: true,
                hiz: true,
                ..ResidentFeatures::default()
            },
            content: FrameContent {
                world_hidden: frame.world_hidden,
                cull_records: state.draw.record_count(),
                shadowed_spot_count: self.shadows.as_ref().map_or(0, Shadows::spot_count),
                ..FrameContent::default()
            },
            upscaler_jitter: None,
            lights: &state.lights,
            probes: &[],
            decals: &state.decals,
            fog: None,
            pre_exposure: PreExposure::default(),
            adaptation: None,
            surface: SurfaceInputs {
                prefilter_mip_count: self.environment.prefilter_mips() as f32,
                irradiance: self.environment.irradiance_lane(),
                screen_bounce: false,
                texture_count: 0,
            },
            effects: EffectInputs::default(),
        };
        state.planner.plan(&state.view, &inputs)
    }

    /// Rewrite the light tables in place from `data`.
    ///
    /// # Errors
    ///
    /// Returns an error if the tables have no room for `data`.
    pub(in crate::webgpu) fn rewrite_lights(
        &mut self,
        queue: &wgpu::Queue,
        data: &LightData,
    ) -> RenderResult<()> {
        self.lights.rewrite(queue, data)?;
        if let Some(shadows) = self.shadows.as_mut() {
            shadows.rewrite_spots(queue, &data.spot_shadows);
        }
        Ok(())
    }

    /// The camera's indirect lists, as the last frame's cull wrote them.
    #[cfg(test)]
    pub(in crate::webgpu) fn camera_lists(&self) -> &wgpu::Buffer {
        self.cull.lists()
    }

    /// Size the depth target and the depth pyramid over it for a scene target
    /// `size` pixels across, and drop the occlusion history, which no longer
    /// matches the pyramid.
    pub(in crate::webgpu) fn resize(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: (u32, u32),
    ) {
        self.depth = depth_target(device, size);
        self.pyramid = Pyramid::new(device, queue, &self.hiz, &self.depth, [size.0, size.1]);
        self.cull
            .rebind_pyramid(device, &self.buffers, self.pyramid.view());
        self.state.planner.invalidate_occlusion();
    }

    // How this frame's cull tests against the pyramid the last frame built:
    // through that frame's view, once there is one.
    fn hiz_test(&self) -> CullHiz {
        let occlusion = self.state.planner.temporal().occlusion();
        let [width, height] = self.pyramid.size();
        CullHiz {
            prev_view_proj: occlusion.prev_view_proj(),
            hiz_size: [width as f32, height as f32],
            hiz_mip_count: self.pyramid.mip_count(),
            hiz_enabled: u32::from(occlusion.valid()),
        }
    }

    /// Record `plan`'s scene into `color` on `encoder`: the records packed,
    /// the camera's cull, the cull and depth pass of each shadow slice the
    /// planner redraws, the local lights binned into clusters while the plan
    /// shades by them, the main pass over the background, the environment
    /// drawn behind it where the world shows it, and the depth pyramid the
    /// next frame's cull tests against. The packing's time
    /// goes into the scene's frame spans.
    pub(in crate::webgpu) fn record(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        plan: &FramePlan,
    ) {
        if let Some(history) = plan.records {
            let mut variants = self.variants;
            variants.set_view(0.0, &self.state.view.daylight.variant_sky());
            let packed = concinnity_host::clock::monotonic_micros();
            self.buffers.upload(
                queue,
                &RecordFrame {
                    state: &self.state,
                    routes: self.pipelines.routes(),
                    variants: &variants,
                    cam_pos: plan.cam_pos,
                    history,
                    lod_clusters: self.instanced.lod_clusters(),
                },
            );
            let spans = self.state.spans.get();
            self.state.spans.set(FrameSpans {
                record_pack_us: u32::saturating_from(
                    concinnity_host::clock::monotonic_micros().saturating_sub(packed),
                ),
                ..spans
            });
            self.cull.encode(
                queue,
                encoder,
                CullFrame {
                    frustum: plan.camera.frustum,
                    cam_pos: plan.cam_pos,
                    hiz: self.hiz_test(),
                },
            );
            if let Some(shadows) = &self.shadows {
                shadows.record(
                    queue,
                    encoder,
                    ShadowDraw {
                        plan: &self.state.planner.shadow,
                        cull: &self.cull,
                        geometry: (&self.buffers.vertices, &self.buffers.indices),
                        tile_morph: self.state.tile_morph_view(),
                    },
                );
            }
        }
        queue.write_buffer(&self.blocks.view, 0, bytemuck::bytes_of(&plan.view));
        let [r, g, b, a] = self.state.view.clear_color.map(f64::from);
        let background = wgpu::Color { r, g, b, a };
        if self.state.lights.take_dirty(0) {
            queue.write_buffer(
                &self.blocks.lights,
                0,
                bytemuck::bytes_of(self.state.lights.uniforms()),
            );
        }
        queue.write_buffer(
            &self.blocks.shadow,
            0,
            bytemuck::bytes_of(&self.state.planner.shadow.uniforms),
        );
        queue.write_buffer(&self.blocks.cluster, 0, bytemuck::bytes_of(&plan.cluster));
        if plan.records.is_some() && plan.clustered {
            self.bins.encode(encoder);
        }

        self.draw_main(encoder, color, background, plan.records.is_some());
        // Built every frame the planner closes, a frame that draws nothing
        // too, so the next cull never tests against a stale view's depth.
        self.hiz.encode(encoder, &self.pyramid);
    }

    // The main pass into `color` over `background`, drawing the scene where
    // `drawn`, with the sky behind it.
    fn draw_main(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        background: wgpu::Color,
        drawn: bool,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("main"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(background),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(DEPTH_CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if drawn {
            match &self.bundle {
                Some(bundle) => pass.execute_bundles([bundle]),
                None => self.main.draw(
                    &mut pass,
                    (&self.buffers.vertices, &self.buffers.indices),
                    self.cull.lists(),
                    self.stream,
                ),
            }
            self.environment.draw_sky(&mut pass, self.state.view.mode);
        }
    }

    // The main pass's draws as a bundle, where the path takes one.
    fn record_bundle(&self, device: &wgpu::Device) -> Option<wgpu::RenderBundle> {
        (self.path == DrawPath::Bundle).then(|| {
            let mut bundle =
                device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                    label: Some("main"),
                    color_formats: &[Some(self.color_format)],
                    depth_stencil: Some(wgpu::RenderBundleDepthStencil {
                        format: DEPTH_FORMAT,
                        depth_read_only: false,
                        stencil_read_only: true,
                    }),
                    sample_count: 1,
                    multiview: None,
                });
            self.main.draw(
                &mut bundle,
                (&self.buffers.vertices, &self.buffers.indices),
                self.cull.lists(),
                self.stream,
            );
            bundle.finish(&wgpu::RenderBundleDescriptor {
                label: Some("main"),
            })
        })
    }
}

// Refuse a buffer of `bytes` the scene binds as storage past what `limits`
// let a binding or a buffer hold, naming what it holds.
fn check_storage(label: &str, bytes: u64, limits: &wgpu::Limits) -> RenderResult<()> {
    let most = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if bytes > most {
        return Err(RenderError::Other(format!(
            "the scene's {label} take {} MiB, past the {} MiB this browser's GPU binds",
            bytes >> 20,
            most >> 20
        )));
    }
    Ok(())
}

/// What a world puts on screen that this backend does not draw yet, named for
/// the log: `fx`'s effects, the skinned meshes where there are any, and the
/// world shaders past the default, which draw with the default program.
#[cfg(any(backend_webgpu, test))]
pub(in crate::webgpu) fn undrawn_content(
    fx: &WorldFx,
    skinned: usize,
    world_shaders: usize,
) -> Vec<&'static str> {
    [
        (fx.atmosphere.is_some(), "atmosphere"),
        (!fx.water_surfaces.is_empty(), "water"),
        (!fx.glass_panels.is_empty(), "glass"),
        (!fx.sdf_volumes.is_empty(), "SDF volumes"),
        (!fx.particles.is_empty(), "particles"),
        (!fx.decals.is_empty(), "decals"),
        (fx.grass.is_some(), "grass"),
        (fx.fog.is_some(), "fog"),
        (skinned > 0, "skinned meshes"),
        (world_shaders > 1, "world shaders"),
    ]
    .into_iter()
    .filter_map(|(present, name)| present.then_some(name))
    .collect()
}

// A depth target `size` pixels across.
fn depth_target(device: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("scene depth"),
            size: wgpu::Extent3d {
                width: size.0.max(1),
                height: size.1.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// Whether a browser whose user agent is `user_agent` draws its scene through
/// render bundles. Bundles are about twice as fast in Chromium and Firefox,
/// and several times slower in `WebKit`, which every browser on Apple's mobile
/// systems and Safari run.
pub(in crate::webgpu) fn draw_path_for(user_agent: &str) -> DrawPath {
    // Every Chromium browser names Chrome; WebKit alone names AppleWebKit without it.
    let webkit = user_agent.contains("AppleWebKit") && !user_agent.contains("Chrome/");
    if webkit {
        DrawPath::Direct
    } else {
        DrawPath::Bundle
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn webkit_draws_direct_and_the_rest_through_bundles() {
        let safari = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 \
                      (KHTML, like Gecko) Version/18.0 Safari/605.1.15";
        let chrome = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
                      (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
        let firefox = "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 \
                       Firefox/133.0";
        let ios_chrome = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) \
                          AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/131.0 Mobile/15E148 \
                          Safari/604.1";
        assert_eq!(draw_path_for(safari), DrawPath::Direct);
        assert_eq!(draw_path_for(ios_chrome), DrawPath::Direct);
        assert_eq!(draw_path_for(chrome), DrawPath::Bundle);
        assert_eq!(draw_path_for(firefox), DrawPath::Bundle);
    }

    #[test]
    fn a_scene_past_the_storage_limits_is_refused_by_name() {
        let limits = wgpu::Limits::default();
        assert!(check_storage("vertices", 1024, &limits).is_ok());
        let past = limits.max_storage_buffer_binding_size + 1;
        let error = check_storage("vertices", past, &limits).expect_err("refused");
        assert!(error.to_string().contains("vertices"), "{error}");
    }

    #[test]
    fn the_log_names_each_kind_of_content_not_drawn() {
        let fx = WorldFx::empty();
        assert!(undrawn_content(&fx, 0, 1).is_empty());
        assert_eq!(
            undrawn_content(&fx, 2, 3),
            ["skinned meshes", "world shaders"]
        );
    }
}
