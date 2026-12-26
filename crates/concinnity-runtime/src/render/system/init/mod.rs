// GraphicsSystem one-time setup: backend creation, draw-list build, and the
// shader / texture / streaming wiring performed on the first tick.

use concinnity_engine::bake::texture;
use concinnity_engine::components::{
    BlockType, GraphicsConfig, Model, Planet, Shader, ShaderPrograms, StreamingConfig, SubMeshRef,
    VoxelWorld, Window,
};
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_engine::ecs::{PayloadLocator, PipelineContext};
use concinnity_engine::gfx::mesh_payload::Vertex;
use concinnity_engine::gfx::render_types::{
    CanopyRange, DrawIndex, DrawObject, FarFieldTint, InstancedCluster,
};
use concinnity_engine::protocol::OverlayImages;
use concinnity_engine::render::config::apply::{ApplyPlan, LiveChanges, apply_plan};
use concinnity_engine::render::environment::grass::CanopyField;
use concinnity_engine::render::frame::queues::ActiveDeviceCaps;
use concinnity_engine::render::probe::capture::ProbePlacement;
use concinnity_engine::render::world_load::stream_seed::{
    StreamGeometry, StreamSeed, plan_stream_seed,
};
use concinnity_engine::render::{
    backend, backend::init, backend::init::WorldFx, draw_list, live_preview,
};
use concinnity_engine::resource::{FontTable, MaterialTable, TextureTable};
use concinnity_host::store::blob::BlobLayout;

use super::backend_handoff::RuntimeHandoff;
use super::skinned_templates::SkinnedUpload;
use super::streaming::StreamingSetup;
use super::{FrameCounter, GraphicsSystem, RenderInitFailure, flow, maps};
use crate::live_edit::hot_reload_sources::{
    HotReloadSources, procedural_mesh_snapshot, resolve_sdf_fields,
};
use concinnity_engine::launch::LaunchRequest;
use concinnity_engine::presentation::text_edit::HostClipboard;
use concinnity_engine::render::world_load::blob_release::{blobs_to_release, retained_blobs};
use concinnity_engine::render::world_load::draw_geometry::probe_placements;
use concinnity_engine::render::world_load::media;
use concinnity_engine::render::world_load::prop_draws::{PropDrawInputs, assemble_prop_draws};
use concinnity_engine::render::world_load::skinned::{self, SkinnedAssembly};
use concinnity_engine::render::world_load::source_maps::{
    ColorLutSource, EnvironmentMapSource, ShaderSourceMap, SkinnedMeshSourceMap, TextureNameSlots,
    TextureSourceMap, skinned_mesh_source_map, texture_catalog,
};
use concinnity_engine::render::world_load::tables::{self, DecodedMaterials, TexturePool};
use concinnity_engine::render::world_load::texture_payloads::{
    TexturePayloads, TextureSlotSkips, decode_texture_payloads,
};
use concinnity_engine::render::world_load::world_fx::drain_world_fx;
use concinnity_engine::render::world_load::world_scan::{
    color_lut_strength, cursor_policy, font_less_text,
};
use concinnity_engine::settings::quality::{ceiling_preset, resolve_ceiling};
use concinnity_engine::settings::system::{
    DisplayReport, SettingsInit, SettingsSlot, SettingsState,
};
use concinnity_engine::settings::{
    QualityCeiling, QualityPreset, WorldAssets, WorldSettings, content_defaults,
};

mod backend_inputs;
mod compose;
mod decode;

use backend_inputs::BackendInputs;
use decode::{WorldLoad, WorldPayloads};

// The resolved render config `init_render_settings` returns beside the live
// settings state: the launch's ray-tracing requests, the quality ceiling
// (planar-reflection budget), and the drained StreamingConfig.
struct ResolvedRenderConfig {
    launch: init::RenderLaunch,
    quality_ceiling: QualityCeiling,
    streaming: Option<StreamingConfig>,
    // Raw world ambient (`IndirectLighting.ambient_intensity`, no user override),
    // folded into the static LightUniforms built later in init.
    world_ambient_intensity: f32,
}

// The world's static draws, from `assemble_draws`.
struct SceneDraws {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    draw_objects: Vec<DrawObject>,
    instanced_clusters: Vec<InstancedCluster>,
    mesh_handle_to_draws: hashbrown::HashMap<usize, Vec<DrawIndex>>,
    far_bands: Vec<(u32, FarFieldTint)>,
    stream_seed: StreamSeed,
}

// The content that streams in as chunks: the first declared VoxelWorld with the
// BlockTypes its palette names, or a planet's terrain, which streams through the
// same pool, so a world declares one or the other.
struct ChunkWorld {
    voxels: Option<VoxelWorld>,
    planet: Option<Planet>,
    block_types: hashbrown::HashMap<AssetId, BlockType>,
}

impl ChunkWorld {
    fn take(ctx: &mut PipelineContext<'_>) -> Self {
        Self {
            voxels: ctx.drain::<VoxelWorld>().into_iter().next(),
            planet: ctx.query::<Planet>().next().cloned(),
            block_types: ctx
                .drain_with_ids::<BlockType>()
                .into_iter()
                .filter_map(|(id, bt)| Some((id?, bt)))
                .collect(),
        }
    }
}

// The color a planet's ground blends toward past its grass.
fn planet_far_field(fx: &WorldFx) -> Option<CanopyRange> {
    fx.canopy.as_ref().and_then(CanopyField::planet_range)
}

// The GPU the backend is built for and the quality preset resolved against it.
struct DetectedQuality {
    gpu_profile: backend::GpuProfile,
    capabilities: backend::DeviceCapabilities,
    preset: QualityPreset,
    ceiling: QualityCeiling,
}

impl GraphicsSystem {
    // Detect the GPU and resolve the quality preset and its ceiling. Runs
    // before the backend is built, since the ceiling sizes its render targets
    // and effect pipelines.
    fn detect_quality(
        &self,
        ctx: &mut PipelineContext<'_>,
        launch: &LaunchRequest,
        persisted: &concinnity_engine::settings::StoredSettings,
    ) -> DetectedQuality {
        let backend::DeviceProbe {
            profile: gpu_profile,
            capabilities,
            ..
        } = self.detect_device();
        ctx.insert_resource(gpu_profile);
        crate::crash::note(
            "gpu",
            &format!("{:?} {:?}", gpu_profile.vendor, gpu_profile.tier),
        );
        // `--graphics-quality` wins and is never persisted; a preset never
        // chosen seeds and persists `Auto` once.
        let preset = launch.resolve_quality_preset(persisted, ctx.resources);
        let tier = ceiling_preset(preset, persisted.graphics.customized_from);
        let ceiling = resolve_ceiling(tier, &gpu_profile);
        tracing::info!(
            "auto-config: GPU tier {:?}, quality preset {:?}",
            gpu_profile.tier,
            preset,
        );
        DetectedQuality {
            gpu_profile,
            capabilities,
            preset,
            ceiling,
        }
    }

    // Drain the world's render config, resolve it against the user's persisted
    // choices and the quality ceiling into a fresh settings state, sync the
    // settings-menu labels, and return the config the rest of init needs.
    fn init_render_settings(
        &mut self,
        ctx: &mut PipelineContext<'_>,
        launch: &LaunchRequest,
        persisted: &concinnity_engine::settings::StoredSettings,
        quality: &DetectedQuality,
    ) -> (ResolvedRenderConfig, SettingsState) {
        let window = ctx.drain::<Window>().into_iter().next();
        self.frames = FrameCounter::new(launch.args.limit_frames);
        let mut streaming_config = ctx.drain::<StreamingConfig>().into_iter().next();
        let graphics = ctx.drain::<GraphicsConfig>().into_iter().next();
        let content = content_defaults(ctx);
        let authored = WorldSettings::new(WorldAssets {
            content: &content,
            graphics: graphics.as_ref(),
            lut_strength: color_lut_strength(ctx),
            streaming: streaming_config.as_ref(),
        });
        self.clear_color = authored.graphics.background.color;
        let mut settings = SettingsState::from_init(SettingsInit {
            stored: persisted,
            gpu_profile: quality.gpu_profile,
            capabilities: quality.capabilities,
            preset: quality.preset,
            ceiling: &quality.ceiling,
            window,
            display: self.detect_display(ctx),
            authored,
            // `--vsync`, `--limit-fps`, `--window-mode` and `--dlss-preset` win for
            // this launch, shown on the row and never persisted unless the row
            // itself changes.
            session: launch.session_overrides(),
        });
        let [width, height] = settings.predicted_output();
        if let Some(scale) = settings.resolved().graphics.upscaler_scale() {
            tracing::info!(
                "auto-config: output {width}x{height} predicted, temporal upscaler at render scale {scale:.3}"
            );
        } else {
            tracing::info!("auto-config: output {width}x{height} predicted, no temporal upscaler");
        }
        if let Some(sc) = streaming_config.as_mut() {
            settings.apply_to_streaming(sc);
        }

        settings.sync_menu_labels(ctx, persisted);
        // Each ScrollPanel's per-element clip band, captured before
        // UiInputSystem drains the ScrollPanels (GraphicsSystem.init runs first).
        self.clip_rects = maps::scroll_clip_rects(ctx);

        (
            ResolvedRenderConfig {
                launch: init::RenderLaunch {
                    rt_dynamic: launch.resolve_rt_dynamic(),
                    rt_skinned_geometry: launch.resolve_rt_skinned_geometry(),
                },
                quality_ceiling: quality.ceiling,
                streaming: streaming_config,
                world_ambient_intensity: settings.authored().world_ambient(),
            },
            settings,
        )
    }

    // Apply the persisted window mode, publish the Resolution row's mode list
    // (backend-enumerated, else the static preset fallback), apply a persisted
    // display-mode choice to the backend, log and publish the display's refresh
    // range, and seed the frame-rate-cap resource + the Resolution row's dynamic
    // value label. Runs after the backend is built.
    fn finalize_display_modes(
        &mut self,
        ctx: &mut PipelineContext<'_>,
        settings: &mut SettingsState,
    ) {
        let reported = crate::render::system::reach(&mut self.backend).map(|backend| {
            // No-op in embedded mode (the backend owns no window there).
            if let Some(mode) = settings.startup_window_mode() {
                backend.window_mut().set_window_mode(mode);
            }
            let report = DisplayReport {
                modes: backend.window().display_modes(),
                current: backend.window().current_display_mode(),
            };
            if let Some(resolution) = settings.resolution() {
                backend.window_mut().set_display_mode(resolution);
            }
            (report, backend.window().display_refresh())
        });
        let (reported, refresh) = reported.unzip();
        if let Some(refresh) = refresh.flatten() {
            tracing::info!("display: {}", refresh.label());
            ctx.insert_resource(refresh);
        }
        settings.adopt_display(ctx, reported);
    }

    // Decide cursor handling and push the post-build backend config: menu mode,
    // ambient scale, key map, the startup cursor grab (plain first-person worlds
    // only), and the device capability flags that gate the settings rows.
    fn finalize_backend_config(
        &mut self,
        ctx: &mut PipelineContext<'_>,
        settings: &mut SettingsState,
    ) {
        // In menu mode capture is driven per-frame in `run_step`.
        let cursor = cursor_policy(ctx);
        self.extractor.set_menu_mode(cursor.menu_mode);
        ctx.insert_resource(cursor);
        let mut device_caps = backend::DeviceCapabilities::ALL;
        if let Some(backend) = crate::render::system::reach(&mut self.backend) {
            // Capability flags drive the settings-menu gating below.
            device_caps = backend.capabilities();
            // Detected GPU performance profile, logged once at init so the
            // classified tier is verifiable on each device.
            let gpu = backend.gpu_profile();
            tracing::info!(
                "GPU profile: vendor={:?} tier={:?} memory_budget={} MB unified={} discrete={}",
                gpu.vendor,
                gpu.tier,
                gpu.memory_budget_bytes / (1 << 20),
                gpu.unified_memory,
                gpu.discrete,
            );
            backend.window_mut().set_menu_mode(cursor.menu_mode);
            // Push the effective ambient scale (world value or persisted
            // override). The backend already seeds the world value at its own
            // init, so this is the path that applies a persisted Ambient-slider
            // choice; idempotent when there is no override.
            let ambient = ApplyPlan::live(LiveChanges {
                ambient: true,
                ..Default::default()
            });
            if let Err(e) = apply_plan(backend, &settings.resolved().graphics, &ambient) {
                tracing::error!("GraphicsSystem: ambient push failed: {e}");
            }
            if cursor.capture_at_start {
                backend.window_mut().request_cursor_capture();
            }
        }
        self.caps = device_caps;
        // The built backend is the authority on what it can run from here on
        // (Vulkan settles ray tracing beside the upscaler it actually built).
        settings.set_capabilities(device_caps);
        // Publish the flags for the systems that cannot reach the backend
        // themselves (the editor's live draw seam asks whether a rewritten draw
        // slot would land).
        ctx.insert_resource(ActiveDeviceCaps(device_caps));
        // Gray out + disable settings rows whose feature the device cannot
        // provide (e.g. ray-traced reflections on a GPU without hardware ray
        // tracing). Runs while the menu HitRegions / TextLabels / ScrollPanels
        // are still present (GraphicsSystem.init runs before UiInputSystem drains
        // them); the value-label sync above already set each row's live value.
        self.apply_capability_gating(ctx);
    }

    // The world's static draws: every placement's records over the shared
    // geometry buffers, each Shader's far band, and the streaming seed that
    // takes the streamed draws' geometry out of those buffers.
    fn assemble_draws(
        &mut self,
        ctx: &mut PipelineContext<'_>,
        world: &WorldPayloads,
        streaming_config: Option<&StreamingConfig>,
    ) -> Option<SceneDraws> {
        // A geometry-less world (e.g. text-only) is valid: the backend is
        // initialized with empty geometry buffers and only the text path runs.
        let data = assemble_prop_draws(
            ctx,
            PropDrawInputs {
                model_map: &world.model_map,
                mesh_geometry: &world.mesh.meshes,
                room_geometry: &world.room_geometry,
                terrains: &world.terrains,
                texture_count: world.texture_count,
                material_map: &world.materials.map,
            },
            self.extractor.pick_candidates_mut(),
        )?;
        self.extractor.set_prop_probe(
            concinnity_engine::render::probe::prop::PropProbeTarget::resolve(ctx, &data),
        );
        let draw_list::DrawListData {
            vertices: mut all_vertices,
            indices: mut all_indices,
            mut draw_objects,
            mut instanced_clusters,
            mesh_handle_to_draws,
            ..
        } = data;

        // Taken before streaming plans its geometry, so a Shader's far band is
        // seen whichever scene its draws stream with.
        let far_bands: Vec<(u32, FarFieldTint)> = draw_objects
            .iter()
            .map(|d| (d.shader_bucket, d.material.far_field))
            .collect();

        let stream_seed = plan_stream_seed(StreamGeometry {
            vertices: &mut all_vertices,
            indices: &mut all_indices,
            draw_objects: &mut draw_objects,
            instanced_clusters: &mut instanced_clusters,
            mesh_handle_to_draws: &mesh_handle_to_draws,
            deferred_mesh_seeds: &world.mesh.deferred_seeds,
            deferred_mesh_counts: &world.deferred_mesh_sources.counts,
            texture_count: world.texture_payloads.images.len(),
            config: streaming_config,
        });

        Some(SceneDraws {
            vertices: all_vertices,
            indices: all_indices,
            draw_objects,
            instanced_clusters,
            mesh_handle_to_draws,
            far_bands,
            stream_seed,
        })
    }

    // Drain the world's effects, and tell the extractor what they mean for the
    // frames it extracts.
    fn take_effects(
        &mut self,
        ctx: &mut PipelineContext<'_>,
        world: &WorldPayloads,
        planet: Option<&Planet>,
        ceiling: &QualityCeiling,
    ) -> WorldFx {
        let surface = planet.map(|p| (p, compose::planet_surface(ctx, p, world)));
        let mut fx = drain_world_fx(
            ctx,
            concinnity_host::thread::asset_id::name_of,
            world.texture_count,
            &world.terrains,
            surface,
            ceiling.effects(),
        );
        self.extractor.set_grows_grass(fx.grass.is_some());
        self.extractor
            .set_atmosphere(fx.atmosphere, concinnity_host::thread::jobs::pool());
        self.extractor
            .set_reflection_layers(core::mem::take(&mut fx.reflection_layers));
        fx
    }

    // Build the backend and keep it, or leave the cause where `Runtime::start`
    // reads it: the run already resolved to a windowed one, so this machine has a
    // GPU that refused rather than no GPU at all, and the failure must reach the
    // caller instead of a loop that draws nothing.
    fn install_backend(
        &mut self,
        ctx: &mut PipelineContext<'_>,
        inputs: BackendInputs<'_>,
    ) -> Option<()> {
        let init = backend_inputs::assemble(ctx, inputs);
        match self.build_backend(ctx, init) {
            Ok(backend) => {
                self.backend = Some(concinnity_host::thread::ThreadBound::new(backend));
                Some(())
            }
            Err(e) => {
                tracing::error!("GraphicsSystem: backend build failed: {e}");
                ctx.insert_resource(RenderInitFailure(e));
                None
            }
        }
    }

    // Take from the built backend what the rest of the world reads off it, and
    // hand it the probes to bake.
    fn adopt_backend(
        &mut self,
        ctx: &mut PipelineContext<'_>,
        settings: &mut SettingsState,
        probes: &[ProbePlacement],
        dev_loop: bool,
    ) {
        let Some(backend) = crate::render::system::reach(&mut self.backend) else {
            return;
        };
        // Text editors reach the window's clipboard, whichever thread steps them.
        if ctx.resource::<HostClipboard>().is_none()
            && let Some(clipboard) = backend.window().shared_clipboard()
        {
            ctx.insert_resource(HostClipboard(clipboard));
        }
        // The room a light added live has is what the backend built, not what it
        // was asked for.
        if dev_loop && let Some(room) = live_preview::lights::LightTableRoom::built(backend) {
            ctx.insert_resource(room);
        }
        // What the settings take as built, for restarts and the planet's horizon
        // reach.
        settings.set_built_shadow_maps(backend.built_shadow_maps());
        // The backend bakes a cube per placement.
        backend.set_reflection_probes(probes, self.extractor.prop_probe().is_some());
    }

    // Take the sources a development loop watches out of `world`, and leave room
    // for the textures live edits add, past the pool streaming planned for.
    fn open_to_edits(
        &self,
        ctx: &mut PipelineContext<'_>,
        world: &mut WorldPayloads,
        draws: &SceneDraws,
        fx: &WorldFx,
    ) -> (HotReloadSources, TextureNameSlots) {
        let sdf_fields = resolve_sdf_fields(&fx.sdf_volumes, self.content_root().as_deref());
        let sources =
            compose::take_hot_reload_sources(world, &draws.mesh_handle_to_draws, sdf_fields);
        compose::reserve_textures(ctx, world);
        sources
    }

    // Upload the skinned meshes and keep their templates.
    fn install_skinned(
        &mut self,
        ctx: &mut PipelineContext<'_>,
        skinned: &mut SkinnedAssembly,
        dev_loop: bool,
    ) -> Option<()> {
        if dev_loop {
            ctx.insert_resource(live_preview::skinned::SkinnedRoom::reserving(
                skinned.morphs.clone(),
            ));
        }
        let upload = SkinnedUpload {
            vertices: core::mem::take(&mut skinned.vertices),
            indices: core::mem::take(&mut skinned.indices),
            draw_objects: core::mem::take(&mut skinned.draw_objects),
            morphs: core::mem::take(&mut skinned.morphs),
        };
        let templates = core::mem::take(&mut skinned.templates);
        self.install_skinned_templates(ctx, upload, templates)
            .map_err(|e| tracing::error!("GraphicsSystem: skinned upload failed: {e}"))
            .ok()
    }

    // Run init, marking the system failed when any step of it fails.
    pub(super) fn try_init(&mut self, ctx: &mut PipelineContext<'_>) -> Option<()> {
        let launch = ctx.resource::<LaunchRequest>().cloned().unwrap_or_default();
        let persisted = ctx
            .resource::<concinnity_engine::settings::StoredSettings>()
            .cloned()
            .unwrap_or_default();
        let quality = self.detect_quality(ctx, &launch, &persisted);
        let (config, mut settings) = self.init_render_settings(ctx, &launch, &persisted, &quality);
        let chunks = ChunkWorld::take(ctx);

        // The files the blob payloads came from, or `None` for an in-memory
        // build. Streaming reads payloads back from them, so streamed bytes
        // need not stay RAM-resident.
        let blob_layout = ctx.resource::<BlobLayout>().cloned();

        // A development loop gathers the file-backed source maps the hot-reload
        // watcher consumes, and leaves room for what live edits may add.
        let dev_loop = launch.dev_loop;
        let mut world = self.decode_world(
            ctx,
            WorldLoad {
                streaming: config.streaming.is_some(),
                capture_sources: dev_loop,
                blob_layout: blob_layout.as_ref(),
            },
        )?;
        if dev_loop {
            compose::reserve_materials(ctx, &mut world);
        }

        let mut draws = self.assemble_draws(ctx, &world, config.streaming.as_ref())?;
        let fx = self.take_effects(ctx, &world, chunks.planet.as_ref(), &config.quality_ceiling);
        let planet_far_field = planet_far_field(&fx);
        let fog = fx.fog;
        settings.set_fog_built(fog.is_some());
        let probes = probe_placements(
            ctx,
            &draws.draw_objects,
            &draws.vertices,
            &draws.indices,
            fx.water_surfaces.iter().map(|w| &w.surface),
            &fx.glass_panels,
        );
        let counts = compose::ReadyCounts::of(&draws, &fx);

        let (hot_reload_sources, texture_name_slots) = dev_loop
            .then(|| self.open_to_edits(ctx, &mut world, &draws, &fx))
            .unzip();

        let project = self
            .state
            .as_ref()
            .map(|tree| tree.project_dir().to_path_buf());
        self.install_backend(
            ctx,
            BackendInputs {
                launch: &launch,
                config: &config,
                settings: &settings,
                project_dir: project.as_deref(),
                world: &mut world,
                draws: &mut draws,
                chunks: &chunks,
                fx,
            },
        )?;
        self.finalize_display_modes(ctx, &mut settings);
        self.adopt_backend(ctx, &mut settings, &probes, dev_loop);

        self.install_skinned(ctx, &mut world.skinned, dev_loop)?;

        self.setup_streaming(StreamingSetup {
            config: config.streaming,
            seed: draws.stream_seed,
            texture_payloads: world.texture_payloads.payloads,
            texture_locators: &world.textures.locators,
            cook_only_textures: &world.textures.cook_only,
            blob_layout: blob_layout.as_ref(),
            deferred_mesh_seeds: &world.mesh.deferred_seeds,
            voxel_world: chunks.voxels,
            planet: chunks.planet,
            planet_far_field,
            block_types: &chunks.block_types,
            material_map: &world.materials.map,
            live_edits: dev_loop,
        });

        self.finalize_backend_config(ctx, &mut settings);

        self.scene_flow = flow::start_flow(
            ctx,
            self.extractor.scene_visibility_mut(),
            crate::render::system::reach(&mut self.backend),
        );

        self.park_runtime_state(
            ctx,
            RuntimeHandoff {
                draw_object_count: counts.draw_objects,
                frames_in_flight: settings.resolved().graphics.frames_in_flight(),
                skinned_pool_reservations: &world.skinned.pool_reservations,
                fog,
                texture_name_slots,
                hot_reload_sources,
            },
        );
        compose::log_ready(&settings, &counts);
        ctx.insert_resource(SettingsSlot::new(settings));
        Some(())
    }
}
