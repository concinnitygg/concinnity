// The one place init assembles what the backend is built from.

use std::path::Path;

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::ecs::PipelineContext;
use concinnity_engine::launch::LaunchRequest;
use concinnity_engine::render::backend::init::{
    BackendInit, CaptureDirs, EmbeddedSurface, MediaPayloads, PlanarBudget, RenderRequirements,
    SceneData, WorldFx, WorldShader,
};
use concinnity_engine::render::frame::extract::gather_lights;
use concinnity_engine::render::light::capacity::LightCapacity;
use concinnity_engine::render::live_preview::lights::LIGHT_HEADROOM;
use concinnity_engine::render::live_preview::skinned::SKINNED_HEADROOM;
use concinnity_engine::render::streaming::pools::budget::chunk_record_reserve;
use concinnity_engine::render::world_load::far_band_shaders::far_band_shaders;
use concinnity_engine::render::world_load::world_scan::declares_frame_captures;
use concinnity_engine::settings::system::SettingsState;

use super::decode::WorldPayloads;
use super::{ChunkWorld, ResolvedRenderConfig, SceneDraws};

// What `assemble` reads. It takes the payloads only the backend needs out of
// `world` and `draws`, and borrows the rest.
pub(super) struct BackendInputs<'a> {
    pub(super) launch: &'a LaunchRequest,
    pub(super) config: &'a ResolvedRenderConfig,
    pub(super) settings: &'a SettingsState,
    // Where the project's files are, for a world that has any.
    pub(super) project_dir: Option<&'a Path>,
    pub(super) world: &'a mut WorldPayloads,
    pub(super) draws: &'a mut SceneDraws,
    pub(super) chunks: &'a ChunkWorld,
    pub(super) fx: WorldFx,
}

// Assemble the backend's construction inputs, and derive the world's render
// requirements from them: a world with no 3D content drops every scene-scoped
// feature before any backend resource is sized.
pub(super) fn assemble<'a>(
    ctx: &PipelineContext<'_>,
    inputs: BackendInputs<'a>,
) -> BackendInit<'a> {
    let BackendInputs {
        launch,
        config,
        settings,
        project_dir,
        world,
        draws,
        chunks,
        fx,
    } = inputs;
    let dev_loop = launch.dev_loop;
    let graphics = &settings.resolved().graphics;
    let planar = &config.quality_ceiling;

    let (light_data, light_uniforms) = gather_lights(ctx, config.world_ambient_intensity);
    let mut light_capacity = LightCapacity::of(&light_data);
    // A development loop takes live edits, which may add lights.
    if dev_loop {
        light_capacity = light_capacity.grown_by(LIGHT_HEADROOM);
    }

    let material_params = std::mem::take(&mut world.materials.params);
    let text_atlases = std::mem::take(&mut world.text_atlas_data);
    let draw_objects = std::mem::take(&mut draws.draw_objects);
    let instanced_clusters = std::mem::take(&mut draws.instanced_clusters);
    let far_bands = std::mem::take(&mut draws.far_bands);
    let (world, draws): (&'a WorldPayloads, &'a SceneDraws) = (world, draws);

    let planet = chunks.planet.is_some();
    let chunk_radius = chunks
        .voxels
        .as_ref()
        .map(|vw| u32::saturating_from(vw.impostor_radius()));
    let grass = far_band_shaders(
        world.shaders.shaders.len(),
        far_bands,
        super::planet_far_field(&fx).is_some(),
        planet,
    );

    let mut init = BackendInit {
        platform: crate::platform::current(),
        window: settings.window(),
        // Metal is unaffected: its layer is enabled by the CLI re-execing with
        // `MTL_DEBUG_LAYER`.
        validation: launch.resolve_validation(),
        graphics: graphics.clone(),
        // Restart-class: the main-pass pipelines, render targets and planar /
        // probe faces all bake the count, so a live AA toggle keeps it.
        hdr_samples: graphics.hdr_samples(),
        launch: config.launch,
        // A shipped run leaves shader hot-reload off, so the backend never
        // spawns the filesystem watcher.
        hot_reload: dev_loop,
        capture: launch.frame_capture()
            || concinnity_engine::launch::takes_screenshots(ctx)
            || declares_frame_captures(ctx),
        capture_dirs: CaptureDirs {
            project: project_dir.and_then(Path::to_str).unwrap_or_default(),
            screenshots: launch.screenshots_dir(),
        },
        embedded_surface: ctx.resource::<EmbeddedSurface>().copied(),
        scene: SceneData {
            vertices: &draws.vertices,
            indices: &draws.indices,
            draw_objects,
            instanced_clusters,
            // Sizes the GPU-cull buffers for the merged total; the skinned
            // geometry itself is uploaded after the build.
            n_skinned: world.skinned.draw_objects.len(),
            skinned_reserve: if dev_loop { SKINNED_HEADROOM } else { 0 },
            // Worst-case resident chunk count, so the GPU-cull buffers
            // reserve a chunk record region (0 for a non-voxel world).
            n_chunk_max: chunk_record_reserve(chunk_radius, planet),
            material_params,
        },
        // One entry per world Shader, indexed by ShaderHandle value; entry 0
        // is the world default program.
        shaders: world
            .shaders
            .shaders
            .iter()
            .zip(grass)
            .map(|(s, grass)| WorldShader {
                programs: s.programs.as_ref(),
                deferred: s.deferred,
                grass,
            })
            .collect(),
        media: MediaPayloads {
            textures: &world.texture_payloads.images,
            text_atlases,
            env_map_bytes: world.env_map_bytes.as_deref(),
            env_map_background: world.env_map_background,
            color_lut_bytes: world.color_lut_bytes.as_deref(),
        },
        light_uniforms,
        local_lights: light_data.lights,
        spot_shadows: light_data.spot_shadows,
        area_lights: light_data.area_lights,
        light_capacity,
        // Restart-required: the mirror targets are allocated once at backend
        // init, so the quality ceiling scales the engine capacity here.
        planar: PlanarBudget {
            planes: planar.planar_reflection_planes as usize,
            resolution: planar.planar_reflection_resolution,
        },
        fx,
        requirements: RenderRequirements::default(),
    };
    init.resolve_requirements();
    init
}
