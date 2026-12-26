//! World-content effects: projected decals, volumetric fog, particles, water
//! surfaces, glass, the planar reflection set they share, and raymarched SDF
//! volumes. Each is built only when the world declares it, and a quality toggle
//! never rebuilds them.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::metal::context::{GlassState, RaymarchState, WaterState};
use crate::metal::decal::DecalState;
use crate::metal::fog::{FogState, build_fog_froxel_volume, build_fog_pipelines};
use crate::metal::init::{Features, InitGpu};
use crate::metal::planar::PlanarReflectionSet;
use crate::metal::post::post_device::MtlPostDevice;
use crate::metal::{glass, raymarch, raytrace, water};
use concinnity_engine::components::GlassPanel;
use concinnity_engine::environment::water::WaterBody;
use concinnity_engine::environment::water::ocean::OceanPlan;
use concinnity_engine::gfx::render_types::DrawObject;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::backend::init::SdfVolumeSource;
use concinnity_engine::render::decal::{DecalRecord, DecalSet, MAX_DECALS};
use concinnity_engine::render::environment::volumetric_fog::FogSettings;
use concinnity_engine::render::planar_reflection::PlanarReflectors;
use concinnity_engine::render::post::glass_reflection;

// The decal table, seeded by the authored decals, and the ring its GPU copies
// live in.
pub(in crate::metal::init) fn build_decals(
    gpu: &InitGpu<'_>,
    decals: &[DecalRecord],
) -> (DecalState, DecalSet) {
    let mut set = DecalSet::new(MAX_DECALS, gpu.frames_in_flight);
    set.seed(decals);
    (DecalState::new(gpu.frames_in_flight), set)
}

// The volumetric fog, built only when the world declares a `VolumetricFog`;
// without one the fog passes are skipped.
pub(in crate::metal::init) fn build_fog(
    gpu: &InitGpu<'_>,
    settings: Option<FogSettings>,
) -> RenderResult<Option<FogState>> {
    let device = &*gpu.hw.device;
    settings
        .map(|_| {
            Ok(FogState {
                volume: build_fog_froxel_volume(device)?,
                pipelines: build_fog_pipelines(device, gpu.hot_reload)?,
            })
        })
        .transpose()
}

// Water surfaces, built only with a `WaterSurface`: one tessellated grid per
// surface with its planar slot, beside the simulated oceans.
pub(in crate::metal::init) fn build_water(
    gpu: &InitGpu<'_>,
    water_surfaces: &[WaterBody],
    planar_slots: &[Option<usize>],
    ocean: &OceanPlan,
) -> RenderResult<WaterState> {
    let device = &*gpu.hw.device;
    let hot_reload = gpu.hot_reload;
    // The ray-traced reflections read the waves' slopes too, so a world without
    // water on a device that can trace still builds the stand-in arrays.
    let ocean = if !water_surfaces.is_empty() {
        Some(crate::metal::water_sim::OceanSim::build(
            device, ocean, hot_reload,
        )?)
    } else if raytrace::raytracing_supported(device) {
        Some(crate::metal::water_sim::OceanSim::stand_in(device)?)
    } else {
        None
    };
    let (pipelines, surfaces) = if water_surfaces.is_empty() {
        (None, Vec::new())
    } else {
        // RT variants build on any RT-capable device so a live toggle needs no
        // rebuild; the shader cannot compile without ray tracing.
        let pipelines = water::build_water_pipelines(
            device,
            raytrace::raytracing_supported(device),
            water_surfaces.iter().any(|b| b.sea.is_some()),
            hot_reload,
        )?;
        let mut records = Vec::with_capacity(water_surfaces.len());
        for (s, slot) in water_surfaces.iter().zip(planar_slots) {
            let mut record = water::build_water_surface_record(device, s)?;
            record.planar_slot = *slot;
            records.push(record);
        }
        (Some(pipelines), records)
    };
    Ok(WaterState {
        pipelines,
        surfaces,
        ocean,
        wake: concinnity_engine::render::environment::water::wake::WakeHistory::default(),
    })
}

// Translucent glass: the `GlassPanel` producer and the see-through mesh path.
pub(in crate::metal::init) fn build_glass(
    gpu: &InitGpu<'_>,
    post: &MtlPostDevice<'_>,
    glass_panels: &[GlassPanel],
    planar_slots: &[Option<usize>],
    draw_objects: &[DrawObject],
) -> RenderResult<GlassState> {
    let device = &*gpu.hw.device;
    let hot_reload = gpu.hot_reload;

    // Glass panels. Built only when the world declared ≥1 `GlassPanel`; rides
    // the same transparent pass as water. Per-panel world-space quads upload
    // once at init, each recording the planar slot `PlanarReflectors::plan` gave it.
    let (pipelines, panels) = if glass_panels.is_empty() {
        (None, Vec::new())
    } else {
        // RT variants build on any RT-capable device so a live toggle needs no
        // rebuild; the shader cannot compile without ray tracing.
        let pipelines = glass::build_glass_pipelines(
            device,
            raytrace::raytracing_supported(device),
            hot_reload,
        )?;
        let mut records = Vec::with_capacity(glass_panels.len());
        for (g, slot) in glass_panels.iter().zip(planar_slots) {
            let mut record = glass::build_glass_panel_record(device, g)?;
            record.planar_slot = *slot;
            records.push(record);
        }
        (Some(pipelines), records)
    };

    // See-through glass mesh pipelines, built on any RT-capable device whether
    // or not the world has panels.
    let mesh_pipelines = raytrace::raytracing_supported(device)
        .then(|| glass::build_glass_mesh_pipelines(device, hot_reload))
        .transpose()?;
    // See-through glass is opt-in per `Material::see_through`; this list drives
    // the transparent producer, the opaque-pass skip and the BLAS exclusion.
    let seethrough_mesh_indices: Vec<usize> = draw_objects
        .iter()
        .enumerate()
        .filter(|(_, o)| o.material.transparent != 0 && o.material.see_through != 0)
        .map(|(i, _)| i)
        .collect();

    let traces = pipelines
        .as_ref()
        .is_some_and(glass::GlassPipelines::traces)
        || (mesh_pipelines.is_some() && !seethrough_mesh_indices.is_empty());
    let accumulate = traces
        .then(|| glass_reflection::build_pipeline(post))
        .transpose()?;

    Ok(GlassState {
        pipelines,
        mesh_pipelines,
        accumulate,
        seethrough_mesh_indices,
        panels,
        reflection_targets: None,
    })
}

// The planar mirror targets, one set per assigned plane at the mirror
// resolution. Built only when the world has >=1 reflector holding a slot; the
// per-frame pass is additionally gated on what the transparent pass samples.
pub(in crate::metal::init) fn build_planar_reflection(
    gpu: &InitGpu<'_>,
    planar: PlanarReflectors,
    features: &Features,
) -> RenderResult<Option<PlanarReflectionSet>> {
    if planar.planes().is_empty() {
        return Ok(None);
    }
    Ok(Some(PlanarReflectionSet::new(
        &gpu.hw.device,
        planar,
        features.render,
        features.hdr_samples,
    )?))
}

// Raymarched SDF volumes. Each volume builds its own pipelines from the
// field the build compiled into its payload; the proxy-cube buffers are
// allocated once and shared across all volumes. Empty input list means
// both stay None / empty and the raymarch executor short-circuits.
pub(in crate::metal::init) fn build_raymarch(
    gpu: &InitGpu<'_>,
    sdf_volumes: &[SdfVolumeSource],
) -> RenderResult<RaymarchState> {
    let device = &*gpu.hw.device;
    let (volumes, cube_vertex_buffer, cube_index_buffer) = if sdf_volumes.is_empty() {
        (Vec::new(), None, None)
    } else {
        let mut records = Vec::with_capacity(sdf_volumes.len());
        for SdfVolumeSource {
            volume,
            fragment_source: payload,
            label,
        } in sdf_volumes
        {
            records.push(raymarch::build_raymarch_volume_record(
                device,
                volume,
                payload,
                gpu.hot_reload,
                label,
            )?);
        }
        let (vb, ib) = raymarch::build_raymarch_cube_buffers(device)?;
        (records, Some(vb), Some(ib))
    };
    Ok(RaymarchState {
        volumes,
        cube_vertex_buffer,
        cube_index_buffer,
    })
}
