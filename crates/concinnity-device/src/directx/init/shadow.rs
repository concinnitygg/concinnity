//! Shadows: the cascade shadow map array with its depth-only pipeline, and the
//! spot shadow array with its per-slice projections.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::render_types::{
    self, NUM_SHADOW_CASCADES, ShadowUniforms, SpotShadowData,
};
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::backend::init::ShadowParams;
use windows::Win32::Graphics::Direct3D12::*;

use super::heap_layout::{DSV_FAR_SHADOW_SLOT, DSV_SHADOW_BASE_SLOT, DSV_SPOT_SHADOW_BASE_SLOT};
use super::{InitGpu, heaps};
use crate::directx::context::{Descriptors, Targets, align256};
use crate::directx::draw::far_shadow::FarShadowState;
use crate::directx::draw::shadow::ShadowState;
use crate::directx::draw::spot_shadow::SpotShadowState;
use crate::directx::mapped_blocks::MappedBlocks;
use crate::directx::texture::{
    create_fallback_shadow_array, create_far_shadow_map, create_shadow_map_array,
    write_far_shadow_srv,
};

pub(super) fn build_shadow(
    gpu: &InitGpu<'_>,
    descriptors: &Descriptors,
    targets: &Targets,
    shadows: &ShadowParams,
) -> RenderResult<ShadowState> {
    let hw = gpu.hw;
    let dsv_descriptor_size = heaps::descriptor_size(&hw.device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    // Shadow cascades, gated on `Shadows.map_size` (0 disables). Disabled, a
    // 1x1 far-plane Texture2DArray keeps the binding type and lights everything.
    let effective_shadow_size = shadows.map_size;
    let extent = render_types::shadow_array_extent(
        effective_shadow_size,
        u32::saturating_from(NUM_SHADOW_CASCADES),
    );
    let (shadow_resource_opt, shadow_dsvs, shadow_srv_gpu) = if effective_shadow_size > 0 {
        let (sm, dsvs) = create_shadow_map_array(
            &hw.device,
            extent.size,
            extent.layers,
            heaps::cpu_handle(
                &targets.depth.heap,
                dsv_descriptor_size,
                DSV_SHADOW_BASE_SLOT,
            ),
            dsv_descriptor_size,
            descriptors.slot_cpu(0),
            descriptors.slot_gpu(0),
        )?;
        (Some(sm), dsvs, descriptors.slot_gpu(0))
    } else {
        let fb = create_fallback_shadow_array(
            &hw.alloc,
            descriptors.slot_cpu(0),
            descriptors.slot_gpu(0),
        )?;
        (Some(fb), Vec::new(), descriptors.slot_gpu(0))
    };

    let far = if effective_shadow_size > 0 && shadows.far_map_size > 0 {
        let dsv = heaps::cpu_handle(
            &targets.depth.heap,
            dsv_descriptor_size,
            DSV_FAR_SHADOW_SLOT,
        );
        Some(build_far_shadow(gpu, dsv, shadows.far_map_size)?)
    } else {
        None
    };

    let far_srv_slot = descriptors.layout.far_shadow_srv_slot;
    write_far_shadow_srv(
        &hw.device,
        far.as_ref().map(|far| &far.map),
        descriptors.slot_cpu(far_srv_slot),
    );

    Ok(ShadowState {
        resource: shadow_resource_opt,
        dsvs: shadow_dsvs,
        map_size: effective_shadow_size,
        layers: extent.layers,
        srv_gpu: shadow_srv_gpu,
        far,
        far_srv_gpu: descriptors.slot_gpu(far_srv_slot),
    })
}

// The far shadow's D16 map, its DSV at `dsv`, and one one-matrix
// `ShadowUniforms` block per frame in flight: the view redraws every few frames
// through a fresh projection, so each frame writes its own block.
fn build_far_shadow(
    gpu: &InitGpu<'_>,
    dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
    size: u32,
) -> RenderResult<FarShadowState> {
    let hw = gpu.hw;
    Ok(FarShadowState {
        map: create_far_shadow_map(&hw.device, size, dsv)?,
        dsv,
        size,
        uniforms: MappedBlocks::new(&hw.alloc, size_of::<ShadowUniforms>(), "map far shadow ubo")?,
    })
}

pub(super) fn build_spot_shadow(
    gpu: &InitGpu<'_>,
    descriptors: &Descriptors,
    targets: &Targets,
    // The shadowed spots, and the slices there is room for.
    (spot_shadows, slices): (&[SpotShadowData], usize),
    shadow_map_size: u32,
) -> RenderResult<SpotShadowState> {
    let hw = gpu.hw;
    let spot_shadow_srv_slot = descriptors.layout.spot_shadow_srv_slot;
    let dsv_descriptor_size = heaps::descriptor_size(&hw.device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    debug_assert!(spot_shadows.len() <= slices, "a slice per shadowed spot");
    // Spot shadows: every slice at a quarter the cascade resolution. A 1x1 fallback keeps the SRV valid.
    let spot_shadow_slice_size = render_types::spot_shadow_slice_size(shadow_map_size);
    let (spot_shadow_resource, spot_shadow_dsvs) = if slices == 0 {
        let fb = create_fallback_shadow_array(
            &hw.alloc,
            descriptors.slot_cpu(spot_shadow_srv_slot),
            descriptors.slot_gpu(spot_shadow_srv_slot),
        )?;
        (Some(fb), Vec::new())
    } else {
        let (sm, dsvs) = create_shadow_map_array(
            &hw.device,
            spot_shadow_slice_size,
            u32::saturating_from(slices),
            heaps::cpu_handle(
                &targets.depth.heap,
                dsv_descriptor_size,
                DSV_SPOT_SHADOW_BASE_SLOT,
            ),
            dsv_descriptor_size,
            descriptors.slot_cpu(spot_shadow_srv_slot),
            descriptors.slot_gpu(spot_shadow_srv_slot),
        )?;
        (Some(sm), dsvs)
    };
    // The per-slice projections, never empty: without a shadowed spot the
    // shader never indexes it (every `shadow_index` is -1) but the root SRV
    // must still be valid.
    let slots = slices.max(1);
    let spot_shadow_buffer = hw.alloc.alloc_buffer(
        align256((slots * size_of::<SpotShadowData>()) as u64),
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )?;
    // One `ShadowUniforms` per slice, each carrying that spot's matrix in
    // `light_vps[0]`, so the shared shadow vertex shader renders a spot
    // slice by pushing cascade_idx = 0. The projections change only with the
    // lights, so unlike the cascade UBO this needs no per-frame ring.
    let spot_shadow_ubo_stride = align256(size_of::<ShadowUniforms>() as u64);
    let spot_shadow_ubo = hw.alloc.alloc_buffer(
        spot_shadow_ubo_stride * slots as u64,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )?;

    let mut state = SpotShadowState {
        resource: spot_shadow_resource,
        dsvs: spot_shadow_dsvs,
        srv_gpu: descriptors.slot_gpu(spot_shadow_srv_slot),
        buffer: spot_shadow_buffer,
        ubo: spot_shadow_ubo,
        ubo_stride: spot_shadow_ubo_stride,
        slice_size: spot_shadow_slice_size,
        frusta: Vec::new(),
        render_mask: 0,
    };
    state.rewrite(spot_shadows)?;
    Ok(state)
}
