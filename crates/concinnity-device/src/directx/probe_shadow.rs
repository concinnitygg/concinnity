//! The sun shadow a reflection-probe capture shades with: a cascade array drawn
//! once around the probe with the capture's first face, from the capture's own
//! records, and freed with the capture. What it covers is
//! `render::shadow::capture`'s. It holds the casters the faces draw, so skinned
//! meshes, grass blades and raymarched volumes, which no face draws here, cast
//! nothing into it.
//!
//! The main root signature reaches the shadow array and the environment's two
//! cubes as one table, so the map takes a reserved block of three SRVs. One
//! capture is in flight at a time, and the block is rewritten as it starts.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::frustum::Frustum;
use concinnity_engine::gfx::render_types::ShadowUniforms;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::shadow::capture::{
    CAPTURE_SHADOW_CASCADES, CAPTURE_SHADOW_MAP_SIZE,
};
use windows::Win32::Graphics::Direct3D12::*;

use super::atmosphere::environment_cubes;
use super::context::DxContext;
use super::cull::{RegionCull, ShadowCullViews};
use super::descriptor_slot::SrvSlot;
use super::draw::shadow::ShadowView;
use super::probe::create_dsv_heap;
use super::texture::{
    GpuResource, create_shadow_map_array, transition_barrier, write_environment_srvs,
};

const CASCADES: usize = CAPTURE_SHADOW_CASCADES as usize;

/// Descriptors a capture's shadow table reserves in the SRV heap: the map, the
/// irradiance cube and the prefiltered cube.
pub(in crate::directx) const PROBE_SHADOW_SRV_SLOTS: usize = 3;

// One capture's shadow: its map, and a cull region per cascade over the
// capture's records.
pub(in crate::directx) struct CaptureShadow {
    map: GpuResource<ID3D12Resource>,
    _dsv_heap: ID3D12DescriptorHeap,
    dsvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    views: ShadowCullViews,
    light_vps: [[[f32; 4]; 4]; CASCADES],
}

impl CaptureShadow {
    // The table the faces bind in place of the frame's shadow table.
    pub(in crate::directx) fn table(&self) -> SrvSlot {
        self.map.srv_gpu
    }
}

impl DxContext {
    // The block a capture starting now from `eye` shades with: its own
    // cascades, or the frame's empty set in a world without sun shadows.
    pub(in crate::directx) fn capture_shadow_uniforms(&self, eye: [f32; 3]) -> ShadowUniforms {
        let plan = &self.state.planner.shadow;
        if self.capture_draws_shadow() {
            plan.capture_uniforms(eye, self.state.lights.sun().direction)
        } else {
            plan.uniforms
        }
    }

    fn capture_draws_shadow(&self) -> bool {
        !self.shadow.dsvs.is_empty() && self.shadow_views_drawable()
    }

    // The shadow of a capture shading with `uniforms`, its map not drawn yet.
    // `None` without sun shadows.
    pub(in crate::directx) fn new_capture_shadow(
        &self,
        uniforms: &ShadowUniforms,
    ) -> RenderResult<Option<CaptureShadow>> {
        if !self.capture_draws_shadow() {
            return Ok(None);
        }
        let device = &self.hw.device;
        let dsv_heap = create_dsv_heap(device, CAPTURE_SHADOW_CASCADES)?;
        // SAFETY: a property query on a live descriptor heap; it only reads.
        let dsv_base = unsafe { dsv_heap.GetCPUDescriptorHandleForHeapStart() };
        // SAFETY: a property query on a live device; it only reads.
        let dsv_stride = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize
        };
        let base_slot = self.descriptors.layout.probe_shadow_srv_base_slot;
        let (map, dsvs) = create_shadow_map_array(
            device,
            CAPTURE_SHADOW_MAP_SIZE,
            CAPTURE_SHADOW_CASCADES,
            dsv_base,
            dsv_stride,
            self.descriptors.slot_cpu(base_slot),
            self.descriptors.slot_gpu(base_slot),
        )?;
        self.write_capture_shadow_environment();
        Ok(Some(CaptureShadow {
            map,
            _dsv_heap: dsv_heap,
            dsvs,
            views: ShadowCullViews::new(device, CASCADES, self.cull.bucket_stride)?,
            light_vps: std::array::from_fn(|c| uniforms.light_vps[c]),
        }))
    }

    // Name the environment's cubes in the capture table, after the map. Called
    // as a capture starts, and with the GPU idle when the environment reloads.
    pub(in crate::directx) fn write_capture_shadow_environment(&self) {
        write_environment_srvs(
            &self.hw.device,
            environment_cubes(self.atmosphere.as_ref(), &self.scene.env_map),
            self.descriptors
                .slot_cpu(self.descriptors.layout.probe_shadow_srv_base_slot + 1),
            self.descriptors.srv_descriptor_size,
        );
    }

    // Cull the records of ring slot `slot` into each of the capture's cascades
    // and draw them, leaving the map ready to sample. `ubo_gva` holds the
    // uniforms the shadow was made with.
    pub(in crate::directx) fn encode_capture_shadow(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        slot: usize,
        shadow: &CaptureShadow,
        ubo_gva: u64,
    ) {
        let regions: [_; CASCADES] = std::array::from_fn(|c| RegionCull {
            region: c,
            frustum: Frustum::from_shadow(shadow.light_vps[c]),
            ..RegionCull::EMPTY
        });
        self.encode_capture_shadow_culls(cmd, slot, &shadow.views, &regions);

        let sampled = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        let depth = D3D12_RESOURCE_STATE_DEPTH_WRITE;
        // SAFETY: the list is recording, and the capture owns the map, which rests sampled.
        unsafe { cmd.ResourceBarrier(&[transition_barrier(&shadow.map.resource, sampled, depth)]) };
        Self::set_shadow_raster_state(cmd, CAPTURE_SHADOW_MAP_SIZE);
        self.bind_shadow_views(cmd, slot, self.cull.shadow_bindless_pso.as_ref());
        for (c, &dsv) in shadow.dsvs.iter().enumerate() {
            Self::clear_shadow_slice(cmd, dsv);
            self.draw_shadow_view(
                cmd,
                slot,
                ShadowView {
                    dsv,
                    ubo_gva,
                    vp_index: u32::saturating_from(c),
                    lists: self.shadow_lists(&shadow.views, c),
                },
            );
        }
        // SAFETY: as above, with the map in DEPTH_WRITE.
        unsafe { cmd.ResourceBarrier(&[transition_barrier(&shadow.map.resource, depth, sampled)]) };
    }
}
