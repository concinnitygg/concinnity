//! Spot shadow pass: one depth-only render per shadow-casting spot light into
//! its slice of the spot shadow array. Structurally the cascade pass with a
//! different projection source -- each slice is a `ShadowView` drawn by the
//! same GPU-driven shadow pipeline, whose uniforms hold that spot's
//! light-space matrix in slot 0 rather than the CSM cascade set.
//!
//! The matrices change only with the lights, so usually just the depth
//! contents refresh here. `spot_shadow.render_mask` (from
//! `SpotShadowScheduler`) picks which slices redraw; a skipped slice keeps the
//! depth it last rendered, which stays correct until a caster moves.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::frustum::Frustum;
use concinnity_engine::gfx::render_types::{ShadowUniforms, SpotShadowData};
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::{shadow::csm, shadow::spot};
use windows::Win32::Graphics::Direct3D12::*;

use super::shadow::ShadowView;
use super::upload_static_records;
use crate::directx::allocator::PooledBuffer;
use crate::directx::com;
use crate::directx::context::DxContext;
use crate::directx::descriptor_slot::SrvSlot;
use crate::directx::error::map_hresult;
use crate::directx::texture::GpuResource;

// Spot shadows: one depth slice per shadow-casting spot, with any room reserved
// for spots added live past them, plus each slice's projection. Without room
// for any a 1x1 fallback keeps the main pass's descriptors valid.
pub(in crate::directx) struct SpotShadowState {
    pub resource: Option<GpuResource<ID3D12Resource>>,
    // One DSV per slice; empty when there is room for no spot.
    pub dsvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    pub srv_gpu: SrvSlot,
    // `SpotShadowData` per slice, rewritten when the lights change.
    pub buffer: PooledBuffer,
    // One `ShadowUniforms` per slice with its matrix in `light_vps[0]`, so the
    // shared shadow pipeline renders it. Written with `buffer`.
    pub ubo: PooledBuffer,
    // 256-byte-aligned distance between consecutive slices in `ubo`.
    pub ubo_stride: u64,
    pub slice_size: u32,
    // Each live slice's light frustum, which its GPU cull keeps casters inside.
    pub frusta: Vec<Frustum>,
    // Slices re-rendered this frame (bit `i` = slice `i`), as the frame's plan
    // scheduled them; read by encode_spot_shadow_pass.
    pub render_mask: u32,
}

impl SpotShadowState {
    // Slices the world's shadowed spots hold, the first of those there is room
    // for.
    pub(crate) fn count(&self) -> u32 {
        u32::saturating_from(self.frusta.len())
    }

    // Write the slices' projections, which set how many slices are live. The
    // caller has drained the GPU: both buffers are single, read by every
    // in-flight frame.
    pub(in crate::directx) fn rewrite(
        &mut self,
        spot_shadows: &[SpotShadowData],
    ) -> RenderResult<()> {
        upload_static_records(&self.buffer, spot_shadows, "spot-shadow")?;
        write_spot_uniforms(&self.ubo, spot_shadows, self.ubo_stride)?;
        self.frusta = spot_shadows.iter().map(spot::slice_frustum).collect();
        Ok(())
    }

    // Slices that re-render this frame.
    pub(crate) fn refreshed_slices(&self) -> impl Iterator<Item = u32> {
        spot::refreshed_slices(self.render_mask, self.count())
    }

    // GPU address of slice `slice`'s baked `ShadowUniforms`.
    pub(crate) fn slice_ubo_gva(&self, slice: u32) -> u64 {
        debug_assert!(slice < self.count());
        let base = com::gpu_va(&self.ubo);
        base + u64::from(slice) * self.ubo_stride
    }
}

// Write each slice's `ShadowUniforms` (the spot's matrix in `light_vps[0]`)
// into `buf`, `stride` bytes apart. `buf` has room for a slot per slice.
fn write_spot_uniforms(
    buf: &ID3D12Resource,
    spot_shadows: &[SpotShadowData],
    stride: u64,
) -> RenderResult<()> {
    let mut ptr = std::ptr::null_mut::<std::ffi::c_void>();
    // SAFETY: the resource is a live CPU-visible buffer, and the out-parameter is a live
    // local that receives the mapping.
    unsafe { buf.Map(0, None, Some(&raw mut ptr)) }
        .map_err(|e| map_hresult(e.code(), "map spot-shadow UBO"))?;
    for (i, sd) in spot_shadows.iter().enumerate() {
        let mut u = csm::empty_shadow_uniforms();
        u.light_vps[0] = sd.light_vp;
        u.active_cascades = 1;
        // SAFETY: the mapping covers an UPLOAD-heap buffer created with a slot per slice, so
        // slot `i` at `stride` bytes apiece stays inside it.
        let dst = unsafe { ptr.cast::<u8>().add(i * usize::saturating_from(stride)) };
        // SAFETY: `dst` starts slot `i`, which holds one `ShadowUniforms`, and the source is a
        // separate allocation, so the ranges cannot overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const u).cast::<u8>(),
                dst,
                size_of::<ShadowUniforms>(),
            );
        }
    }
    // SAFETY: the resource is live and this code mapped it, and nothing keeps the mapping
    // past this call.
    unsafe { buf.Unmap(0, None) };
    Ok(())
}

impl DxContext {
    // One depth-only render per scheduled spot slice, culled against its
    // frustum like the cascades. Empty slices still clear.
    pub(in crate::directx) fn encode_spot_shadow_pass(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        frame_idx: usize,
    ) {
        if self.spot_shadow.count() == 0 {
            return;
        }
        Self::set_shadow_raster_state(cmd, self.spot_shadow.slice_size);
        for slice in self.spot_shadow.refreshed_slices() {
            Self::clear_shadow_slice(cmd, self.spot_shadow.dsvs[slice as usize]);
        }

        let Some(views) = self.cull.spot_views.get(frame_idx) else {
            return;
        };
        if !self.shadow_views_drawable() {
            return;
        }
        self.encode_spot_culls(cmd, frame_idx);
        self.bind_shadow_views(cmd, frame_idx, self.cull.shadow_bindless_pso.as_ref());
        for slice in self.spot_shadow.refreshed_slices() {
            self.draw_shadow_view(
                cmd,
                frame_idx,
                ShadowView {
                    dsv: self.spot_shadow.dsvs[slice as usize],
                    ubo_gva: self.spot_shadow.slice_ubo_gva(slice),
                    // Every spot slice carries its own matrix in `light_vps[0]`.
                    vp_index: 0,
                    lists: self.shadow_lists(views, slice as usize),
                },
            );
        }
    }
}
