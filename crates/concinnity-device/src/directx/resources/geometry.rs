//! The scene `DxContext` lends to the `SceneHost` defaults, whose streamed
//! geometry is staged for the next geometry submit (see `geometry_upload`), so no
//! write waits on the GPU. Also the blocking `write_geometry_region` helper for the
//! hot-reload paths that rewrite a region in place.

use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::backend::{GeometryEdit, SceneHost};
use concinnity_engine::render::scene_state::SceneState;
use windows::Win32::Graphics::Direct3D12::*;

use super::super::context::DxContext;
use super::super::texture::{one_shot_submit, transition_barrier};
use crate::directx::error::map_hresult;

impl SceneHost for DxContext {
    fn scene(&self) -> Option<&SceneState> {
        Some(&self.state)
    }

    fn scene_mut(&mut self) -> Option<&mut SceneState> {
        Some(&mut self.state)
    }

    fn edit_geometry(&mut self, edit: GeometryEdit<'_>) -> Option<RenderResult<()>> {
        let mut writer = self.geometry_uploads.get_mut().writer(&self.hw.alloc);
        Some(edit(&mut self.state, &mut writer))
    }
}

impl DxContext {
    // Copy `data` into a region of a DEFAULT-heap geometry buffer resting in
    // `usage_state`, through UPLOAD staging. The caller must `wait_idle` first,
    // since the COPY_DEST transition covers the whole resource.
    pub(in crate::directx) fn write_geometry_region(
        &self,
        dest: &ID3D12Resource,
        usage_state: D3D12_RESOURCE_STATES,
        offset: u64,
        data: &[u8],
    ) -> RenderResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let upload = self.hw.alloc.alloc_buffer(
            data.len() as u64,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        let mut ptr = std::ptr::null_mut::<std::ffi::c_void>();
        // SAFETY: the resource is a live CPU-visible buffer, and the out-parameter is a live local
        // that receives the mapping.
        unsafe { upload.Map(0, None, Some(&raw mut ptr)) }
            .map_err(|e| map_hresult(e.code(), "mesh region map"))?;
        // SAFETY: `ptr` is the mapping from the call above, of a buffer created to hold `data`,
        // which is a separate allocation, so the ranges cannot overlap.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len()) };
        // SAFETY: unmaps subresource 0 of `upload`, mapped above; the copy is done.
        unsafe { upload.Unmap(0, None) };
        one_shot_submit(&self.hw.device, &self.hw.command_queue, |cmd| {
            let to_dst = transition_barrier(dest, usage_state, D3D12_RESOURCE_STATE_COPY_DEST);
            // SAFETY: the one-shot list is recording, and the caller's `dest` is live.
            unsafe { cmd.ResourceBarrier(&[to_dst]) };
            // SAFETY: `dest` is in COPY_DEST from the barrier above, and `upload` holds `data`
            // and outlives the fence-waited submit.
            unsafe { cmd.CopyBufferRegion(dest, offset, &*upload, 0, data.len() as u64) };
            let back = transition_barrier(dest, D3D12_RESOURCE_STATE_COPY_DEST, usage_state);
            // SAFETY: the list is recording, and `dest` is still live.
            unsafe { cmd.ResourceBarrier(&[back]) };
        })
    }
}
