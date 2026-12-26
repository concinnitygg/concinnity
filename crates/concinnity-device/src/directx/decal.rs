//! The decal records on DirectX: the ones each of the frame's views picked, in
//! one persistently mapped upload buffer per frame in flight. The light cull
//! bins them into the cluster grid and the bindless main pass reads them as a
//! root SRV at t26.

use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::decal::MAX_DECAL_ROWS;
use concinnity_engine::render::uniforms::GpuDecal;
use windows::Win32::Graphics::Direct3D12::*;

use super::allocator::{DeviceAllocator, PooledBuffer};
use super::com;
use super::error::map_hresult;

// The bindless main root signature's parameter the records bind at.
pub(in crate::directx) const MAIN_DECAL_RECORDS_PARAM: u32 = 28;

// One frame's mapped records.
struct MappedCopy {
    buffer: PooledBuffer,
    ptr: *mut u8,
}

pub(in crate::directx) struct DecalState {
    copies: Vec<MappedCopy>,
}

impl DecalState {
    // One mapped copy per frame in flight, read only as far as the frame's
    // views picked decals.
    pub(in crate::directx) fn new(alloc: &DeviceAllocator, frames: usize) -> RenderResult<Self> {
        let bytes = size_of::<GpuDecal>() * MAX_DECAL_ROWS;
        let copies = (0..frames)
            .map(|_| {
                let buffer = alloc.alloc_buffer(
                    bytes as u64,
                    D3D12_HEAP_TYPE_UPLOAD,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                )?;
                let mut ptr = std::ptr::null_mut::<std::ffi::c_void>();
                // SAFETY: the resource is a live CPU-visible buffer, and the out-parameter is a
                // live local that receives the mapping.
                unsafe { buffer.Map(0, None, Some(&raw mut ptr)) }
                    .map_err(|e| map_hresult(e.code(), "map decal records"))?;
                Ok(MappedCopy {
                    buffer,
                    ptr: ptr.cast(),
                })
            })
            .collect::<RenderResult<Vec<_>>>()?;
        Ok(Self { copies })
    }

    // Copy the frame's `rows` into `frame`'s buffer. The caller has waited on
    // the frame's fence, so the GPU no longer reads it.
    pub(in crate::directx) fn upload(&self, rows: &[GpuDecal], frame: usize) {
        let Some(copy) = self.copies.get(frame) else {
            return;
        };
        let bytes = size_of_val(rows).min(size_of::<GpuDecal>() * MAX_DECAL_ROWS);
        // SAFETY: the copy holds `MAX_DECAL_ROWS` records and stays mapped for the
        // buffer's lifetime, and `bytes` is clamped to that length.
        unsafe {
            std::ptr::copy_nonoverlapping(rows.as_ptr().cast::<u8>(), copy.ptr, bytes);
        }
    }

    // The GPU address of `frame`'s copy, for a root SRV.
    pub(in crate::directx) fn gpu_va(&self, frame: usize) -> u64 {
        com::gpu_va(&self.copies[frame].buffer)
    }
}
