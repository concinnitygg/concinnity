//! A texture's texels on their way to the GPU: packed into an upload buffer at
//! the row pitch D3D12 asks for, then copied into the texture by a command list.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use windows::Win32::Graphics::Direct3D12::*;

use super::allocator::{DeviceAllocator, PooledBuffer, PooledTexture};
use super::com;
use super::error::map_hresult;
use super::texture::{one_shot_submit, transition_barrier};

// Where one subresource sits in the upload buffer, and how its rows are laid
// out there.
#[derive(Clone, Copy)]
struct Footprint {
    layout: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    // Rows in each depth slice; rows of blocks for a block-compressed format.
    rows: u32,
    row_bytes: u64,
}

impl Footprint {
    // How many tightly packed bytes fill the subresource.
    fn packed_len(&self) -> usize {
        self.row_count() * self.row_len()
    }

    fn row_count(&self) -> usize {
        self.rows as usize * self.layout.Footprint.Depth as usize
    }

    fn row_len(&self) -> usize {
        usize::saturating_from(self.row_bytes)
    }

    // Where in the upload buffer row `row` starts, counted across the depth
    // slices, which follow one another with no gap.
    fn row_offset(&self, row: usize) -> usize {
        usize::saturating_from(self.layout.Offset) + row * self.layout.Footprint.RowPitch as usize
    }
}

// A texture's texels waiting in an upload buffer. The buffer must outlive the
// copy, so it is kept until the GPU has run the list `record` wrote.
pub(super) struct StagedTexture {
    pub upload: PooledBuffer,
    footprints: Vec<Footprint>,
}

impl StagedTexture {
    // Pack `subresources`, each one's rows tightly packed, for the texture
    // `desc` describes. They come in subresource order: every level of the first
    // layer, then every level of the next.
    pub(super) fn new(
        alloc: &DeviceAllocator,
        desc: &D3D12_RESOURCE_DESC,
        subresources: &[&[u8]],
    ) -> RenderResult<Self> {
        let (footprints, total) = footprints(alloc.device(), desc, subresources.len());
        for (i, (footprint, texels)) in footprints.iter().zip(subresources).enumerate() {
            let needed = footprint.packed_len();
            if texels.len() < needed {
                return Err(RenderError::Other(format!(
                    "texture subresource {i} is {} bytes, need {needed}",
                    texels.len()
                )));
            }
        }

        let upload = alloc.alloc_buffer(
            total.max(4),
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        let mut mapped = std::ptr::null_mut::<std::ffi::c_void>();
        // SAFETY: the resource is a live CPU-visible buffer, and the out-parameter is a live local
        // that receives the mapping.
        unsafe { upload.Map(0, None, Some(&raw mut mapped)) }
            .map_err(|e| map_hresult(e.code(), "texture upload map"))?;
        for (footprint, texels) in footprints.iter().zip(subresources) {
            let row_len = footprint.row_len();
            for row in 0..footprint.row_count() {
                let src = &texels[row * row_len..(row + 1) * row_len];
                // SAFETY: `mapped` is the base of an upload buffer sized by `GetCopyableFootprints`
                // for every subresource, and `row_offset` is the start of a row inside this one's
                // footprint, so the offset stays in bounds.
                let dst = unsafe { mapped.cast::<u8>().add(footprint.row_offset(row)) };
                // SAFETY: the mapping has room for a whole row at `dst`, and the source is a
                // separate allocation, so the ranges cannot overlap.
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, row_len) };
            }
        }
        // SAFETY: the resource is live and this code mapped it, and nothing keeps the mapping past
        // this call.
        unsafe { upload.Unmap(0, None) };
        Ok(Self { upload, footprints })
    }

    // Record the copy into `texture`, which rests in `COPY_DEST`, and its move to
    // `after`.
    pub(super) fn record(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        texture: &ID3D12Resource,
        after: D3D12_RESOURCE_STATES,
    ) {
        for (i, footprint) in self.footprints.iter().enumerate() {
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: com::borrowed(&*self.upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint.layout,
                },
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: com::borrowed(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: u32::saturating_from(i),
                },
            };
            // SAFETY: the list is recording, the texture is in COPY_DEST, and both locations borrow
            // resources the caller keeps until the GPU has run the list.
            unsafe { cmd.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None) };
        }
        let barrier = transition_barrier(texture, D3D12_RESOURCE_STATE_COPY_DEST, after);
        // SAFETY: the list is recording, and the texture is live for the call.
        unsafe { cmd.ResourceBarrier(&[barrier]) };
    }
}

// Create the pooled texture `desc` describes, fill it with `subresources` (see
// [`StagedTexture::new`]) and wait for the copy. It rests in `after`.
pub(super) fn upload_pooled_texture(
    alloc: &DeviceAllocator,
    desc: &D3D12_RESOURCE_DESC,
    subresources: &[&[u8]],
    after: D3D12_RESOURCE_STATES,
) -> RenderResult<PooledTexture> {
    let texture = alloc.alloc_texture(
        desc,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let staged = StagedTexture::new(alloc, desc, subresources)?;
    one_shot_submit(alloc.device(), alloc.queue(), |cmd| {
        staged.record(cmd, &texture, after);
    })?;
    Ok(texture)
}

// Where the first `count` subresources of the texture `desc` describes sit in
// an upload buffer, and the size of that buffer.
fn footprints(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    count: usize,
) -> (Vec<Footprint>, u64) {
    let mut layouts = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count];
    let mut rows = vec![0u32; count];
    let mut row_bytes = vec![0u64; count];
    let mut total = 0u64;
    // SAFETY: a query on a live COM object; the descriptor it reads and the out-parameters it
    // fills, each `count` long, are live locals that outlive the call.
    unsafe {
        device.GetCopyableFootprints(
            desc,
            0,
            u32::saturating_from(count),
            0,
            Some(layouts.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            Some(row_bytes.as_mut_ptr()),
            Some(&raw mut total),
        );
    }
    let footprints = layouts
        .into_iter()
        .zip(rows)
        .zip(row_bytes)
        .map(|((layout, rows), row_bytes)| Footprint {
            layout,
            rows,
            row_bytes,
        })
        .collect();
    (footprints, total)
}

#[cfg(test)]
mod tests;
