use windows::Win32::Graphics::Dxgi::Common::*;

use super::super::committed::texture_2d_desc;
use super::super::test_gpu::test_allocator;
use super::*;

// `len` bytes that differ from their neighbors and from one `seed` to the next.
fn texels(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .map(|i| u8::saturating_from((i * 7 + seed * 31) % 251))
        .collect()
}

// Read `count` subresources of `texture`, which rests in `state`, back as
// tightly packed rows.
fn read_back(
    alloc: &DeviceAllocator,
    texture: &ID3D12Resource,
    desc: &D3D12_RESOURCE_DESC,
    count: usize,
    state: D3D12_RESOURCE_STATES,
) -> Vec<Vec<u8>> {
    let (footprints, total) = footprints(alloc.device(), desc, count);
    let readback = alloc
        .alloc_buffer(
            total,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .expect("readback buffer");
    one_shot_submit(alloc.device(), alloc.queue(), |cmd| {
        let barrier = transition_barrier(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
        // SAFETY: the list is recording, and the texture is live for the call.
        unsafe { cmd.ResourceBarrier(&[barrier]) };
        for (i, footprint) in footprints.iter().enumerate() {
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: com::borrowed(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: u32::saturating_from(i),
                },
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: com::borrowed(&*readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint.layout,
                },
            };
            // SAFETY: the list is recording, and both resources outlive the waited submit.
            unsafe { cmd.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None) };
        }
    })
    .expect("readback copy");

    let mut mapped = std::ptr::null_mut::<std::ffi::c_void>();
    // SAFETY: the buffer is live and CPU-visible, and the out-parameter is a live local.
    unsafe { readback.Map(0, None, Some(&raw mut mapped)) }.expect("readback map");
    let read = footprints
        .iter()
        .map(|footprint| {
            (0..footprint.row_count())
                .flat_map(|row| {
                    // SAFETY: `row_offset` is the start of a row inside the mapped buffer.
                    let src = unsafe { mapped.cast::<u8>().add(footprint.row_offset(row)) };
                    // SAFETY: the buffer holds a whole row at `src`, and the GPU is done with it.
                    unsafe { std::slice::from_raw_parts(src, footprint.row_len()) }.to_vec()
                })
                .collect()
        })
        .collect();
    // SAFETY: this code mapped the buffer, and nothing keeps the mapping.
    unsafe { readback.Unmap(0, None) };
    read
}

// Upload `desc`'s subresources and check that the same texels come back.
fn round_trip(alloc: &DeviceAllocator, desc: &D3D12_RESOURCE_DESC, subresources: &[Vec<u8>]) {
    let slices: Vec<&[u8]> = subresources.iter().map(Vec::as_slice).collect();
    let state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    let texture = upload_pooled_texture(alloc, desc, &slices, state).expect("upload");
    let read = read_back(alloc, &texture, desc, slices.len(), state);
    assert!(read == subresources, "the texels changed on the way");
}

#[test]
fn a_mip_chain_uploads_every_level_on_gpu() {
    let Some(alloc) = test_allocator() else {
        return;
    };
    let desc = D3D12_RESOURCE_DESC {
        MipLevels: 3,
        ..texture_2d_desc(5, 6, DXGI_FORMAT_R8G8B8A8_UNORM)
    };
    round_trip(
        &alloc,
        &desc,
        &[texels(5 * 6 * 4, 0), texels(2 * 3 * 4, 1), texels(4, 2)],
    );
}

#[test]
fn block_rows_upload_whole_on_gpu() {
    let Some(alloc) = test_allocator() else {
        return;
    };
    // 8x12 texels are 2x3 blocks of 16 bytes.
    let desc = texture_2d_desc(8, 12, DXGI_FORMAT_BC7_UNORM);
    round_trip(&alloc, &desc, &[texels(2 * 3 * 16, 0)]);
}

#[test]
fn a_volume_uploads_every_slice_on_gpu() {
    let Some(alloc) = test_allocator() else {
        return;
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        DepthOrArraySize: 4,
        ..texture_2d_desc(3, 2, DXGI_FORMAT_R8G8B8A8_UNORM)
    };
    round_trip(&alloc, &desc, &[texels(3 * 2 * 4 * 4, 0)]);
}

#[test]
fn a_cube_uploads_every_face_and_level_on_gpu() {
    let Some(alloc) = test_allocator() else {
        return;
    };
    let desc = D3D12_RESOURCE_DESC {
        DepthOrArraySize: 6,
        MipLevels: 2,
        ..texture_2d_desc(2, 2, DXGI_FORMAT_R32G32B32A32_FLOAT)
    };
    let subresources: Vec<Vec<u8>> = (0..12)
        .map(|i| texels(if i % 2 == 0 { 64 } else { 16 }, i))
        .collect();
    round_trip(&alloc, &desc, &subresources);
}

#[test]
fn too_few_texels_are_refused_on_gpu() {
    let Some(alloc) = test_allocator() else {
        return;
    };
    let desc = D3D12_RESOURCE_DESC {
        MipLevels: 2,
        ..texture_2d_desc(2, 2, DXGI_FORMAT_R8G8B8A8_UNORM)
    };
    let error = StagedTexture::new(&alloc, &desc, &[&[0; 16], &[0; 3]])
        .err()
        .expect("short level 1");
    assert_eq!(
        error.to_string(),
        "texture subresource 1 is 3 bytes, need 4"
    );
}
