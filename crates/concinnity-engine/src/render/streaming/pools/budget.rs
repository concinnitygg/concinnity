//! What the streaming pools may hold: each pool's resident-byte budget, and the
//! device headroom and draw records a voxel world's chunk window or a planet's
//! tiles need.

use crate::environment::planet::MAX_RESIDENT_TILES;
use crate::gfx::mesh_payload::Vertex;
use crate::render::streaming::chunk_window::{max_full_detail_chunks, max_resident_chunks};
use crate::render::streaming::pools::tile_mesh_size;
use concinnity_core::math::SaturatingFrom;

/// Default share of the GPU's reported memory the texture pool may hold.
pub const TEXTURE_VRAM_FRACTION: f64 = 0.50;
/// Default share of the GPU's reported memory the mesh pool may hold.
pub const MESH_VRAM_FRACTION: f64 = 0.30;
/// Share of the GPU's reported memory a voxel world's chunks may hold. Chunk
/// streaming takes no user override, so this is always the budget.
pub const CHUNK_VRAM_FRACTION: f64 = 0.15;

// The most draw records a chunk window reserves, so a typo radius cannot
// demand gigabytes of record memory.
const MAX_CHUNK_RECORDS: u64 = 65536;

// The most device memory a chunk window's geometry headroom takes, on each of
// the vertex and index buffers, before rounding down to whole vertices and
// indices.
const MAX_CHUNK_HEADROOM: u64 = 512 * 1024 * 1024;

/// A pool's resident-byte budget: a non-zero `override_mb` in mebibytes, or
/// else `fraction` of the GPU's reported memory. `None` (count-only
/// residency) when neither is known.
pub fn derive_byte_budget(override_mb: u32, gpu_memory_bytes: u64, fraction: f64) -> Option<u64> {
    if override_mb != 0 {
        return Some(u64::from(override_mb) * 1024 * 1024);
    }
    if gpu_memory_bytes == 0 {
        return None;
    }
    Some(u64::saturating_from(gpu_memory_bytes as f64 * fraction))
}

/// The draw records a chunk window reaching `far_radius` reserves: one for
/// every chunk it can hold resident, capped.
fn chunk_reserve_count(far_radius: u32) -> usize {
    max_resident_chunks(far_radius).min(MAX_CHUNK_RECORDS) as usize
}

/// The chunk draw records a world reserves: a voxel world's window reaching
/// `voxel_far_radius`, else every tile a planet holds resident, else none.
pub fn chunk_record_reserve(voxel_far_radius: Option<u32>, planet: bool) -> usize {
    match voxel_far_radius {
        Some(far) => chunk_reserve_count(far),
        None if planet => MAX_RESIDENT_TILES,
        None => 0,
    }
}

/// The vertex and index bytes a planet's terrain takes: every resident tile's
/// vertices at its largest mesh, and the one grid of indices they all draw
/// with the coarse grid a capture draws them through after it.
pub fn planet_tile_headroom() -> (usize, usize) {
    let (vertices, full) = tile_mesh_size();
    let indices = full
        + crate::environment::planet::tile_indices(crate::environment::planet::CAPTURE_TILE_STRIDE)
            .len();
    let bytes = |tiles: u64, count: usize, size: usize| {
        usize::try_from(tiles * count as u64 * size as u64).unwrap_or(usize::MAX)
    };
    (
        bytes(MAX_RESIDENT_TILES as u64, vertices, size_of::<Vertex>()),
        bytes(1, indices, size_of::<u32>()),
    )
}

/// The shape of a voxel world's chunk window, which sizes its headroom.
#[derive(Debug, Clone, Copy)]
pub struct ChunkWindowShape {
    /// Blocks along a chunk's X, Y and Z.
    pub chunk_blocks: [u32; 3],
    /// Full-detail chunks reach this far.
    pub near_radius: u32,
    /// Impostors reach this far.
    pub far_radius: u32,
    /// The impostor's coarse cell, in blocks.
    pub impostor_step: u32,
}

/// The vertex and index bytes a chunk window's worst-case residency takes:
/// full-detail meshes over the near band, impostors over the rest, each
/// buffer capped. Whole vertices and indices, cap included, so the buffers
/// stay a whole number of each for a geometry rebuild that reads them back.
pub fn chunk_headroom(shape: ChunkWindowShape) -> (usize, usize) {
    let near_chunks = max_full_detail_chunks(shape.near_radius);
    let far_chunks = max_resident_chunks(shape.far_radius).saturating_sub(near_chunks);
    let [bx, _, bz] = shape.chunk_blocks.map(u64::from);

    // The cook bounds no chunk dimension above, so every product saturates
    // and the cap below holds a huge chunk to it.

    // A generous face count for rolling terrain; an over-budget chunk fails
    // its add rather than overrunning the buffer. Indices widen to u32.
    let faces = bx.saturating_mul(bz).saturating_mul(4);
    let full_vertices = faces.saturating_mul(4).min(u64::from(u16::MAX));
    let full_indices = faces.saturating_mul(6);

    // One quad per coarse cell plus a perimeter skirt.
    let step = u64::from(shape.impostor_step.max(1));
    let (nx, nz) = (bx.div_ceil(step), bz.div_ceil(step));
    let quads = nx
        .saturating_mul(nz)
        .saturating_add(nx.saturating_add(nz).saturating_mul(2));
    let impostor_vertices = quads.saturating_mul(4);
    let impostor_indices = quads.saturating_mul(6);

    let total = |near: u64, far: u64| {
        near_chunks
            .saturating_mul(near)
            .saturating_add(far_chunks.saturating_mul(far))
    };
    let vertices = total(full_vertices, impostor_vertices);
    let indices = total(full_indices, impostor_indices);
    (
        capped_bytes(vertices, size_of::<Vertex>()),
        capped_bytes(indices, size_of::<u32>()),
    )
}

// The bytes `count` elements of `stride` take, capped at the most whole
// elements that fit in `MAX_CHUNK_HEADROOM`.
fn capped_bytes(count: u64, stride: usize) -> usize {
    let stride = stride as u64;
    usize::saturating_from(count.min(MAX_CHUNK_HEADROOM / stride) * stride)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;
    const VRAM: u64 = 8 * 1024 * MIB;

    #[test]
    fn an_override_wins_over_the_gpu_memory() {
        assert_eq!(
            derive_byte_budget(256, VRAM, TEXTURE_VRAM_FRACTION),
            Some(256 * MIB)
        );
        assert_eq!(
            derive_byte_budget(64, 0, MESH_VRAM_FRACTION),
            Some(64 * MIB)
        );
    }

    #[test]
    fn without_an_override_the_budget_is_a_share_of_the_gpu_memory() {
        assert_eq!(
            derive_byte_budget(0, VRAM, TEXTURE_VRAM_FRACTION),
            Some(VRAM / 2)
        );
        assert_eq!(
            derive_byte_budget(0, VRAM, CHUNK_VRAM_FRACTION),
            Some(u64::saturating_from(VRAM as f64 * 0.15))
        );
        assert_eq!(derive_byte_budget(0, 0, MESH_VRAM_FRACTION), None);
    }

    // Every chunk the window can hold gets a record, until the cap.
    #[test]
    fn the_chunk_reserve_covers_the_resident_window() {
        for far in [0, 2, 5, 10] {
            assert_eq!(chunk_reserve_count(far) as u64, max_resident_chunks(far));
        }
        assert_eq!(chunk_reserve_count(500) as u64, MAX_CHUNK_RECORDS);
    }

    #[test]
    fn a_voxel_window_wins_over_a_planet_for_the_record_reserve() {
        assert_eq!(chunk_record_reserve(Some(2), true), chunk_reserve_count(2));
        assert_eq!(chunk_record_reserve(None, true), MAX_RESIDENT_TILES);
        assert_eq!(chunk_record_reserve(None, false), 0);
    }

    #[test]
    fn the_planet_headroom_holds_every_tiles_vertices_and_one_shared_grid() {
        let (vertices, indices) = tile_mesh_size();
        let coarse = crate::environment::planet::tile_indices(
            crate::environment::planet::CAPTURE_TILE_STRIDE,
        )
        .len();
        let (vtx, idx) = planet_tile_headroom();
        assert_eq!(vtx, MAX_RESIDENT_TILES * vertices * size_of::<Vertex>());
        assert_eq!(idx, (indices + coarse) * size_of::<u32>());
    }

    // Impostors cost less headroom than full chunks over the same window, and
    // a huge radius is capped.
    #[test]
    fn the_headroom_sizes_each_band_and_is_capped() {
        let shape = |near, far| ChunkWindowShape {
            chunk_blocks: [16, 64, 16],
            near_radius: near,
            far_radius: far,
            impostor_step: 4,
        };
        let full = chunk_headroom(shape(4, 4));
        let banded = chunk_headroom(shape(1, 4));
        assert!(banded.0 < full.0 && banded.1 < full.1);
        let vertex = size_of::<Vertex>() as u64;
        let index = size_of::<u32>() as u64;
        assert_eq!(
            chunk_headroom(shape(200, 200)),
            (
                usize::saturating_from(MAX_CHUNK_HEADROOM / vertex * vertex),
                usize::saturating_from(MAX_CHUNK_HEADROOM / index * index)
            )
        );
    }

    // No chunk dimension is bounded above, so the largest one saturates to
    // the cap instead of overflowing.
    #[test]
    fn the_largest_chunk_saturates_to_the_cap() {
        let huge = chunk_headroom(ChunkWindowShape {
            chunk_blocks: [u32::MAX; 3],
            near_radius: 1,
            far_radius: 4,
            impostor_step: 1,
        });
        let capped = chunk_headroom(ChunkWindowShape {
            chunk_blocks: [16, 64, 16],
            near_radius: 200,
            far_radius: 200,
            impostor_step: 4,
        });
        assert_eq!(huge, capped);
    }
}
