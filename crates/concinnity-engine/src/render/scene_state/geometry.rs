//! Streamed geometry in the shared vertex and index buffers: where each mesh and
//! chunk is placed, and the bytes written there.
//!
//! The shared index buffer is `u32`-typed while mesh and chunk indices arrive
//! as `u16`, so every write widens them and every allocation is sized by the
//! `u32` stride. A streamed mesh keeps absolute indices (rebased onto its
//! vertex region); a chunk keeps mesh-relative ones and draws through
//! `base_vertex`, since it can land past the `u16` index range.

use crate::gfx::render_types::CaptureTiles;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use concinnity_core::math::SaturatingFrom;
use core::mem::size_of;

use super::{SceneState, caster_bounds};
use crate::environment::planet::{CAPTURE_TILE_STRIDE, tile_indices};
use crate::gfx::lod::bounds_finite;
use crate::gfx::mesh_payload::Vertex;
use crate::gfx::render_types::{DrawIndex, DrawObject, PlanetTileDraw};
use crate::render::backend::error::{RenderError, RenderResult};
use crate::render::backend::{ChunkMesh, LiveMesh, PlacedMesh};
use crate::render::buffers::range_alloc::RangeAllocator;
use crate::render::draw_list::{append_lod_slices, local_bounds};
use crate::render::slots::draw_slot::{self, SlotAlloc};

/// One of the two shared geometry buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometryBuffer {
    /// The shared vertex buffer.
    Vertex,
    /// The shared `u32` index buffer.
    Index,
}

/// Lands bytes in the shared geometry buffers. Each backend supplies one: a
/// write may go straight into CPU-visible memory or be staged for a copy that
/// runs ahead of the next GPU read of the buffer.
pub trait GeometryWriter {
    /// Write `bytes` into `buffer` at byte `offset`. The region was placed
    /// where no in-flight frame reads it.
    ///
    /// # Errors
    ///
    /// Returns an error if the write cannot be staged or recorded.
    fn write(&mut self, buffer: GeometryBuffer, offset: usize, bytes: &[u8]) -> RenderResult<()>;

    /// A region of `buffer` the scene no longer draws from. Default: nothing,
    /// since every pass skips a non-resident draw and a later placement
    /// overwrites the bytes in full.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend cannot release the region.
    fn release(&mut self, buffer: GeometryBuffer, offset: usize, len: usize) -> RenderResult<()> {
        let _ = (buffer, offset, len);
        Ok(())
    }

    /// Room for `bytes` of streamed writes is about to be needed. Default:
    /// nothing to prepare.
    fn reserve(&mut self, bytes: u64) {
        let _ = bytes;
    }
}

/// The byte-range allocators that place streamed meshes and chunks in the
/// shared buffers, one pair each. Both start empty and are seeded with
/// headroom: the meshes by [`SceneState::seed_mesh_streaming`] or by evicting
/// each build-time region, the chunks by the backend that grows the buffers.
#[derive(Default)]
pub struct GeometryPlacement {
    /// Streamed-mesh vertex ranges.
    pub mesh_vtx: RangeAllocator,
    /// Streamed-mesh index ranges.
    pub mesh_idx: RangeAllocator,
    /// Chunk vertex ranges.
    pub chunk_vtx: RangeAllocator,
    /// Chunk index ranges.
    pub chunk_idx: RangeAllocator,
    /// The index range every planet tile draws through its own `base_vertex`:
    /// all tiles share one grid topology, so it is written once and never
    /// freed with a tile.
    pub planet_tile_indices: Option<SharedIndices>,
    /// The coarse grid a capture draws planet tiles with, written beside
    /// [`Self::planet_tile_indices`] when those are a tile's full grid.
    pub capture_tiles: Option<CaptureTiles>,
}

/// An index range in the chunk pool that many chunks draw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedIndices {
    /// First index, in `u32` elements.
    pub offset: usize,
    /// The mesh-relative indices written there.
    pub indices: Vec<u16>,
}

impl GeometryPlacement {
    /// Forget every pool's free space and the shared tile range once the static
    /// buffers are repacked to fit their draws exactly: both named offsets in
    /// the old layout. Resident meshes and chunks own their repacked ranges and
    /// hand them back to the pools as they leave.
    pub fn forget_layout(&mut self) {
        self.mesh_vtx = RangeAllocator::new();
        self.mesh_idx = RangeAllocator::new();
        self.chunk_vtx = RangeAllocator::new();
        self.chunk_idx = RangeAllocator::new();
        self.planet_tile_indices = None;
        self.capture_tiles = None;
    }

    // The shared planet tile range, when `idxs` is the topology it holds.
    fn shared_tile_range(&self, idxs: &[u16]) -> Option<usize> {
        self.planet_tile_indices
            .as_ref()
            .filter(|shared| shared.indices == idxs)
            .map(|shared| shared.offset)
    }

    // Whether a chunk's index range at byte `offset` is the shared one.
    fn is_shared_index_range(&self, offset: u64) -> bool {
        self.planet_tile_indices
            .as_ref()
            .is_some_and(|shared| (shared.offset * size_of::<u32>()) as u64 == offset)
    }
}

// Place `v_len` vertex bytes and `i_len` index bytes, all or nothing, each on
// its own element boundary: a pool's headroom can start anywhere in its buffer.
// A full pool is `OutOfDeviceMemory`; when only the index pool is full the
// vertex range goes back at retire frame 0, since nothing wrote or drew it.
fn place_mesh(
    vtx: &mut RangeAllocator,
    idx: &mut RangeAllocator,
    v_len: usize,
    i_len: usize,
    what: impl Fn() -> String,
) -> RenderResult<(usize, usize)> {
    let v_off = vtx
        .alloc_aligned(v_len as u64, VERTEX_STRIDE)
        .ok_or_else(|| {
            RenderError::OutOfDeviceMemory(format!(
                "{}: no free vertex space for {v_len} bytes",
                what()
            ))
        })?;
    let Some(i_off) = idx.alloc_aligned(i_len as u64, INDEX_STRIDE) else {
        vtx.free(v_off, v_len as u64, 0);
        return Err(RenderError::OutOfDeviceMemory(format!(
            "{}: no free index space for {i_len} bytes",
            what()
        )));
    };
    Ok((usize::saturating_from(v_off), usize::saturating_from(i_off)))
}

// Write a freshly placed mesh's vertex and index bytes. A failed write hands
// both ranges back at `frame`, since no draw will ever read them.
fn write_placed(
    writer: &mut dyn GeometryWriter,
    vtx: &mut RangeAllocator,
    idx: &mut RangeAllocator,
    vertex: (usize, &[u8]),
    index: (usize, &[u8]),
    frame: u64,
) -> RenderResult<()> {
    let written = writer
        .write(GeometryBuffer::Vertex, vertex.0, vertex.1)
        .and_then(|()| writer.write(GeometryBuffer::Index, index.0, index.1));
    if written.is_err() {
        vtx.free(vertex.0 as u64, vertex.1.len() as u64, frame);
        idx.free(index.0 as u64, index.1.len() as u64, frame);
    }
    written
}

// Place and write a chunk's vertices alone, for a chunk drawing a shared index
// range. A failed write hands the range back at `frame`.
fn place_chunk_vertices(
    placement: &mut GeometryPlacement,
    verts: &[Vertex],
    frame: u64,
    writer: &mut dyn GeometryWriter,
) -> RenderResult<usize> {
    let len = size_of_val(verts);
    let v_off = placement
        .chunk_vtx
        .alloc_aligned(len as u64, VERTEX_STRIDE)
        .ok_or_else(|| {
            RenderError::OutOfDeviceMemory(format!(
                "add_chunk_mesh: no free vertex space for {len} bytes"
            ))
        })?;
    let v_off = usize::saturating_from(v_off);
    if let Err(e) = writer.write(GeometryBuffer::Vertex, v_off, bytemuck::cast_slice(verts)) {
        placement.chunk_vtx.free(v_off as u64, len as u64, frame);
        return Err(e);
    }
    Ok(v_off)
}

// Place and write the coarse grid a capture draws planet tiles through, when
// `full` is the tiles' full grid. `None` without room for it, which leaves a
// capture drawing every tile whole.
fn place_capture_tiles(
    placement: &mut GeometryPlacement,
    full: &[u16],
    frame: u64,
    writer: &mut dyn GeometryWriter,
) -> Option<CaptureTiles> {
    if full != tile_indices(1).as_slice() {
        return None;
    }
    let coarse = widen(&tile_indices(CAPTURE_TILE_STRIDE), 0);
    let len = size_of_val(coarse.as_slice()) as u64;
    let offset = placement.chunk_idx.alloc_aligned(len, INDEX_STRIDE)?;
    let offset = usize::saturating_from(offset);
    if writer
        .write(GeometryBuffer::Index, offset, bytemuck::cast_slice(&coarse))
        .is_err()
    {
        placement.chunk_idx.free(offset as u64, len, frame);
        return None;
    }
    Some(CaptureTiles {
        offset: u32::saturating_from(offset / size_of::<u32>()),
        count: u32::saturating_from(coarse.len()),
        full_count: u32::saturating_from(full.len()),
    })
}

// `indices` widened to the shared buffer's `u32` stride, offset by `base`.
fn widen(indices: &[u16], base: u32) -> Vec<u32> {
    indices.iter().map(|&i| u32::from(i) + base).collect()
}

// The vertex index a byte offset into the shared vertex buffer starts at. Every
// region is placed on a vertex boundary, so the division is exact.
fn vertex_base(vertex_offset: usize) -> usize {
    vertex_offset / size_of::<Vertex>()
}

const VERTEX_STRIDE: u64 = size_of::<Vertex>() as u64;
const INDEX_STRIDE: u64 = size_of::<u32>() as u64;

fn out_of_range(op: &str, draw_idx: DrawIndex) -> RenderError {
    RenderError::Other(format!("{op}: draw object {draw_idx} out of range"))
}

impl SceneState {
    /// Bring a streamed mesh resident: place its geometry wherever the mesh
    /// allocators find room, write it, and point the slot at it. `frame`
    /// reclaims the frees that have retired by then. The counts must match the
    /// slot's build-time `vertex_count` / `index_count`.
    pub(crate) fn upload_mesh(
        &mut self,
        draw_idx: DrawIndex,
        vertices: &[Vertex],
        indices: &[u16],
        frame: u64,
        writer: &mut dyn GeometryWriter,
    ) -> RenderResult<()> {
        let obj = self
            .draw
            .objects
            .get(draw_idx.index())
            .ok_or_else(|| out_of_range("upload_mesh", draw_idx))?;
        if vertices.len() != obj.vertex_count {
            return Err(RenderError::Other(format!(
                "upload_mesh: draw {} expects {} vertices, got {}",
                draw_idx,
                obj.vertex_count,
                vertices.len()
            )));
        }
        if indices.len() != obj.index_count {
            return Err(RenderError::Other(format!(
                "upload_mesh: draw {} expects {} indices, got {}",
                draw_idx,
                obj.index_count,
                indices.len()
            )));
        }

        let placement = &mut self.placement;
        placement.mesh_vtx.reclaim(frame);
        placement.mesh_idx.reclaim(frame);
        let (v_off, i_off) = place_mesh(
            &mut placement.mesh_vtx,
            &mut placement.mesh_idx,
            size_of_val(vertices),
            indices.len() * size_of::<u32>(),
            || format!("upload_mesh: draw {draw_idx}"),
        )?;
        let rebased = widen(indices, u32::saturating_from(vertex_base(v_off)));
        write_placed(
            writer,
            &mut placement.mesh_vtx,
            &mut placement.mesh_idx,
            (v_off, bytemuck::cast_slice(vertices)),
            (i_off, bytemuck::cast_slice(&rebased)),
            frame,
        )?;

        let obj = &mut self.draw.objects[draw_idx.index()];
        obj.vertex_offset = v_off;
        obj.index_offset = i_off / size_of::<u32>();
        obj.resident = true;
        self.gpu_dirty.rt_topology = true;
        Ok(())
    }

    /// Make a streamed mesh non-resident and return its regions to the mesh
    /// allocators, held until `retire_frame` so no frame still in flight has
    /// them reused underneath it.
    pub(crate) fn evict_mesh(
        &mut self,
        draw_idx: DrawIndex,
        retire_frame: u64,
        writer: &mut dyn GeometryWriter,
    ) -> RenderResult<()> {
        let obj = self
            .draw
            .objects
            .get(draw_idx.index())
            .ok_or_else(|| out_of_range("evict_mesh", draw_idx))?;
        let v_off = obj.vertex_offset;
        let v_len = obj.vertex_count * size_of::<Vertex>();
        let i_off = obj.index_offset * size_of::<u32>();
        let i_len = obj.index_count * size_of::<u32>();
        writer.release(GeometryBuffer::Vertex, v_off, v_len)?;
        writer.release(GeometryBuffer::Index, i_off, i_len)?;
        self.placement
            .mesh_vtx
            .free(v_off as u64, v_len as u64, retire_frame);
        self.placement
            .mesh_idx
            .free(i_off as u64, i_len as u64, retire_frame);
        self.draw.objects[draw_idx.index()].resident = false;
        self.gpu_dirty.rt_topology = true;
        Ok(())
    }

    /// Seed the mesh allocators with one headroom block per buffer, free from
    /// the start since nothing has been drawn, and let the writer prepare for
    /// that much streamed geometry.
    pub fn seed_mesh_streaming(
        &mut self,
        vtx_offset: u64,
        vtx_bytes: u64,
        idx_offset: u64,
        idx_bytes: u64,
        writer: &mut dyn GeometryWriter,
    ) {
        self.placement.mesh_vtx.free(vtx_offset, vtx_bytes, 0);
        self.placement.mesh_vtx.reclaim(0);
        self.placement.mesh_idx.free(idx_offset, idx_bytes, 0);
        self.placement.mesh_idx.reclaim(0);
        writer.reserve(vtx_bytes + idx_bytes);
    }

    /// Rewrite a slot's vertices, indices and LOD slices in place, at its
    /// existing offsets. Every count must match the slot's; a size change
    /// needs a full geometry rebuild instead. The per-LOD switch distances are
    /// refreshed, and the slot's geometry generation is bumped so the
    /// ray-tracing BLAS over the old triangles is rebuilt.
    ///
    /// No fence orders this against frames in flight, which suits a
    /// human-paced live edit and nothing on a steady-state path.
    pub(crate) fn update_mesh_geometry(
        &mut self,
        draw_idx: DrawIndex,
        vertices: &[Vertex],
        indices: &[u16],
        lod_alternates: &[(f32, Vec<u16>)],
        writer: &mut dyn GeometryWriter,
    ) -> RenderResult<()> {
        let obj = self
            .draw
            .objects
            .get(draw_idx.index())
            .ok_or_else(|| out_of_range("update_mesh_geometry", draw_idx))?;
        check_in_place_counts(obj, draw_idx, vertices, indices, lod_alternates)?;

        let base = u32::saturating_from(vertex_base(obj.vertex_offset));
        let v_off = obj.vertex_offset;
        let i_off = obj.index_offset * size_of::<u32>();
        let lod_offsets: Vec<usize> = obj
            .lod_alternates
            .iter()
            .map(|s| s.index_offset * size_of::<u32>())
            .collect();
        writer.write(
            GeometryBuffer::Vertex,
            v_off,
            bytemuck::cast_slice(vertices),
        )?;
        let rebased = widen(indices, base);
        writer.write(GeometryBuffer::Index, i_off, bytemuck::cast_slice(&rebased))?;
        for ((_, alt), &offset) in lod_alternates.iter().zip(&lod_offsets) {
            let rebased = widen(alt, base);
            writer.write(
                GeometryBuffer::Index,
                offset,
                bytemuck::cast_slice(&rebased),
            )?;
        }

        let slot = &mut self.draw.objects[draw_idx.index()];
        for ((switch_distance, _), slice) in
            lod_alternates.iter().zip(slot.lod_alternates.iter_mut())
        {
            slice.switch_distance = *switch_distance;
        }
        slot.geometry_generation = slot.geometry_generation.wrapping_add(1);
        self.gpu_dirty.rt_topology = true;
        Ok(())
    }

    /// Place `mesh` in the chunk headroom the way a build-time mesh is laid
    /// out: its vertices, then LOD0's indices and each alternate's, rebased
    /// onto the vertex range. Nothing draws it until a draw names it.
    pub(crate) fn place_live_mesh(
        &mut self,
        mesh: &LiveMesh<'_>,
        writer: &mut dyn GeometryWriter,
    ) -> RenderResult<PlacedMesh> {
        let LiveMesh {
            verts,
            idxs,
            lod_alternates,
        } = *mesh;
        if verts.is_empty() || idxs.is_empty() {
            return Err(RenderError::Other("place_live_mesh: empty mesh".into()));
        }
        let index_count = idxs.len() + lod_alternates.iter().map(|(_, a)| a.len()).sum::<usize>();
        let placement = &mut self.placement;
        // The headroom is seeded free at frame 0, and nothing a frame may
        // still read is retired then, so taking what was freed then is safe
        // between frames.
        placement.chunk_vtx.reclaim(0);
        placement.chunk_idx.reclaim(0);
        let (v_off, i_off) = place_mesh(
            &mut placement.chunk_vtx,
            &mut placement.chunk_idx,
            size_of_val(verts),
            index_count * size_of::<u32>(),
            || "place_live_mesh".into(),
        )?;
        let base = u32::saturating_from(vertex_base(v_off));
        let mut indices = widen(idxs, base);
        let first = i_off / size_of::<u32>();
        let mut lod_slices = append_lod_slices(&mut indices, lod_alternates, base);
        for slice in &mut lod_slices {
            slice.index_offset += first;
        }
        write_placed(
            writer,
            &mut placement.chunk_vtx,
            &mut placement.chunk_idx,
            (v_off, bytemuck::cast_slice(verts)),
            (i_off, bytemuck::cast_slice(&indices)),
            0,
        )?;
        let (lo, hi) = local_bounds(verts);
        Ok(PlacedMesh {
            vertex_offset: v_off,
            vertex_count: verts.len(),
            index_offset: first,
            index_count: idxs.len(),
            lod_alternates: lod_slices,
            bounds: bounds_finite(lo, hi).then_some((lo, hi)),
        })
    }

    /// Place one streamed chunk in the chunk headroom and write its draw at
    /// `dst`. A chunk with `bounds` is culled by its box placed at its model;
    /// one without is never culled. A chunk added visible changes the casters
    /// the shadow views draw.
    pub(crate) fn add_chunk_mesh(
        &mut self,
        mesh: &ChunkMesh<'_>,
        dst: SlotAlloc,
        writer: &mut dyn GeometryWriter,
    ) -> RenderResult<()> {
        let ChunkMesh {
            verts,
            idxs,
            model,
            texture_slot,
            normal_map_slot,
            material,
            frame,
            planet_tile,
            bounds,
            visible,
        } = *mesh;
        if verts.is_empty() || idxs.is_empty() {
            return Err(RenderError::Other(
                "add_chunk_mesh: empty chunk geometry".into(),
            ));
        }
        let placement = &mut self.placement;
        placement.chunk_vtx.reclaim(frame);
        placement.chunk_idx.reclaim(frame);
        let shared = planet_tile.and_then(|_| placement.shared_tile_range(idxs));
        let (v_off, index_offset) = if let Some(index_offset) = shared {
            (
                place_chunk_vertices(placement, verts, frame, writer)?,
                index_offset,
            )
        } else {
            let (v_off, i_off) = place_mesh(
                &mut placement.chunk_vtx,
                &mut placement.chunk_idx,
                size_of_val(verts),
                idxs.len() * size_of::<u32>(),
                || "add_chunk_mesh".into(),
            )?;
            let widened = widen(idxs, 0);
            write_placed(
                writer,
                &mut placement.chunk_vtx,
                &mut placement.chunk_idx,
                (v_off, bytemuck::cast_slice(verts)),
                (i_off, bytemuck::cast_slice(&widened)),
                frame,
            )?;
            let index_offset = i_off / size_of::<u32>();
            if planet_tile.is_some() && placement.planet_tile_indices.is_none() {
                placement.planet_tile_indices = Some(SharedIndices {
                    offset: index_offset,
                    indices: idxs.to_vec(),
                });
                placement.capture_tiles = place_capture_tiles(placement, idxs, frame, writer);
            }
            (v_off, index_offset)
        };
        let geometry_generation = self.fresh_generation(dst);

        let obj = DrawObject {
            vertex_offset: v_off,
            vertex_count: verts.len(),
            index_offset,
            index_count: idxs.len(),
            planet_tile: planet_tile.map(|t| PlanetTileDraw {
                level: t.tile.level,
                seams: crate::gfx::render_types::TileSeams::default(),
            }),
            base_vertex: i32::saturating_from(vertex_base(v_off)),
            geometry_generation,
            model,
            texture_slot,
            normal_map_slot,
            material,
            shader_bucket: 0,
            visible,
            resident: true,
            bb_min: [f32::NAN; 3],
            bb_max: [f32::NAN; 3],
            local_bounds: bounds,
            cull_distance: 0.0,
            // A chunk's distance LOD is the streaming window's choice of mesh
            // detail, so it carries no per-draw alternates.
            lod_alternates: Vec::new(),
        };
        let slot = self.place_draw_object(obj, dst);
        if let Some(obj) = self.draw.objects.get_mut(slot.index()) {
            obj.set_model(model);
            if visible {
                let bounds = caster_bounds(obj);
                self.planner.shadow.casters_changed(bounds);
            }
        }
        match planet_tile {
            Some(chunk) => self.planet_chunks.insert(dst.slot(), chunk),
            None => self.planet_chunks.remove(&dst.slot()),
        };
        self.gpu_dirty.rt_topology = true;
        Ok(())
    }

    /// Hide a streamed chunk and return its regions to the chunk allocators,
    /// held until `retire_frame`. A chunk that was drawing changes the casters
    /// the shadow views draw.
    pub(crate) fn remove_chunk_mesh(
        &mut self,
        draw_idx: DrawIndex,
        retire_frame: u64,
        writer: &mut dyn GeometryWriter,
    ) -> RenderResult<()> {
        let drawn = self
            .draw
            .objects
            .get(draw_idx.index())
            .filter(|obj| obj.visible && obj.resident)
            .map(caster_bounds);
        let region = draw_slot::retire_chunk_slot(&mut self.draw.objects, draw_idx)
            .map_err(RenderError::Other)?;
        if let Some(bounds) = drawn {
            self.planner.shadow.casters_changed(bounds);
        }
        self.planet_chunks.remove(&draw_idx);
        // The slot is already hidden, so its ranges go back first: a failed
        // release below must not strand them.
        let shared = self.placement.is_shared_index_range(region.index_offset);
        self.placement
            .chunk_vtx
            .free(region.vertex_offset, region.vertex_bytes, retire_frame);
        if !shared {
            self.placement
                .chunk_idx
                .free(region.index_offset, region.index_bytes, retire_frame);
        }
        self.gpu_dirty.rt_topology = true;
        writer.release(
            GeometryBuffer::Vertex,
            usize::saturating_from(region.vertex_offset),
            usize::saturating_from(region.vertex_bytes),
        )?;
        if shared {
            return Ok(());
        }
        writer.release(
            GeometryBuffer::Index,
            usize::saturating_from(region.index_offset),
            usize::saturating_from(region.index_bytes),
        )
    }
}

// The in-place rewrite fits only a slot whose every count is unchanged.
fn check_in_place_counts(
    obj: &DrawObject,
    draw_idx: DrawIndex,
    vertices: &[Vertex],
    indices: &[u16],
    lod_alternates: &[(f32, Vec<u16>)],
) -> RenderResult<()> {
    if vertices.len() != obj.vertex_count {
        return Err(RenderError::Other(format!(
            "update_mesh_geometry: draw {} expects {} vertices, got {} \
             (in-place path is size-matched only; size changes route through \
             rebuild_static_geometry)",
            draw_idx,
            obj.vertex_count,
            vertices.len()
        )));
    }
    if indices.len() != obj.index_count {
        return Err(RenderError::Other(format!(
            "update_mesh_geometry: draw {} expects {} indices, got {} \
             (in-place path is size-matched only; size changes route through \
             rebuild_static_geometry)",
            draw_idx,
            obj.index_count,
            indices.len()
        )));
    }
    if lod_alternates.len() != obj.lod_alternates.len() {
        return Err(RenderError::Other(format!(
            "update_mesh_geometry: draw {} expects {} LOD alternate(s), got {} \
             (LOD-count changes need rebuild_static_geometry)",
            draw_idx,
            obj.lod_alternates.len(),
            lod_alternates.len()
        )));
    }
    for (lod_idx, ((_, alt), slice)) in lod_alternates.iter().zip(&obj.lod_alternates).enumerate() {
        if alt.len() != slice.index_count {
            return Err(RenderError::Other(format!(
                "update_mesh_geometry: draw {} LOD{} expects {} indices, got {} \
                 (LOD size changes need rebuild_static_geometry)",
                draw_idx,
                lod_idx + 1,
                slice.index_count,
                alt.len()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::render_types::{LodSlice, MaterialUniforms};
    use crate::render::scene_state::DrawList;
    use crate::test_support::draw_object;
    use alloc::string::ToString;
    use alloc::vec;

    const VERTEX: usize = size_of::<Vertex>();

    // Records every call; `release` and `reserve` are recorded too, so a test
    // can tell a default hook from an overridden one. `writes_before_failure`
    // refuses every write once that many have landed; `fail_releases` refuses
    // every release.
    #[derive(Default)]
    struct Recorder {
        writes: Vec<(GeometryBuffer, usize, Vec<u8>)>,
        releases: Vec<(GeometryBuffer, usize, usize)>,
        reserved: Vec<u64>,
        writes_before_failure: Option<usize>,
        fail_releases: bool,
    }

    impl Recorder {
        fn failing_after(writes: usize) -> Self {
            Self {
                writes_before_failure: Some(writes),
                ..Self::default()
            }
        }
    }

    impl GeometryWriter for Recorder {
        fn write(
            &mut self,
            buffer: GeometryBuffer,
            offset: usize,
            bytes: &[u8],
        ) -> RenderResult<()> {
            if self.writes_before_failure == Some(self.writes.len()) {
                return Err(RenderError::Other("write refused".into()));
            }
            self.writes.push((buffer, offset, bytes.to_vec()));
            Ok(())
        }
        fn release(
            &mut self,
            buffer: GeometryBuffer,
            offset: usize,
            len: usize,
        ) -> RenderResult<()> {
            if self.fail_releases {
                return Err(RenderError::Other("release refused".into()));
            }
            self.releases.push((buffer, offset, len));
            Ok(())
        }
        fn reserve(&mut self, bytes: u64) {
            self.reserved.push(bytes);
        }
    }

    // A writer that keeps every default hook.
    struct WriteOnly;

    impl GeometryWriter for WriteOnly {
        fn write(&mut self, _: GeometryBuffer, _: usize, _: &[u8]) -> RenderResult<()> {
            Ok(())
        }
    }

    fn vertices(n: usize) -> Vec<Vertex> {
        vec![crate::test_support::vertex(); n]
    }

    fn indices(bytes: &[u8]) -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    // One streamed slot expecting 3 vertices and 3 indices, with the mesh
    // allocators seeded with room for `meshes` such meshes.
    fn streamed(meshes: usize) -> SceneState {
        let mut obj = draw_object();
        obj.vertex_count = 3;
        obj.index_count = 3;
        obj.resident = false;
        let mut scene = SceneState::new(
            DrawList::unreserved(vec![obj], 0),
            [0.0; 4],
            crate::render::light::state::LightState::new(
                crate::gfx::render_types::LightUniforms::DEFAULT,
                &[],
                1,
            ),
            crate::render::material_params::MaterialParamTable::new(Vec::new(), 1),
            crate::render::environment::volumetric_fog::SceneFog::default(),
            crate::render::decal::DecalSet::new(0, 1),
        );
        scene.seed_mesh_streaming(
            0,
            (meshes * 3 * VERTEX) as u64,
            0,
            (meshes * 3 * 4) as u64,
            &mut WriteOnly,
        );
        scene
    }

    #[test]
    fn an_upload_places_rebases_and_marks_the_slot_resident() {
        let mut scene = streamed(2);
        // Occupy the front of the pools so the mesh lands past them.
        scene.placement.mesh_vtx.alloc(3 * VERTEX as u64);
        scene.placement.mesh_idx.alloc(12);
        let mut w = Recorder::default();
        scene
            .upload_mesh(DrawIndex(0), &vertices(3), &[0, 1, 2], 0, &mut w)
            .expect("room for the mesh");
        assert_eq!(w.writes.len(), 2);
        assert_eq!(
            (w.writes[0].0, w.writes[0].1),
            (GeometryBuffer::Vertex, 3 * VERTEX)
        );
        assert_eq!(w.writes[0].2.len(), 3 * VERTEX);
        assert_eq!((w.writes[1].0, w.writes[1].1), (GeometryBuffer::Index, 12));
        assert_eq!(indices(&w.writes[1].2), vec![3, 4, 5]);
        let obj = &scene.draw.objects[0];
        assert_eq!((obj.vertex_offset, obj.index_offset), (3 * VERTEX, 3));
        assert!(obj.resident);
        assert!(scene.gpu_dirty.rt_topology);
    }

    #[test]
    fn an_upload_with_the_wrong_counts_is_refused() {
        let mut scene = streamed(1);
        let err = scene
            .upload_mesh(DrawIndex(0), &vertices(2), &[0, 1, 2], 0, &mut WriteOnly)
            .unwrap_err();
        assert!(
            err.to_string().contains("expects 3 vertices, got 2"),
            "{err}"
        );
        let err = scene
            .upload_mesh(DrawIndex(0), &vertices(3), &[0, 1], 0, &mut WriteOnly)
            .unwrap_err();
        assert!(
            err.to_string().contains("expects 3 indices, got 2"),
            "{err}"
        );
        let err = scene
            .upload_mesh(DrawIndex(7), &vertices(3), &[0, 1, 2], 0, &mut WriteOnly)
            .unwrap_err();
        assert!(
            err.to_string().contains("draw object 7 out of range"),
            "{err}"
        );
        assert!(!scene.gpu_dirty.rt_topology);
    }

    #[test]
    fn an_upload_into_full_pools_is_out_of_device_memory() {
        let mut scene = streamed(0);
        let err = scene
            .upload_mesh(DrawIndex(0), &vertices(3), &[0, 1, 2], 0, &mut WriteOnly)
            .unwrap_err();
        assert!(matches!(err, RenderError::OutOfDeviceMemory(_)), "{err}");
        assert!(err.to_string().contains("upload_mesh: draw 0"), "{err}");
    }

    #[test]
    fn a_full_index_pool_hands_the_vertex_range_back() {
        let mut scene = streamed(1);
        scene.placement.mesh_idx.alloc(12);
        assert!(
            scene
                .upload_mesh(DrawIndex(0), &vertices(3), &[0, 1, 2], 0, &mut WriteOnly)
                .is_err()
        );
        scene.placement.mesh_vtx.reclaim(0);
        assert_eq!(scene.placement.mesh_vtx.free_bytes(), 3 * VERTEX as u64);
    }

    #[test]
    fn a_failed_write_leaves_the_slot_non_resident_and_the_pools_whole() {
        // Fail the vertex write, then the index write after the vertex landed.
        for landed in [0, 1] {
            let mut scene = streamed(1);
            let mut w = Recorder::failing_after(landed);
            assert!(
                scene
                    .upload_mesh(DrawIndex(0), &vertices(3), &[0, 1, 2], 7, &mut w)
                    .is_err()
            );
            assert!(!scene.draw.objects[0].resident);
            scene.placement.mesh_vtx.reclaim(7);
            scene.placement.mesh_idx.reclaim(7);
            assert_eq!(scene.placement.mesh_vtx.free_bytes(), 3 * VERTEX as u64);
            assert_eq!(scene.placement.mesh_idx.free_bytes(), 12);
        }
    }

    #[test]
    fn an_eviction_releases_and_retires_the_regions() {
        let mut scene = streamed(1);
        scene
            .upload_mesh(DrawIndex(0), &vertices(3), &[0, 1, 2], 0, &mut WriteOnly)
            .expect("room for the mesh");
        scene.gpu_dirty.rt_topology = false;
        let mut w = Recorder::default();
        scene
            .evict_mesh(DrawIndex(0), 5, &mut w)
            .expect("slot 0 exists");
        assert_eq!(
            w.releases,
            vec![
                (GeometryBuffer::Vertex, 0, 3 * VERTEX),
                (GeometryBuffer::Index, 0, 12)
            ]
        );
        assert!(!scene.draw.objects[0].resident);
        assert!(scene.gpu_dirty.rt_topology);
        // Held until the retire frame.
        scene.placement.mesh_vtx.reclaim(4);
        assert_eq!(scene.placement.mesh_vtx.free_bytes(), 0);
        scene.placement.mesh_vtx.reclaim(5);
        assert_eq!(scene.placement.mesh_vtx.free_bytes(), 3 * VERTEX as u64);
    }

    #[test]
    fn evicting_an_out_of_range_slot_is_an_error() {
        let mut scene = streamed(1);
        let err = scene
            .evict_mesh(DrawIndex(3), 0, &mut WriteOnly)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("evict_mesh: draw object 3 out of range"),
            "{err}"
        );
    }

    #[test]
    fn seeding_frees_the_headroom_and_reserves_staging() {
        let mut scene = streamed(0);
        let mut w = Recorder::default();
        scene.seed_mesh_streaming(64, 128, 32, 48, &mut w);
        assert_eq!(scene.placement.mesh_vtx.free_bytes(), 128);
        assert_eq!(scene.placement.mesh_idx.free_bytes(), 48);
        assert_eq!(w.reserved, vec![176]);
    }

    // A build-time slot at vertex 2 with one LOD slice, for the in-place path.
    fn in_place() -> SceneState {
        let mut obj = draw_object();
        obj.vertex_offset = 2 * VERTEX;
        obj.vertex_count = 3;
        obj.index_offset = 4;
        obj.index_count = 3;
        obj.lod_alternates = vec![LodSlice {
            index_offset: 10,
            index_count: 2,
            switch_distance: 5.0,
        }];
        SceneState::new(
            DrawList::unreserved(vec![obj], 0),
            [0.0; 4],
            crate::render::light::state::LightState::new(
                crate::gfx::render_types::LightUniforms::DEFAULT,
                &[],
                1,
            ),
            crate::render::material_params::MaterialParamTable::new(Vec::new(), 1),
            crate::render::environment::volumetric_fog::SceneFog::default(),
            crate::render::decal::DecalSet::new(0, 1),
        )
    }

    #[test]
    fn an_in_place_update_rewrites_every_region_and_bumps_the_generation() {
        let mut scene = in_place();
        let mut w = Recorder::default();
        scene
            .update_mesh_geometry(
                DrawIndex(0),
                &vertices(3),
                &[0, 1, 2],
                &[(9.0, vec![0, 2])],
                &mut w,
            )
            .expect("counts match");
        assert_eq!(w.writes.len(), 3);
        assert_eq!(
            (w.writes[0].0, w.writes[0].1),
            (GeometryBuffer::Vertex, 2 * VERTEX)
        );
        assert_eq!((w.writes[1].0, w.writes[1].1), (GeometryBuffer::Index, 16));
        assert_eq!(indices(&w.writes[1].2), vec![2, 3, 4]);
        assert_eq!((w.writes[2].0, w.writes[2].1), (GeometryBuffer::Index, 40));
        assert_eq!(indices(&w.writes[2].2), vec![2, 4]);
        let obj = &scene.draw.objects[0];
        assert_eq!(obj.lod_alternates[0].switch_distance, 9.0);
        assert_eq!(obj.geometry_generation, 1);
        assert!(scene.gpu_dirty.rt_topology);
    }

    #[test]
    fn an_in_place_update_refuses_any_size_change() {
        let mut scene = in_place();
        let mut refusal = |verts: &[Vertex], idxs: &[u16], lods: &[(f32, Vec<u16>)]| {
            scene
                .update_mesh_geometry(DrawIndex(0), verts, idxs, lods, &mut WriteOnly)
                .unwrap_err()
                .to_string()
        };
        let lods = [(9.0, vec![0, 2])];
        let err = refusal(&vertices(4), &[0, 1, 2], &lods);
        assert!(err.contains("expects 3 vertices, got 4"), "{err}");
        let err = refusal(&vertices(3), &[0, 1], &lods);
        assert!(err.contains("expects 3 indices, got 2"), "{err}");
        let err = refusal(&vertices(3), &[0, 1, 2], &[]);
        assert!(err.contains("expects 1 LOD alternate(s), got 0"), "{err}");
        let err = refusal(&vertices(3), &[0, 1, 2], &[(9.0, vec![0])]);
        assert!(err.contains("LOD1 expects 2 indices, got 1"), "{err}");
        assert_eq!(scene.draw.objects[0].geometry_generation, 0);
        assert!(!scene.gpu_dirty.rt_topology);
    }

    fn chunk<'a>(verts: &'a [Vertex], idxs: &'a [u16]) -> ChunkMesh<'a> {
        ChunkMesh {
            verts,
            idxs,
            model: crate::transform::IDENTITY,
            texture_slot: 2,
            normal_map_slot: 3,
            material: MaterialUniforms::DEFAULT,
            frame: 0,
            planet_tile: None,
            bounds: None,
            visible: true,
        }
    }

    // A scene with chunk headroom for `vertices` vertices and `indices` indices.
    fn chunked(vertices: usize, indices: usize) -> SceneState {
        let mut scene = SceneState::new(
            DrawList::with_runtime_reserve(vec![], 0, 4),
            [0.0; 4],
            crate::render::light::state::LightState::new(
                crate::gfx::render_types::LightUniforms::DEFAULT,
                &[],
                1,
            ),
            crate::render::material_params::MaterialParamTable::new(Vec::new(), 1),
            crate::render::environment::volumetric_fog::SceneFog::default(),
            crate::render::decal::DecalSet::new(0, 1),
        );
        scene
            .placement
            .chunk_vtx
            .free(0, (vertices * VERTEX) as u64, 0);
        scene.placement.chunk_idx.free(0, (indices * 4) as u64, 0);
        scene
    }

    #[test]
    fn a_chunk_keeps_relative_indices_and_draws_through_base_vertex() {
        let mut scene = chunked(8, 8);
        scene.placement.chunk_vtx.reclaim(0);
        scene.placement.chunk_vtx.alloc(2 * VERTEX as u64);
        let mut w = Recorder::default();
        scene
            .add_chunk_mesh(
                &chunk(&vertices(3), &[0, 1, 2]),
                SlotAlloc::Append(DrawIndex(0)),
                &mut w,
            )
            .expect("room for the chunk");
        assert_eq!(indices(&w.writes[1].2), vec![0, 1, 2]);
        let obj = &scene.draw.objects[0];
        assert_eq!(obj.base_vertex, 2);
        assert_eq!((obj.texture_slot, obj.normal_map_slot), (2, 3));
        assert!(obj.visible && obj.resident && !obj.cullable());
        assert!(obj.lod_alternates.is_empty());
        assert!(scene.gpu_dirty.rt_topology);
    }

    // A live mesh is laid out as a build-time one: indices rebased onto its
    // vertex range, LOD slices after LOD0's, and a draw of it is culled by its
    // box rather than drawn everywhere as a chunk with no bounds is.
    #[test]
    fn a_live_mesh_is_laid_out_as_a_built_one_and_its_draw_culled() {
        use crate::render::backend::{LiveMesh, MeshDraw};
        let mut scene = chunked(8, 16);
        scene.placement.chunk_vtx.reclaim(0);
        scene.placement.chunk_idx.reclaim(0);
        // Occupy the front of the pools so the mesh lands past them.
        scene.placement.chunk_vtx.alloc(2 * VERTEX as u64);
        scene.placement.chunk_idx.alloc(4);
        let mut w = Recorder::default();
        let lods = [(30.0, vec![0, 2, 1])];
        let placed = scene
            .place_live_mesh(
                &LiveMesh {
                    verts: &vertices(3),
                    idxs: &[0, 1, 2],
                    lod_alternates: &lods,
                },
                &mut w,
            )
            .expect("room for the mesh");
        assert_eq!(indices(&w.writes[1].2), vec![2, 3, 4, 2, 4, 3]);
        assert_eq!(
            (
                placed.vertex_offset,
                placed.index_offset,
                placed.index_count
            ),
            (2 * VERTEX, 1, 3)
        );
        assert_eq!(placed.lod_alternates[0].index_offset, 4);
        assert!(placed.bounds.is_some());

        let draw = MeshDraw {
            mesh: placed,
            model: crate::transform::IDENTITY,
            texture_slot: 2,
            normal_map_slot: 3,
            material: MaterialUniforms::DEFAULT,
            shader_bucket: 1,
            cull_distance: 50.0,
        };
        scene
            .add_mesh_draw(&draw, SlotAlloc::Append(DrawIndex(0)))
            .expect("room in the runtime reserve");
        let obj = &scene.draw.objects[0];
        assert_eq!((obj.base_vertex, obj.shader_bucket), (0, 1));
        assert!(obj.visible && obj.resident && obj.cullable());
        assert_eq!(obj.lod_alternates.len(), 1);
    }

    #[test]
    fn a_live_mesh_past_the_headroom_is_refused_and_takes_none_of_it() {
        use crate::render::backend::LiveMesh;
        let mut scene = chunked(2, 8);
        let mesh = LiveMesh {
            verts: &vertices(3),
            idxs: &[0, 1, 2],
            lod_alternates: &[],
        };
        assert!(scene.place_live_mesh(&mesh, &mut WriteOnly).is_err());
        let fits = LiveMesh {
            verts: &vertices(2),
            idxs: &[0, 1, 1],
            lod_alternates: &[],
        };
        assert!(scene.place_live_mesh(&fits, &mut WriteOnly).is_ok());
    }

    // A chunked scene whose shadow plan runs a 3 km far view every frame.
    fn far_shadowed_scene() -> SceneState {
        use crate::components::ShadowUpdate;
        use crate::render::backend::init::ShadowCadence;
        use crate::render::frame::plan::ShadowPlan;

        let mut scene = chunked(16, 16);
        scene.planner.shadow = ShadowPlan::new(ShadowCadence {
            update: ShadowUpdate::EveryFrame,
            distance: 100,
            cascades: 4,
            far_distance: 3000,
            far_refresh_frames: 1,
        });
        scene
    }

    // Advances a scene's shadow plan one 60 Hz frame under an overhead sun and
    // reports whether the far view redrew.
    fn far_ticker() -> impl FnMut(&mut SceneState) -> bool {
        use crate::render::backend::init::ShadowMapSizes;
        use crate::render::frame::plan::ShadowFrame;
        use crate::render::shadow::schedule::CascadeCamera;

        let mut frames = 0.0;
        move |scene: &mut SceneState| {
            frames += 1.0;
            scene.planner.shadow.refresh(ShadowFrame {
                maps: ShadowMapSizes {
                    cascades: 1024,
                    far: 1024,
                },
                dir_to_source: [0.0, 1.0, 0.0],
                camera: CascadeCamera {
                    view: crate::transform::IDENTITY,
                    position: [0.0; 3],
                    fov_y_rad: 1.0,
                    aspect: 1.0,
                    near: 0.1,
                    view_distance: None,
                },
                depth_inv_vp: crate::transform::IDENTITY,
                render_size: [64, 64],
                ground: None,
                elapsed: frames / 60.0,
                spots: 0,
                cascades: true,
            });
            scene.planner.shadow.far_draw
        }
    }

    // A bounded chunk joining or leaving what the far view draws, within its
    // view, redraws its map: added or removed while shown, or shown or hidden
    // while resident. One far outside the view, or one that was never drawn,
    // does not.
    #[test]
    fn a_chunk_in_the_far_view_redraws_the_far_map() {
        let mut scene = far_shadowed_scene();
        let mut far_draw = far_ticker();
        assert!(far_draw(&mut scene), "primes");
        assert!(!far_draw(&mut scene));

        let verts = vertices(3);
        let placed = |scene: &mut SceneState, x: f32, slot: u32, visible: bool| {
            let mut model = crate::transform::IDENTITY;
            model[3] = [x, 0.0, 0.0, 1.0];
            let mesh = ChunkMesh {
                model,
                bounds: Some(([-1.0, 0.0, -1.0], [1.0, 2.0, 1.0])),
                visible,
                ..chunk(&verts, &[0, 1, 2])
            };
            scene
                .add_chunk_mesh(&mesh, SlotAlloc::Append(DrawIndex(slot)), &mut WriteOnly)
                .expect("room for the chunk");
        };
        placed(&mut scene, 50_000.0, 0, true);
        assert!(!far_draw(&mut scene), "outside the view");
        placed(&mut scene, 500.0, 1, true);
        assert!(far_draw(&mut scene), "streamed in");
        assert!(!far_draw(&mut scene));
        scene
            .remove_chunk_mesh(DrawIndex(1), 0, &mut WriteOnly)
            .expect("slot 1 exists");
        assert!(far_draw(&mut scene), "streamed out");

        placed(&mut scene, 500.0, 2, false);
        assert!(!far_draw(&mut scene), "added hidden");
        scene.update_visibility(DrawIndex(2), false);
        assert!(!far_draw(&mut scene), "no flip");
        scene.update_visibility(DrawIndex(2), true);
        assert!(far_draw(&mut scene), "shown");
        scene.update_visibility(DrawIndex(2), false);
        assert!(far_draw(&mut scene), "hidden");
        scene
            .remove_chunk_mesh(DrawIndex(2), 0, &mut WriteOnly)
            .expect("slot 2 exists");
        assert!(!far_draw(&mut scene), "a hidden chunk leaves nothing drawn");
    }

    // A planet tile shown or hidden is its terrain's detail changing hands,
    // which the far shadow's bias covers: no redraw.
    #[test]
    fn a_planet_tile_toggle_keeps_the_far_map() {
        let mut scene = far_shadowed_scene();
        let verts = vertices(3);
        let mut model = crate::transform::IDENTITY;
        model[3] = [500.0, 0.0, 0.0, 1.0];
        let mesh = ChunkMesh {
            model,
            bounds: Some(([-1.0, 0.0, -1.0], [1.0, 2.0, 1.0])),
            visible: false,
            ..chunk(&verts, &[0, 1, 2])
        };
        scene
            .add_chunk_mesh(&mesh, SlotAlloc::Append(DrawIndex(0)), &mut WriteOnly)
            .expect("room for the chunk");
        scene.draw.objects[0].planet_tile = Some(PlanetTileDraw {
            level: 9,
            seams: crate::gfx::render_types::TileSeams::default(),
        });
        let mut tick = far_ticker();
        assert!(tick(&mut scene), "primes");
        for visible in [true, false, true] {
            scene.update_visibility(DrawIndex(0), visible);
            assert!(!tick(&mut scene), "{visible}");
        }
    }

    // A chunk with a box is culled by it placed at its model, and the box
    // follows the model when the chunk is re-placed.
    #[test]
    fn a_bounded_chunk_is_culled_by_its_placed_box() {
        let mut scene = chunked(8, 8);
        let mut w = Recorder::default();
        let mut model = crate::transform::IDENTITY;
        model[3] = [10.0, 0.0, 0.0, 1.0];
        let verts = vertices(3);
        let mesh = ChunkMesh {
            model,
            bounds: Some(([-1.0, 0.0, -1.0], [1.0, 2.0, 1.0])),
            ..chunk(&verts, &[0, 1, 2])
        };
        scene
            .add_chunk_mesh(&mesh, SlotAlloc::Append(DrawIndex(0)), &mut w)
            .expect("room for the chunk");
        let obj = &scene.draw.objects[0];
        assert!(obj.cullable());
        assert_eq!(
            (obj.bb_min, obj.bb_max),
            ([9.0, 0.0, -1.0], [11.0, 2.0, 1.0])
        );
        model[3] = [0.0, 5.0, 0.0, 1.0];
        scene.set_chunk_model(DrawIndex(0), model).unwrap();
        let obj = &scene.draw.objects[0];
        assert_eq!(
            (obj.bb_min, obj.bb_max),
            ([-1.0, 5.0, -1.0], [1.0, 7.0, 1.0])
        );
    }

    // A planet chunk is listed with its tile while it is shown, with the model
    // and first vertex its draw renders with, and forgotten when removed.
    #[test]
    fn a_planet_chunk_is_listed_while_drawn() {
        use crate::environment::planet::{CubeFace, TileId};
        use crate::render::backend::PlanetChunk;
        let mut scene = chunked(8, 8);
        let tile = TileId {
            face: CubeFace(4),
            level: 7,
            x: 3,
            y: 90,
        };
        let mut w = Recorder::default();
        let verts = vertices(3);
        let mesh = ChunkMesh {
            planet_tile: Some(PlanetChunk {
                tile,
                radial: [-1.0, 2.0],
                morph_extent: 0.5,
                origin_altitude: 3.0,
            }),
            ..chunk(&verts, &[0, 1, 2])
        };
        scene
            .add_chunk_mesh(&mesh, SlotAlloc::Append(DrawIndex(0)), &mut w)
            .expect("room for the chunk");
        scene
            .add_chunk_mesh(
                &chunk(&vertices(3), &[0, 1, 2]),
                SlotAlloc::Append(DrawIndex(1)),
                &mut w,
            )
            .expect("room for the chunk");
        assert_eq!(
            scene.draw.objects[0].planet_tile,
            Some(PlanetTileDraw {
                level: 7,
                seams: crate::gfx::render_types::TileSeams::default(),
            })
        );
        assert_eq!(scene.draw.objects[1].planet_tile, None);
        let mut drawn = Vec::new();
        scene.drawn_planet_tiles_into(&mut drawn);
        assert_eq!(drawn.len(), 1);
        assert_eq!(drawn[0].id, tile);
        assert_eq!(drawn[0].radial, [-1.0, 2.0]);
        assert_eq!(
            drawn[0].vertex_base,
            scene.draw.objects[0].base_vertex.cast_unsigned()
        );
        scene.update_visibility(DrawIndex(0), false);
        scene.drawn_planet_tiles_into(&mut drawn);
        assert!(drawn.is_empty());
        scene.update_visibility(DrawIndex(0), true);
        scene
            .remove_chunk_mesh(DrawIndex(0), 1, &mut w)
            .expect("a placed chunk");
        assert!(scene.planet_chunks.is_empty());
        scene.drawn_planet_tiles_into(&mut drawn);
        assert!(drawn.is_empty());
    }

    fn tile_chunk<'a>(verts: &'a [Vertex], idxs: &'a [u16], level: u8) -> ChunkMesh<'a> {
        use crate::environment::planet::{CubeFace, TileId};
        ChunkMesh {
            planet_tile: Some(crate::render::backend::PlanetChunk {
                tile: TileId {
                    face: CubeFace(1),
                    level,
                    x: 0,
                    y: 0,
                },
                radial: [0.0, 1.0],
                morph_extent: 0.0,
                origin_altitude: 0.0,
            }),
            ..chunk(verts, idxs)
        }
    }

    // Planet tiles share one grid topology, so only the first writes it and
    // every tile draws that range through its own first vertex.
    #[test]
    fn planet_tiles_draw_one_shared_index_range() {
        let mut scene = chunked(12, 6);
        let verts = vertices(3);
        let mut w = Recorder::default();
        for slot in 0..3 {
            scene
                .add_chunk_mesh(
                    &tile_chunk(&verts, &[0, 1, 2], 5),
                    SlotAlloc::Append(DrawIndex(slot)),
                    &mut w,
                )
                .expect("room for the tile");
        }
        let index_writes = w
            .writes
            .iter()
            .filter(|(buffer, ..)| *buffer == GeometryBuffer::Index)
            .count();
        assert_eq!(index_writes, 1);
        let objects = &scene.draw.objects;
        assert!(
            objects
                .iter()
                .all(|o| o.index_offset == objects[0].index_offset)
        );
        assert!(objects.iter().all(|o| o.index_count == 3));
        assert_eq!(
            objects.iter().map(|o| o.base_vertex).collect::<Vec<_>>(),
            vec![0, 3, 6]
        );
        // A chunk that is not a tile keeps a range of its own.
        scene
            .add_chunk_mesh(
                &chunk(&verts, &[0, 1, 2]),
                SlotAlloc::Append(DrawIndex(3)),
                &mut WriteOnly,
            )
            .expect("room for the chunk");
        assert_ne!(scene.draw.objects[3].index_offset, objects_offset(&scene));
    }

    fn objects_offset(scene: &SceneState) -> usize {
        scene.draw.objects[0].index_offset
    }

    // Removing a tile frees its vertices and leaves the shared range in place
    // for the tiles still drawing it.
    #[test]
    fn removing_a_tile_keeps_the_shared_index_range() {
        let mut scene = chunked(6, 3);
        let verts = vertices(3);
        for slot in 0..2 {
            scene
                .add_chunk_mesh(
                    &tile_chunk(&verts, &[0, 1, 2], 5),
                    SlotAlloc::Append(DrawIndex(slot)),
                    &mut WriteOnly,
                )
                .expect("room for the tile");
        }
        let mut w = Recorder::default();
        scene
            .remove_chunk_mesh(DrawIndex(0), 1, &mut w)
            .expect("a placed tile");
        assert_eq!(w.releases, vec![(GeometryBuffer::Vertex, 0, 3 * VERTEX)]);
        scene.placement.chunk_idx.reclaim(1);
        assert_eq!(scene.placement.chunk_idx.free_bytes(), 0);
        // The freed vertices take the next tile, still on the shared range.
        scene
            .add_chunk_mesh(
                &ChunkMesh {
                    frame: 1,
                    ..tile_chunk(&verts, &[0, 1, 2], 6)
                },
                SlotAlloc::Reuse(DrawIndex(0)),
                &mut WriteOnly,
            )
            .expect("room for the tile");
        assert_eq!(
            scene.draw.objects[0].index_offset,
            scene.draw.objects[1].index_offset
        );
    }

    // The first tile of the full grid writes the capture's coarse grid once,
    // which every later tile draws through its own base vertex; a repack
    // forgets it with the shared range.
    #[test]
    fn the_first_full_grid_tile_writes_the_capture_grid_once() {
        let fine = tile_indices(1);
        let coarse = tile_indices(CAPTURE_TILE_STRIDE);
        let side = crate::environment::planet::TILE_CELLS as usize + 1;
        let mut scene = chunked(2 * side * side, fine.len() + coarse.len());
        let verts = vertices(side * side);
        let mut w = Recorder::default();
        for slot in 0..2 {
            scene
                .add_chunk_mesh(
                    &tile_chunk(&verts, &fine, 5),
                    SlotAlloc::Append(DrawIndex(slot)),
                    &mut w,
                )
                .expect("room for the tile");
        }
        let tiles = scene.placement.capture_tiles.expect("a capture grid");
        assert_eq!(tiles.full_count as usize, fine.len());
        assert_eq!(tiles.count as usize, coarse.len());
        let index_writes: Vec<_> = w
            .writes
            .iter()
            .filter(|(buffer, ..)| *buffer == GeometryBuffer::Index)
            .collect();
        assert_eq!(
            index_writes.len(),
            2,
            "the second tile draws the shared grids"
        );
        let (_, at, bytes) = index_writes[1];
        assert_eq!(*at, tiles.offset as usize * 4);
        let want: Vec<u32> = coarse.iter().map(|&i| u32::from(i)).collect();
        assert_eq!(indices(bytes), want);
        scene.placement.forget_layout();
        assert_eq!(scene.placement.capture_tiles, None);
    }

    // A pool with room for the full grid alone still takes the tile; the
    // capture then has no coarse grid.
    #[test]
    fn a_tile_without_room_for_the_capture_grid_still_places() {
        let fine = tile_indices(1);
        let side = crate::environment::planet::TILE_CELLS as usize + 1;
        let mut scene = chunked(side * side, fine.len());
        let verts = vertices(side * side);
        scene
            .add_chunk_mesh(
                &tile_chunk(&verts, &fine, 5),
                SlotAlloc::Append(DrawIndex(0)),
                &mut WriteOnly,
            )
            .expect("room for the tile's own grid");
        assert!(scene.placement.planet_tile_indices.is_some());
        assert_eq!(scene.placement.capture_tiles, None);
    }

    // A tile of any other topology leaves the capture without a coarse grid.
    #[test]
    fn a_tile_of_another_topology_writes_no_capture_grid() {
        let mut scene = chunked(6, 6);
        let verts = vertices(3);
        scene
            .add_chunk_mesh(
                &tile_chunk(&verts, &[0, 1, 2], 5),
                SlotAlloc::Append(DrawIndex(0)),
                &mut WriteOnly,
            )
            .expect("room for the tile");
        assert!(scene.placement.planet_tile_indices.is_some());
        assert_eq!(scene.placement.capture_tiles, None);
    }

    // After a repack every tile owns a copy of the grid, so forgetting the
    // layout drops the old free space and a leaving tile frees its own copy.
    #[test]
    fn a_forgotten_layout_frees_each_tiles_own_indices() {
        let mut scene = chunked(9, 6);
        let verts = vertices(3);
        for slot in 0..2 {
            scene
                .add_chunk_mesh(
                    &tile_chunk(&verts, &[0, 1, 2], 5),
                    SlotAlloc::Append(DrawIndex(slot)),
                    &mut WriteOnly,
                )
                .expect("room for the tile");
        }
        // The repack gives the second tile its own copy past the first.
        scene.draw.objects[1].index_offset = 3;
        scene.placement.forget_layout();
        assert_eq!(scene.placement.planet_tile_indices, None);
        assert_eq!(scene.placement.chunk_vtx.free_bytes(), 0);
        assert_eq!(scene.placement.chunk_idx.free_bytes(), 0);
        let mut w = Recorder::default();
        scene
            .remove_chunk_mesh(DrawIndex(1), 1, &mut w)
            .expect("a placed tile");
        assert!(w.releases.contains(&(GeometryBuffer::Index, 3 * 4, 3 * 4)));
        scene.placement.chunk_idx.reclaim(1);
        assert_eq!(scene.placement.chunk_idx.free_bytes(), 3 * 4);
    }

    // A tile whose topology differs from the shared one keeps a range of its
    // own, which goes back with it.
    #[test]
    fn a_tile_of_another_topology_keeps_its_own_index_range() {
        let mut scene = chunked(6, 6);
        let verts = vertices(3);
        scene
            .add_chunk_mesh(
                &tile_chunk(&verts, &[0, 1, 2], 5),
                SlotAlloc::Append(DrawIndex(0)),
                &mut WriteOnly,
            )
            .expect("room for the tile");
        scene
            .add_chunk_mesh(
                &tile_chunk(&verts, &[2, 1, 0], 5),
                SlotAlloc::Append(DrawIndex(1)),
                &mut WriteOnly,
            )
            .expect("room for the tile");
        let objects = &scene.draw.objects;
        assert_ne!(objects[0].index_offset, objects[1].index_offset);
        scene
            .remove_chunk_mesh(DrawIndex(1), 1, &mut WriteOnly)
            .expect("a placed tile");
        scene.placement.chunk_idx.reclaim(1);
        assert_eq!(scene.placement.chunk_idx.free_bytes(), 12);
    }

    // A chunk in a recycled slot moves its geometry generation on, so a BLAS
    // matched by slot and geometry is never reused for different vertices.
    #[test]
    fn a_recycled_slot_moves_its_geometry_generation_on() {
        let mut scene = chunked(3, 3);
        let verts = vertices(3);
        scene
            .add_chunk_mesh(
                &tile_chunk(&verts, &[0, 1, 2], 5),
                SlotAlloc::Append(DrawIndex(0)),
                &mut WriteOnly,
            )
            .expect("room for the tile");
        let first = &scene.draw.objects[0];
        let (first_sig, first_offsets) = (
            crate::render::rt_accel::topology::GeomSig::of(first),
            (first.vertex_offset, first.index_offset),
        );
        scene
            .remove_chunk_mesh(DrawIndex(0), 0, &mut WriteOnly)
            .expect("a placed tile");
        scene
            .add_chunk_mesh(
                &tile_chunk(&verts, &[0, 1, 2], 5),
                SlotAlloc::Reuse(DrawIndex(0)),
                &mut WriteOnly,
            )
            .expect("room for the tile");
        let second = &scene.draw.objects[0];
        assert_eq!((second.vertex_offset, second.index_offset), first_offsets);
        assert_ne!(
            crate::render::rt_accel::topology::GeomSig::of(second),
            first_sig
        );
    }

    #[test]
    fn a_chunk_in_headroom_off_a_vertex_boundary_still_draws_its_own_vertices() {
        // An empty world's shared vertex buffer is a 4-byte placeholder, so the
        // chunk headroom appended after it starts mid-vertex.
        let mut scene = SceneState::new(
            DrawList::with_runtime_reserve(vec![], 0, 4),
            [0.0; 4],
            crate::render::light::state::LightState::new(
                crate::gfx::render_types::LightUniforms::DEFAULT,
                &[],
                1,
            ),
            crate::render::material_params::MaterialParamTable::new(Vec::new(), 1),
            crate::render::environment::volumetric_fog::SceneFog::default(),
            crate::render::decal::DecalSet::new(0, 1),
        );
        scene.placement.chunk_vtx.free(4, (4 * VERTEX) as u64, 0);
        scene.placement.chunk_idx.free(2, 16, 0);
        let mut w = Recorder::default();
        scene
            .add_chunk_mesh(
                &chunk(&vertices(3), &[0, 1, 2]),
                SlotAlloc::Append(DrawIndex(0)),
                &mut w,
            )
            .expect("room for the chunk");
        let obj = &scene.draw.objects[0];
        assert_eq!(obj.vertex_offset, VERTEX);
        assert_eq!(
            usize::saturating_from(obj.base_vertex) * VERTEX,
            w.writes[0].1
        );
        assert_eq!(obj.index_offset * 4, w.writes[1].1);
    }

    #[test]
    fn a_failed_chunk_write_hands_its_ranges_back() {
        let mut scene = chunked(3, 3);
        let mut w = Recorder::failing_after(1);
        assert!(
            scene
                .add_chunk_mesh(
                    &chunk(&vertices(3), &[0, 1, 2]),
                    SlotAlloc::Append(DrawIndex(0)),
                    &mut w
                )
                .is_err()
        );
        assert!(scene.draw.objects.is_empty());
        scene.placement.chunk_vtx.reclaim(0);
        scene.placement.chunk_idx.reclaim(0);
        assert_eq!(scene.placement.chunk_vtx.free_bytes(), 3 * VERTEX as u64);
        assert_eq!(scene.placement.chunk_idx.free_bytes(), 12);
    }

    #[test]
    fn a_failed_chunk_release_still_retires_its_ranges() {
        let mut scene = chunked(3, 3);
        scene
            .add_chunk_mesh(
                &chunk(&vertices(3), &[0, 1, 2]),
                SlotAlloc::Append(DrawIndex(0)),
                &mut WriteOnly,
            )
            .expect("room for the chunk");
        scene.gpu_dirty.rt_topology = false;
        let mut w = Recorder {
            fail_releases: true,
            ..Recorder::default()
        };
        assert!(scene.remove_chunk_mesh(DrawIndex(0), 2, &mut w).is_err());
        assert!(scene.gpu_dirty.rt_topology);
        scene.placement.chunk_vtx.reclaim(2);
        scene.placement.chunk_idx.reclaim(2);
        assert_eq!(scene.placement.chunk_vtx.free_bytes(), 3 * VERTEX as u64);
        assert_eq!(scene.placement.chunk_idx.free_bytes(), 12);
    }

    #[test]
    fn an_empty_chunk_is_refused() {
        let mut scene = chunked(8, 8);
        let err = scene
            .add_chunk_mesh(
                &chunk(&[], &[0]),
                SlotAlloc::Append(DrawIndex(0)),
                &mut WriteOnly,
            )
            .unwrap_err();
        assert!(err.to_string().contains("empty chunk geometry"), "{err}");
    }

    #[test]
    fn removing_a_chunk_releases_and_retires_its_regions() {
        let mut scene = chunked(3, 3);
        scene
            .add_chunk_mesh(
                &chunk(&vertices(3), &[0, 1, 2]),
                SlotAlloc::Append(DrawIndex(0)),
                &mut WriteOnly,
            )
            .expect("room for the chunk");
        let mut w = Recorder::default();
        scene
            .remove_chunk_mesh(DrawIndex(0), 3, &mut w)
            .expect("slot 0 exists");
        assert_eq!(
            w.releases,
            vec![
                (GeometryBuffer::Vertex, 0, 3 * VERTEX),
                (GeometryBuffer::Index, 0, 12)
            ]
        );
        assert!(!scene.draw.objects[0].visible);
        scene.placement.chunk_idx.reclaim(3);
        assert_eq!(scene.placement.chunk_idx.free_bytes(), 12);
        assert!(scene.remove_chunk_mesh(DrawIndex(4), 3, &mut w).is_err());
    }

    #[test]
    fn the_default_hooks_do_nothing() {
        let mut w = WriteOnly;
        assert!(w.release(GeometryBuffer::Index, 0, 8).is_ok());
        w.reserve(64);
    }
}
