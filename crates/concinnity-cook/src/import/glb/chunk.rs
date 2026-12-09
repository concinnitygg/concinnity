//! Splitting a triangle list with 32-bit indices into chunks 16-bit indices
//! can address.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::VertexData;
use std::collections::HashMap;

// Vertices one 16-bit index buffer can address.
pub(crate) const U16_CAPACITY: usize = u16::MAX as usize + 1;

// One chunk: which source vertices it uses, in first-use order, and a triangle
// list over that local order.
pub(crate) struct U16Chunk {
    pub vertices: Vec<u32>,
    pub indices: Vec<u16>,
}

impl U16Chunk {
    // The chunk's own copy of a per-vertex array of the source geometry.
    pub(super) fn gather<T: Clone>(&self, all: &[T]) -> Vec<T> {
        self.vertices
            .iter()
            .map(|&v| all[v as usize].clone())
            .collect()
    }
}

// Split a triangle list greedily in triangle order: fast and stable, with no
// attempt at locality. A vertex shared across a chunk boundary is duplicated.
pub(crate) fn u16_chunks(indices: &[u32]) -> Vec<U16Chunk> {
    let mut chunks = Vec::new();
    let mut cur = U16Chunk {
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    let mut remap: HashMap<u32, u16> = HashMap::new();
    for tri in indices.as_chunks::<3>().0 {
        let new_in_tri = tri.iter().filter(|&&v| !remap.contains_key(&v)).count();
        if cur.vertices.len() + new_in_tri > U16_CAPACITY {
            let next = U16Chunk {
                vertices: Vec::new(),
                indices: Vec::new(),
            };
            chunks.push(std::mem::replace(&mut cur, next));
            remap.clear();
        }
        for &v in tri {
            let local = *remap.entry(v).or_insert_with(|| {
                cur.vertices.push(v);
                u16::saturating_from(cur.vertices.len() - 1)
            });
            cur.indices.push(local);
        }
    }
    if !cur.vertices.is_empty() {
        chunks.push(cur);
    }
    chunks
}

// Split static geometry into self-contained chunks.
pub(crate) fn split_into_u16_chunks(
    vertices: &[VertexData],
    indices: &[u32],
) -> Vec<(Vec<VertexData>, Vec<u16>)> {
    u16_chunks(indices)
        .into_iter()
        .map(|c| (c.gather(vertices), c.indices))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vert(i: u32) -> VertexData {
        VertexData {
            pos: [i as f32, 0.0, 0.0],
            color: [0.0; 3],
            uv: [0.0; 2],
            normal: None,
        }
    }

    #[test]
    fn split_small_mesh_yields_one_chunk_with_first_use_order() {
        let vertices: Vec<VertexData> = (0..4).map(vert).collect();
        // Two triangles sharing vertices 0 and 2, authored out of order.
        let indices = [2u32, 1, 0, 0, 2, 3];
        let chunks = split_into_u16_chunks(&vertices, &indices);
        assert_eq!(chunks.len(), 1);
        let (cv, ci) = &chunks[0];
        assert_eq!(cv.len(), 4);
        // Local indices follow first use: 2 -> 0, 1 -> 1, 0 -> 2, 3 -> 3.
        assert_eq!(ci, &vec![0u16, 1, 2, 2, 0, 3]);
        // Remapped geometry references the original positions.
        assert_eq!(cv[ci[0] as usize].pos, vertices[2].pos);
        assert_eq!(cv[ci[5] as usize].pos, vertices[3].pos);
    }

    #[test]
    fn split_with_no_triangles_yields_no_chunks() {
        let vertices: Vec<VertexData> = (0..3).map(vert).collect();
        assert!(split_into_u16_chunks(&vertices, &[]).is_empty());
        // A trailing partial triangle is dropped.
        assert!(split_into_u16_chunks(&vertices, &[0, 1]).is_empty());
    }

    #[test]
    fn split_flushes_a_chunk_when_the_u16_limit_would_overflow() {
        // 21846 disjoint triangles = 65538 unique vertices, just past u16.
        let count = u32::from(u16::MAX) + 3;
        let vertices: Vec<VertexData> = (0..count).map(vert).collect();
        let indices: Vec<u32> = (0..count).collect();
        let chunks = split_into_u16_chunks(&vertices, &indices);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].0.len(), 65535);
        assert_eq!(chunks[1].0.len(), 3);
        // Every chunk index stays within its own vertex buffer and the
        // triangle count is preserved across the split.
        let mut triangles = 0;
        for (cv, ci) in &chunks {
            assert!(ci.iter().all(|&i| (i as usize) < cv.len()));
            triangles += ci.len() / 3;
        }
        assert_eq!(triangles, count as usize / 3);
        // The second chunk's remapped triangle is the original last triangle.
        let (cv, ci) = &chunks[1];
        assert_eq!(cv[ci[0] as usize].pos, vert(count - 3).pos);
        assert_eq!(cv[ci[2] as usize].pos, vert(count - 1).pos);
    }
}
