//! The geometry of a skinned glTF mesh: vertices bound to the imported
//! skeleton, and their morph targets.

use concinnity_core::math::{SaturatingFrom, vec3};
use concinnity_engine::components::{MorphDelta, SkinSelector, SkinnedVertexData};
use concinnity_engine::transform::{
    Mat4, mat4_affine_inverse, mat4_transform_direction, mat4_transform_point,
};

use super::chunk::u16_chunks;
use super::primitive::{draws_triangles, narrow_indices, read_triangles};
use super::skeleton::linear_determinant;
use crate::import::gltf_source::GltfDoc;

// Merged skinned primitives with 32-bit indices.
pub(super) struct SkinnedGeometry {
    pub(super) vertices: Vec<SkinnedVertexData>,
    indices: Vec<u32>,
    // One list per morph target, each parallel to `vertices`.
    targets: Vec<Vec<MorphDelta>>,
}

// The same geometry as the inline `SkinnedMesh` fields: 16-bit indices and
// dense target-major deltas.
pub(super) struct PackedGeometry {
    pub(super) vertices: Vec<SkinnedVertexData>,
    pub(super) indices: Vec<u16>,
    pub(super) target_count: usize,
    pub(super) morph_deltas: Vec<MorphDelta>,
}

// Whether a primitive of a skinned mesh deforms with the skin and draws
// surfaces. Only these import as part of a `SkinnedMesh`.
pub(crate) fn is_skinned_surface(primitive: &gltf::Primitive<'_>) -> bool {
    primitive.get(&gltf::Semantic::Joints(0)).is_some() && draws_triangles(primitive.mode())
}

impl SkinnedGeometry {
    // Read the skinned primitives of `mesh`, or just the one `only` names.
    // `remap` rewrites `JOINTS_0` values into the imported joint order.
    pub(super) fn read(
        doc: &GltfDoc,
        mesh: &gltf::Mesh<'_>,
        remap: &[usize],
        only: Option<u32>,
    ) -> Result<Self, String> {
        let count = mesh.primitives().len();
        if let Some(index) = only
            && index as usize >= count
        {
            return Err(format!(
                "primitive_index {index} out of range (mesh has {count} primitive{})",
                if count == 1 { "" } else { "s" }
            ));
        }
        // Every part of a split mesh carries all its targets, so one clip's
        // weights drive each part alike.
        let target_count = mesh
            .primitives()
            .map(|p| p.morph_targets().len())
            .max()
            .unwrap_or(0);
        let mut out = Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            targets: vec![Vec::new(); target_count],
        };
        for primitive in mesh.primitives() {
            let chosen = only.is_none_or(|index| primitive.index() == index as usize);
            if chosen && is_skinned_surface(&primitive) {
                out.append(doc, &primitive, remap)?;
            }
        }
        if out.vertices.is_empty() {
            return Err(
                "glTF mesh has no skinned primitives (no triangles with JOINTS_0)".to_string(),
            );
        }
        Ok(out)
    }

    fn append(
        &mut self,
        doc: &GltfDoc,
        primitive: &gltf::Primitive<'_>,
        remap: &[usize],
    ) -> Result<(), String> {
        let data = read_triangles(primitive, doc).map_err(|e| format!("skinned primitive {e}"))?;
        let reader = primitive.reader(|b| doc.buffer_bytes(&b));
        let joints: Vec<[u16; 4]> = reader
            .read_joints(0)
            .ok_or_else(|| "skinned primitive has no JOINTS_0 data".to_string())?
            .into_u16()
            .collect();
        let weights: Vec<[f32; 4]> = reader
            .read_weights(0)
            .ok_or_else(|| "skinned primitive missing WEIGHTS_0".to_string())?
            .into_f32()
            .collect();

        let mut deltas = reader.read_morph_targets();
        for target in &mut self.targets {
            let (positions, normals): (Vec<[f32; 3]>, Vec<[f32; 3]>) =
                deltas.next().map_or_default(|(p, n, _)| {
                    (
                        p.map_or_default(Iterator::collect),
                        n.map_or_default(Iterator::collect),
                    )
                });
            target.extend((0..data.positions.len()).map(|i| MorphDelta {
                position: positions.get(i).copied().unwrap_or_default(),
                normal: normals.get(i).copied().unwrap_or_default(),
            }));
        }

        let base = u32::saturating_from(self.vertices.len());
        self.indices.extend(data.indices.iter().map(|i| base + i));
        let bound = |j: u16| {
            remap
                .get(j as usize)
                .map_or(0, |&r| u32::saturating_from(r))
        };
        for (i, &pos) in data.positions.iter().enumerate() {
            self.vertices.push(SkinnedVertexData {
                pos,
                color: data.color(i),
                uv: data.uv(i),
                normal: data.normal(i),
                joints: joints.get(i).copied().unwrap_or_default().map(bound),
                weights: weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]),
            });
        }
        Ok(())
    }

    // Move every vertex, normal and morph delta through the invertible `m`.
    pub(super) fn transform(&mut self, m: &Mat4) {
        let inverse = mat4_affine_inverse(*m);
        // Normals take the inverse transpose.
        let normal = |v: [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|r| {
                inverse[r][0] * v[0] + inverse[r][1] * v[1] + inverse[r][2] * v[2]
            })
        };
        // A delta keeps its size relative to the unit normal it bends.
        let even = linear_determinant(m).abs().cbrt();
        let rescale: Vec<f32> = self
            .vertices
            .iter()
            .map(|v| {
                let length = v.normal.map_or(0.0, |n| vec3::length(normal(n)));
                if length > 0.0 { length.recip() } else { even }
            })
            .collect();
        for target in &mut self.targets {
            for (delta, k) in target.iter_mut().zip(&rescale) {
                delta.position = mat4_transform_direction(m, delta.position);
                delta.normal = vec3::scale(normal(delta.normal), *k);
            }
        }
        for (v, k) in self.vertices.iter_mut().zip(&rescale) {
            v.pos = mat4_transform_point(m, v.pos);
            v.normal = v.normal.map(|n| vec3::scale(normal(n), *k));
        }
        if linear_determinant(m) < 0.0 {
            for [_, b, c] in self.indices.as_chunks_mut::<3>().0 {
                std::mem::swap(b, c);
            }
        }
    }

    // Take the chunk `selector` names, or the whole geometry when it names
    // none.
    pub(super) fn pack(self, selector: SkinSelector) -> Result<PackedGeometry, String> {
        let target_count = self.targets.len();
        let Some(index) = selector.chunk_index else {
            let indices = narrow_indices(&self.indices).ok_or_else(|| {
                format!(
                    "skinned mesh exceeds the {}-vertex u16 index limit; \
                     select a chunk_index, or import via `cn add` to auto-split it",
                    u16::MAX
                )
            })?;
            return Ok(PackedGeometry {
                vertices: self.vertices,
                indices,
                target_count,
                morph_deltas: self.targets.concat(),
            });
        };
        let chunks = u16_chunks(&self.indices);
        let chunk = chunks.get(index as usize).ok_or_else(|| {
            format!(
                "chunk_index {index} out of range (the geometry splits into {} chunk{})",
                chunks.len(),
                if chunks.len() == 1 { "" } else { "s" }
            )
        })?;
        Ok(PackedGeometry {
            vertices: chunk.gather(&self.vertices),
            indices: chunk.indices.clone(),
            target_count,
            morph_deltas: self.targets.iter().flat_map(|t| chunk.gather(t)).collect(),
        })
    }

    // How many chunks 16-bit indices need.
    pub(super) fn chunk_count(&self) -> usize {
        u16_chunks(&self.indices).len()
    }
}
