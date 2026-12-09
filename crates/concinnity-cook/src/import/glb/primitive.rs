//! Reading one glTF primitive: its vertex attributes and its topology as a
//! triangle list.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::VertexData;
use gltf::mesh::Mode;

use crate::import::NEUTRAL_COLOR;
use crate::import::gltf_source::GltfDoc;

// The attributes static and skinned primitives share. An attribute the file
// leaves out is an empty list.
pub(super) struct TriangleData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 3]>,
    // Every index is within `positions`.
    pub indices: Vec<u32>,
}

impl TriangleData {
    pub(super) fn normal(&self, i: usize) -> Option<[f32; 3]> {
        self.normals.get(i).copied()
    }

    pub(super) fn uv(&self, i: usize) -> [f32; 2] {
        self.uvs.get(i).copied().unwrap_or_default()
    }

    pub(super) fn color(&self, i: usize) -> [f32; 3] {
        self.colors.get(i).copied().unwrap_or(NEUTRAL_COLOR)
    }
}

// Whether `mode` draws surfaces rather than points or lines.
pub(crate) fn draws_triangles(mode: Mode) -> bool {
    matches!(
        mode,
        Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan
    )
}

// The triangle list `indices` draws under `mode`, keeping each triangle's
// winding, or `None` for points and lines. The zero-area triangles a strip
// uses to join its runs are dropped.
fn triangle_list(mode: Mode, indices: Vec<u32>) -> Option<Vec<u32>> {
    let joined = |triangles: &mut dyn Iterator<Item = [u32; 3]>| {
        triangles
            .filter(|[a, b, c]| a != b && b != c && a != c)
            .flatten()
            .collect()
    };
    match mode {
        Mode::Triangles => Some(indices),
        Mode::TriangleStrip => Some(joined(&mut indices.windows(3).enumerate().map(|(i, w)| {
            if i.is_multiple_of(2) {
                [w[0], w[1], w[2]]
            } else {
                [w[0], w[2], w[1]]
            }
        }))),
        Mode::TriangleFan => Some(joined(
            &mut indices.windows(2).skip(1).map(|w| [w[0], w[1], indices[0]]),
        )),
        Mode::Points | Mode::Lines | Mode::LineLoop | Mode::LineStrip => None,
    }
}

// Read the attributes and triangle list of `primitive`. Errors describe the
// primitive without naming it.
pub(super) fn read_triangles(
    primitive: &gltf::Primitive<'_>,
    doc: &GltfDoc,
) -> Result<TriangleData, String> {
    let reader = primitive.reader(|b| doc.buffer_bytes(&b));
    let positions: Vec<[f32; 3]> = reader
        .read_positions()
        .ok_or_else(|| "has no POSITION data (missing buffer data)".to_string())?
        .collect();
    if positions.is_empty() {
        return Err("has no vertices".to_string());
    }
    let indices: Vec<u32> = match reader.read_indices() {
        Some(idx) => idx.into_u32().collect(),
        None => (0..u32::saturating_from(positions.len())).collect(),
    };
    if let Some(&bad) = indices.iter().find(|&&i| i as usize >= positions.len()) {
        return Err(format!(
            "index {bad} out of range ({} vertices)",
            positions.len()
        ));
    }
    let indices = triangle_list(primitive.mode(), indices).ok_or_else(|| {
        format!(
            "draws {:?}; only triangles can be imported",
            primitive.mode()
        )
    })?;
    Ok(TriangleData {
        normals: reader.read_normals().map_or_default(Iterator::collect),
        uvs: reader
            .read_tex_coords(0)
            .map_or_default(|t| t.into_f32().collect()),
        colors: reader
            .read_colors(0)
            .map_or_default(|c| c.into_rgb_f32().collect()),
        positions,
        indices,
    })
}

// Read the `primitive_index`-th primitive, flattened across glTF meshes in
// declaration order, with 32-bit indices.
pub(crate) fn read_primitive_geometry(
    doc: &GltfDoc,
    source: &str,
    primitive_index: u32,
) -> Result<(Vec<VertexData>, Vec<u32>), String> {
    let primitive = doc
        .doc
        .document
        .meshes()
        .flat_map(|m| m.primitives())
        .nth(primitive_index as usize)
        .ok_or_else(|| format!("'{source}': primitive_index {primitive_index} is out of range"))?;
    let data = read_triangles(&primitive, doc)
        .map_err(|e| format!("'{source}': primitive {primitive_index} {e}"))?;
    let vertices = data
        .positions
        .iter()
        .enumerate()
        .map(|(i, &pos)| VertexData {
            pos,
            color: data.color(i),
            uv: data.uv(i),
            normal: data.normal(i),
        })
        .collect();
    Ok((vertices, data.indices))
}

// Read one whole primitive as a static `Mesh`'s `(vertices, indices)`. Errors
// when it needs more than 16-bit indices; a scene import splits such a
// primitive into chunks instead.
pub(crate) fn import_static_glb_primitive_from_doc(
    doc: &GltfDoc,
    source: &str,
    primitive_index: u32,
) -> Result<(Vec<VertexData>, Vec<u16>), String> {
    let (vertices, indices) = read_primitive_geometry(doc, source, primitive_index)?;
    let indices = narrow_indices(&indices).ok_or_else(|| {
        format!(
            "'{source}': primitive {primitive_index} exceeds the {}-vertex u16 index limit; \
             import via `cn add` to auto-split it",
            u16::MAX
        )
    })?;
    Ok((vertices, indices))
}

// `indices` as 16-bit values, or `None` when one does not fit.
pub(super) fn narrow_indices(indices: &[u32]) -> Option<Vec<u16>> {
    indices.iter().map(|&i| u16::try_from(i).ok()).collect()
}
