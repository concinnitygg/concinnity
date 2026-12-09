//! Canonical vertex type and the binary serialization format shared between
//! the build step (`build_mesh.rs` writes) and the renderer (reads).
//!
//! The layout asserts below stay hand-written. A vertex payload reaches a shader
//! through a vertex descriptor or a raw pointer, never as a declared buffer
//! block, so a compiled module states an attribute index for it with no byte
//! offset -- the reflection-driven check in concinnity-device's `shader_layout`
//! has nothing to compare against here.
//!
//! Format (little-endian):
//!   u32  `vertex_count`
//!   `vertex_count` * 56 bytes   float3 pos + float3 normal + float3 tangent + float3 color + float2 uv (14 x f32)
//!   u32  `index_count`                              // LOD0 indices
//!   `index_count`  * 2 bytes    u16 indices
//!   optional LOD trailer
//!   4 bytes                   ascii "LODS" magic (absent when the mesh has no alternates)
//!   u32  `alt_count`            // number of additional LODs beyond LOD0
//!   `alt_count` × {
//!     f32  `switch_distance`    // camera-distance threshold (LOD i+1 applies at d >= `switch_distance`)
//!     u32  `index_count`
//!     `index_count` * 2 bytes   u16 indices
//!   }
//!
//! `deserialize` reads only the LOD0 indices and ignores any trailer, so old
//! readers keep working unchanged. `deserialize_with_lods` reads the trailer
//! when present and returns the additional LODs alongside LOD0.

use crate::codec::{ByteReader, DecodeError, checked_product};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

// The little-endian f32 at byte offset `at` of a fixed-size chunk.
fn chunk_f32(chunk: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([chunk[at], chunk[at + 1], chunk[at + 2], chunk[at + 3]])
}

// The little-endian u32 at byte offset `at` of a fixed-size chunk.
fn chunk_u32(chunk: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([chunk[at], chunk[at + 1], chunk[at + 2], chunk[at + 3]])
}

// The little-endian u16 at byte offset `at` of a fixed-size chunk.
fn chunk_u16(chunk: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([chunk[at], chunk[at + 1]])
}

// Read a length-prefixed UTF-8 name, bounds-checking the whole block once.
fn read_name(cur: &mut ByteReader<'_>, len: usize, what: &str) -> Result<String, DecodeError> {
    core::str::from_utf8(cur.take(len)?)
        .map_err(|e| DecodeError::invalid(cur.label(), format!("{what} is not valid utf-8: {e}")))
        .map(str::to_string)
}

// Read `n` little-endian u16 indices, bounds-checking the whole block once.
fn read_indices(
    cur: &mut ByteReader<'_>,
    n: usize,
    what: &'static str,
) -> Result<Vec<u16>, DecodeError> {
    let block = cur.take(checked_product(what, &[n, 2])?)?;
    Ok(block
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| chunk_u16(c, 0))
        .collect())
}

/// Vertex layout shared by all mesh producers and both GPU backends.
/// Repr(C) so it can be cast directly to GPU buffer memory.
#[derive(Copy, Clone, Debug, bytemuck::NoUninit)]
#[repr(C)]
pub struct Vertex {
    /// Object-space position.
    pub pos: [f32; 3],
    /// Object-space surface normal, normalized. Transformed to world space in
    /// the vertex shader. Used for diffuse lighting in the fragment shader.
    pub normal: [f32; 3],
    /// Object-space tangent vector (U direction of the normal map). Transformed
    /// to world space in the vertex shader. Used to build the TBN matrix for
    /// tangent-space normal mapping.
    pub tangent: [f32; 3],
    /// Linear RGB color.
    pub color: [f32; 3],
    /// Texture coordinates in [0, 1] space.  (0,0) is top-left.
    pub uv: [f32; 2],
}

// Interleaved vertex tuple the payload format stores: position, normal,
// tangent, color, uv.
type VertTuple = ([f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 2]);

// LOD alternates: (switch_distance, index buffer) pairs (LOD1..N).
type LodAlternates = Vec<(f32, Vec<u16>)>;

// Deserialized static mesh: vertices, LOD0 indices, and LOD alternates.
type DeserializedStatic = (Vec<Vertex>, Vec<u16>, LodAlternates);

// Deserialized skinned mesh: vertices, indices, and the bind-pose skeleton.
type DeserializedSkinned = (Vec<SkinnedVertex>, Vec<u16>, Vec<PayloadJoint>);

/// A fully deserialized skinned payload, including the optional morph and
/// LOD blocks (empty when the payload carries none).
#[derive(Clone, Debug, Default)]
pub struct SkinnedPayload {
    /// Skinned vertices.
    pub vertices: Vec<SkinnedVertex>,
    /// Triangle indices into `vertices`.
    pub indices: Vec<u16>,
    /// The bind-pose skeleton, parents before children.
    pub joints: Vec<PayloadJoint>,
    /// Morph-target block; empty when the mesh has no morphs.
    pub morphs: PayloadMorphs,
    /// LOD slices past LOD0; empty when the mesh declares one level.
    pub lods: LodAlternates,
}

// A section length as the u32 prefix the decoder trusts, refused rather than
// clamped when it does not fit.
fn count(len: usize, what: &str) -> Result<[u8; 4], String> {
    u32::try_from(len)
        .map(u32::to_le_bytes)
        .map_err(|_| format!("mesh payload: {len} {what} exceed the format's u32 count"))
}

/// Serialize vertex and index slices into the packed binary payload format.
/// Each vertex tuple is (pos, normal, tangent, color, uv).
///
/// # Errors
///
/// Returns an error if a length does not fit the format's u32 count.
pub fn serialize(vertices: &[VertTuple], indices: &[u16]) -> Result<Vec<u8>, String> {
    let mut buf = Vec::with_capacity(4 + vertices.len() * 56 + 4 + indices.len() * 2);
    buf.extend_from_slice(&count(vertices.len(), "vertices")?);
    for (pos, normal, tangent, color, uv) in vertices {
        for x in pos
            .iter()
            .chain(normal.iter())
            .chain(tangent.iter())
            .chain(color.iter())
            .chain(uv.iter())
        {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    buf.extend_from_slice(&count(indices.len(), "indices")?);
    for i in indices {
        buf.extend_from_slice(&i.to_le_bytes());
    }
    Ok(buf)
}

// Magic that opens the LOD trailer, written only when the mesh has alternates.
const LODS_MAGIC: &[u8; 4] = b"LODS";

/// Serialize a multi-LOD mesh payload. `indices` is LOD0; `lod_alternates`
/// is the list of additional LODs (LOD1..N), each paired with the
/// camera-distance threshold that triggers a switch to it. When
/// `lod_alternates` is empty this is byte-identical to the single-LOD
/// `serialize` output, so the build can call this unconditionally.
///
/// # Errors
///
/// Returns an error if a length does not fit the format's u32 count.
pub fn serialize_with_lods(
    vertices: &[VertTuple],
    indices: &[u16],
    lod_alternates: &[(f32, Vec<u16>)],
) -> Result<Vec<u8>, String> {
    let mut buf = serialize(vertices, indices)?;
    if lod_alternates.is_empty() {
        return Ok(buf);
    }
    buf.extend_from_slice(LODS_MAGIC);
    buf.extend_from_slice(&count(lod_alternates.len(), "LOD alternates")?);
    for (distance, idx) in lod_alternates {
        buf.extend_from_slice(&distance.to_le_bytes());
        buf.extend_from_slice(&count(idx.len(), "LOD indices")?);
        for i in idx {
            buf.extend_from_slice(&i.to_le_bytes());
        }
    }
    Ok(buf)
}

/// Vertex layout for skeletally animated meshes. A superset of `Vertex`: the
/// same 56-byte static attributes plus four joint indices and four blend
/// weights. `repr(C)`, 80 bytes, so it casts directly to a GPU buffer.
///
/// The vertex shader skins `pos` / `normal` / `tangent` by blending up to four
/// joint matrices: `sum(weights[k] * joint[joints[k]] * v)`. Weights that sum
/// to less than 1 leave the remainder un-skinned; the build step normalizes
/// them so this never happens for authored meshes.
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::NoUninit)]
#[repr(C)]
pub struct SkinnedVertex {
    /// Object-space position.
    pub pos: [f32; 3],
    /// Unit-length normal.
    pub normal: [f32; 3],
    /// Object-space tangent, the normal map's U direction.
    pub tangent: [f32; 3],
    /// Linear RGB color.
    pub color: [f32; 3],
    /// Texture coordinates.
    pub uv: [f32; 2],
    /// Indices into the skeleton's joint array, one per blend weight.
    pub joints: [u16; 4],
    /// Blend weights, parallel to `joints`. Normalized at build time.
    pub weights: [f32; 4],
}

// Magic header for the skinned-mesh binary payload. Distinguishes a skinned
// blob from the headerless static `Vertex` format so a mismatched payload
// fails loudly instead of being misread.
const SKINNED_MAGIC: &[u8; 4] = b"SKMV";

// Magic for the optional sparse morph-target block after the joint block.
const MORPH_MAGIC: &[u8; 4] = b"MRPS";

pub use crate::gfx::morph_targets::{MORPH_DELTA_EPSILON, MorphDelta, MorphEntry, PayloadMorphs};

/// One joint of a skinned mesh's bind-pose skeleton, as stored in the
/// compiled payload. Mirrors `assets::skinned_mesh::SkeletonJoint` but lives in
/// `gfx` so the payload format stays self-contained: the build/runtime
/// boundaries convert between the two. Parents must appear before their
/// children, so the runtime can walk the array once when building the
/// `Skeleton`.
#[derive(Clone, Debug, PartialEq)]
pub struct PayloadJoint {
    /// The joint's authored name.
    pub name: String,
    /// Index of the parent joint, or -1 for a root.
    pub parent: i32,
    /// Bind-pose local translation.
    pub translation: [f32; 3],
    /// YXZ Euler rotation in degrees.
    pub rotation_deg: [f32; 3],
    /// Per-axis scale.
    pub scale: [f32; 3],
    /// Authored inverse bind matrix; `None` derives it from the joint poses.
    pub inverse_bind: Option<[[f32; 4]; 4]>,
}

// Serialize skinned vertices, indices and the bind-pose skeleton.
//
// Format (little-endian): `"SKMV"`, `u32 vertex_count`, 80-byte
// `SkinnedVertex`es, `u32 index_count`, u16 indices, `u32 joint_count`, then
// per joint `u32 name_byte_len`, the name, `i32 parent`, `f32×3 translation`,
// `f32×3 rotation_deg`, `f32×3 scale`, and a `u32` flag that is 1 when an
// `f32×16` column-major inverse bind matrix follows. The skeleton block is
// always present.
#[cfg(test)]
pub(crate) fn serialize_skinned(
    vertices: &[SkinnedVertex],
    indices: &[u16],
    joints: &[PayloadJoint],
) -> Result<Vec<u8>, String> {
    serialize_skinned_with_lods(vertices, indices, joints, &PayloadMorphs::default(), &[])
}

/// Serialize a multi-LOD skinned mesh. Two optional blocks ride after the
/// joint block, each announced by a magic: `"MRPS"` (`u32 target_count`, per
/// target `u32 name_byte_len` + name UTF-8 bytes, then `u32 entry_count`,
/// `(vertex_count + 1) * 4` bytes of u32 entry offsets and `entry_count * 28`
/// bytes of sparse [`MorphEntry`]s, see [`PayloadMorphs`]) and `"LODS"`
/// (`u32 alt_count`, then per alternate `f32 switch_distance`,
/// `u32 index_count`, `index_count * 2` bytes of u16 indices). Empty morphs
/// and alternates write neither block.
///
/// # Errors
///
/// Returns an error if a length does not fit the format's u32 count.
pub fn serialize_skinned_with_lods(
    vertices: &[SkinnedVertex],
    indices: &[u16],
    joints: &[PayloadJoint],
    morphs: &PayloadMorphs,
    lod_alternates: &[(f32, Vec<u16>)],
) -> Result<Vec<u8>, String> {
    let mut buf = Vec::with_capacity(4 + 4 + vertices.len() * 80 + 4 + indices.len() * 2 + 4);
    buf.extend_from_slice(SKINNED_MAGIC);
    buf.extend_from_slice(&count(vertices.len(), "vertices")?);
    for v in vertices {
        for f in v
            .pos
            .iter()
            .chain(v.normal.iter())
            .chain(v.tangent.iter())
            .chain(v.color.iter())
            .chain(v.uv.iter())
        {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        for j in v.joints {
            buf.extend_from_slice(&j.to_le_bytes());
        }
        for w in v.weights {
            buf.extend_from_slice(&w.to_le_bytes());
        }
    }
    buf.extend_from_slice(&count(indices.len(), "indices")?);
    for i in indices {
        buf.extend_from_slice(&i.to_le_bytes());
    }
    buf.extend_from_slice(&count(joints.len(), "joints")?);
    for j in joints {
        let name_bytes = j.name.as_bytes();
        buf.extend_from_slice(&count(name_bytes.len(), "name bytes")?);
        buf.extend_from_slice(name_bytes);
        buf.extend_from_slice(&j.parent.to_le_bytes());
        for x in j
            .translation
            .iter()
            .chain(j.rotation_deg.iter())
            .chain(j.scale.iter())
        {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        buf.extend_from_slice(&u32::from(j.inverse_bind.is_some()).to_le_bytes());
        for x in j.inverse_bind.iter().flatten().flatten() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    if !morphs.is_empty() {
        buf.extend_from_slice(MORPH_MAGIC);
        buf.extend_from_slice(&count(morphs.names.len(), "morph targets")?);
        for name in &morphs.names {
            let name_bytes = name.as_bytes();
            buf.extend_from_slice(&count(name_bytes.len(), "name bytes")?);
            buf.extend_from_slice(name_bytes);
        }
        buf.extend_from_slice(&count(morphs.entries.len(), "morph entries")?);
        for o in &morphs.offsets {
            buf.extend_from_slice(&o.to_le_bytes());
        }
        for e in &morphs.entries {
            buf.extend_from_slice(&e.target.to_le_bytes());
            for x in e.position.iter().chain(e.normal.iter()) {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    if !lod_alternates.is_empty() {
        buf.extend_from_slice(LODS_MAGIC);
        buf.extend_from_slice(&count(lod_alternates.len(), "LOD alternates")?);
        for (distance, idx) in lod_alternates {
            buf.extend_from_slice(&distance.to_le_bytes());
            buf.extend_from_slice(&count(idx.len(), "LOD indices")?);
            for i in idx {
                buf.extend_from_slice(&i.to_le_bytes());
            }
        }
    }
    Ok(buf)
}

/// Deserialize a packed skinned-mesh payload produced by `serialize_skinned`.
/// The returned skeleton lives in the payload; the args JSON no longer needs
/// to carry it. The optional LOD trailer is parsed and discarded; callers
/// who need LOD alternates should use [`deserialize_skinned_with_lods`].
///
/// # Errors
///
/// Returns an error if the payload is malformed (see
/// [`deserialize_skinned_with_lods`]).
pub fn deserialize_skinned(bytes: &[u8]) -> Result<DeserializedSkinned, DecodeError> {
    let p = deserialize_skinned_with_lods(bytes)?;
    Ok((p.vertices, p.indices, p.joints))
}

/// Deserialize a packed skinned-mesh payload, also returning any optional
/// LOD trailer. Mirrors [`deserialize_with_lods`] for static meshes: a
/// payload without alternates has no trailer and yields an empty alternates
/// vec.
///
/// # Errors
///
/// Returns an error if the payload lacks its magic header or is truncated.
pub fn deserialize_skinned_with_lods(bytes: &[u8]) -> Result<SkinnedPayload, DecodeError> {
    if bytes.len() < 8 {
        return Err(DecodeError::ShortHeader {
            payload: "skinned mesh",
            len: bytes.len(),
            need: 8,
        });
    }
    let mut cur = ByteReader::new(bytes, "skinned mesh");
    cur.expect_tag(SKINNED_MAGIC)?;

    let vertex_count = cur.u32()? as usize;
    let vertices = read_skinned_vertices(&mut cur, vertex_count)?;

    let index_count = cur.u32()? as usize;
    let indices = read_indices(&mut cur, index_count, "indices")?;

    let joint_count = cur.u32()? as usize;
    let mut joints_out = Vec::with_capacity(joint_count);
    for _ in 0..joint_count {
        let name_len = cur.u32()? as usize;
        let name = read_name(&mut cur, name_len, "joint name")?;
        let parent = cur.i32()?;
        let mut t = [0f32; 3];
        for x in &mut t {
            *x = cur.f32()?;
        }
        let mut r = [0f32; 3];
        for x in &mut r {
            *x = cur.f32()?;
        }
        let mut s = [0f32; 3];
        for x in &mut s {
            *x = cur.f32()?;
        }
        let inverse_bind = if cur.u32()? == 0 {
            None
        } else {
            let mut m = [[0f32; 4]; 4];
            for x in m.iter_mut().flatten() {
                *x = cur.f32()?;
            }
            Some(m)
        };
        joints_out.push(PayloadJoint {
            name,
            parent,
            translation: t,
            rotation_deg: r,
            scale: s,
            inverse_bind,
        });
    }

    // Optional morph-target block: names, then the sparse offsets + entries.
    let mut morphs = PayloadMorphs::default();
    if cur.peek(MORPH_MAGIC) {
        cur.skip(4)?;
        let target_count = cur.u32()? as usize;
        for _ in 0..target_count {
            let name_len = cur.u32()? as usize;
            morphs
                .names
                .push(read_name(&mut cur, name_len, "morph target name")?);
        }
        let entry_count = cur.u32()? as usize;
        let block = cur.take(checked_product("morph offsets", &[vertex_count + 1, 4])?)?;
        morphs
            .offsets
            .extend(block.as_chunks::<4>().0.iter().map(|c| chunk_u32(c, 0)));
        let block = cur.take(checked_product("morph entries", &[entry_count, 28])?)?;
        morphs
            .entries
            .extend(block.as_chunks::<28>().0.iter().map(|e| {
                let f = |i: usize| chunk_f32(e, i * 4);
                MorphEntry {
                    target: chunk_u32(e, 0),
                    position: [f(1), f(2), f(3)],
                    normal: [f(4), f(5), f(6)],
                }
            }));
        morphs
            .validate()
            .map_err(|e| DecodeError::invalid("skinned mesh", format!("morph block: {e}")))?;
    }

    // Optional LOD trailer (mirrors the static-mesh format): a payload
    // without alternates ends at the joint block; if the next four bytes are
    // the `LODS` magic, the alternates follow.
    let mut alternates: Vec<(f32, Vec<u16>)> = Vec::new();
    if cur.peek(LODS_MAGIC) {
        cur.skip(4)?;
        let alt_count = cur.u32()? as usize;
        alternates.reserve(alt_count);
        for _ in 0..alt_count {
            let distance = cur.f32()?;
            let n = cur.u32()? as usize;
            let alt = read_indices(&mut cur, n, "LOD indices")?;
            alternates.push((distance, alt));
        }
    }

    Ok(SkinnedPayload {
        vertices,
        indices,
        joints: joints_out,
        morphs,
        lods: alternates,
    })
}

/// Deserialize a packed payload, also returning any optional LOD trailer.
/// Legacy single-LOD payloads have no trailer and produce an empty
/// alternates vec; multi-LOD payloads parse the `"LODS"` block after the
/// LOD0 indices and return one entry per additional level. The order is
/// preserved: `alternates[i]` is LOD `i + 1` and applies at camera
/// distance ≥ `alternates[i].0`.
///
/// # Errors
///
/// Returns an error if the payload is truncated.
pub fn deserialize_with_lods(bytes: &[u8]) -> Result<DeserializedStatic, DecodeError> {
    let mut cur = ByteReader::new(bytes, "mesh");

    let vertex_count = cur.u32()? as usize;
    let vertices = read_vertices(&mut cur, vertex_count)?;

    let index_count = cur.u32()? as usize;
    let indices = read_indices(&mut cur, index_count, "indices")?;

    // Optional LOD trailer. A payload without alternates ends here; check for
    // the `LODS` magic before reading anything more.
    let mut alternates = Vec::new();
    if cur.peek(LODS_MAGIC) {
        cur.skip(4)?;
        let alt_count = cur.u32()? as usize;
        alternates.reserve(alt_count);
        for _ in 0..alt_count {
            let distance = cur.f32()?;
            let n = cur.u32()? as usize;
            let alt = read_indices(&mut cur, n, "LOD indices")?;
            alternates.push((distance, alt));
        }
    }

    Ok((vertices, indices, alternates))
}

// Read `count` interleaved skinned vertices (14 floats + 4 u16 joints + 4
// weights = 80 bytes), bounds-checking the whole block once.
fn read_skinned_vertices(
    cur: &mut ByteReader<'_>,
    count: usize,
) -> Result<Vec<SkinnedVertex>, DecodeError> {
    let block = cur.take(checked_product("skinned vertices", &[count, 80])?)?;
    Ok(block
        .as_chunks::<80>()
        .0
        .iter()
        .map(|v| {
            let f = |i: usize| chunk_f32(v, i * 4);
            let j = |i: usize| chunk_u16(v, 56 + i * 2);
            let w = |i: usize| chunk_f32(v, 64 + i * 4);
            SkinnedVertex {
                pos: [f(0), f(1), f(2)],
                normal: [f(3), f(4), f(5)],
                tangent: [f(6), f(7), f(8)],
                color: [f(9), f(10), f(11)],
                uv: [f(12), f(13)],
                joints: [j(0), j(1), j(2), j(3)],
                weights: [w(0), w(1), w(2), w(3)],
            }
        })
        .collect())
}

// Read `count` interleaved 14-float vertices, bounds-checking the whole block
// once rather than per field.
fn read_vertices(cur: &mut ByteReader<'_>, count: usize) -> Result<Vec<Vertex>, DecodeError> {
    let block = cur.take(checked_product("vertices", &[count, 56])?)?;
    Ok(block
        .as_chunks::<56>()
        .0
        .iter()
        .map(|v| {
            let f = |i: usize| chunk_f32(v, i * 4);
            Vertex {
                pos: [f(0), f(1), f(2)],
                normal: [f(3), f(4), f(5)],
                tangent: [f(6), f(7), f(8)],
                color: [f(9), f(10), f(11)],
                uv: [f(12), f(13)],
            }
        })
        .collect())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::skinned_vertex;
    use alloc::vec;

    fn sample_skinned() -> Vec<SkinnedVertex> {
        vec![
            SkinnedVertex {
                pos: [1.0, 2.0, 3.0],
                normal: [0.0, 1.0, 0.0],
                tangent: [1.0, 0.0, 0.0],
                color: [0.5, 0.6, 0.7],
                uv: [0.25, 0.75],
                joints: [0, 1, 2, 3],
                weights: [0.5, 0.3, 0.2, 0.0],
            },
            SkinnedVertex {
                pos: [-4.0, 5.0, -6.0],
                normal: [0.0, 0.0, 1.0],
                tangent: [0.0, 1.0, 0.0],
                color: [1.0, 1.0, 1.0],
                uv: [0.0, 1.0],
                joints: [7, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
        ]
    }

    fn sample_skeleton() -> Vec<PayloadJoint> {
        vec![
            PayloadJoint {
                name: "root".to_string(),
                parent: -1,
                translation: [0.0, 0.0, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                inverse_bind: None,
            },
            PayloadJoint {
                name: "tip".to_string(),
                parent: 0,
                translation: [0.0, 1.0, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                inverse_bind: None,
            },
        ]
    }

    #[test]
    fn an_authored_inverse_bind_survives_beside_a_derived_one() {
        let mut skel = sample_skeleton();
        skel[0].inverse_bind = Some([
            [0.0, 1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0, 7.0],
            [8.0, 9.0, 10.0, 11.0],
            [12.0, 13.0, 14.0, 15.0],
        ]);
        let bytes = serialize_skinned(&sample_skinned(), &[0, 1, 0], &skel).unwrap();
        let (_, _, joints) = deserialize_skinned(&bytes).unwrap();
        assert_eq!(joints, skel);
    }

    #[test]
    fn skinned_roundtrip_preserves_data() {
        let verts = sample_skinned();
        let idxs = vec![0u16, 1, 0];
        let skel = sample_skeleton();
        let bytes = serialize_skinned(&verts, &idxs, &skel).unwrap();
        let (out_v, out_i, out_s) = deserialize_skinned(&bytes).expect("deserialize");
        assert_eq!(out_v, verts);
        assert_eq!(out_i, idxs);
        assert_eq!(out_s, skel);
    }

    #[test]
    fn skinned_roundtrip_with_empty_skeleton_keeps_trailer_present() {
        // joint_count == 0 still emits the u32 length prefix, so the format
        // is uniform regardless of whether the asset declared a skeleton.
        let verts = sample_skinned();
        let idxs = vec![0u16, 1, 0];
        let bytes = serialize_skinned(&verts, &idxs, &[]).unwrap();
        let (out_v, out_i, out_s) = deserialize_skinned(&bytes).expect("deserialize");
        assert_eq!(out_v, verts);
        assert_eq!(out_i, idxs);
        assert!(out_s.is_empty());
    }

    #[test]
    fn skinned_payload_size_is_predictable() {
        // magic + vert_count + 2*vertex + idx_count + 3*idx + joint_count
        // + per-joint: name_len + name + parent + 3*vec3 + inverse-bind flag.
        let skel = sample_skeleton();
        let bytes = serialize_skinned(&sample_skinned(), &[0u16, 1, 0], &skel).unwrap();
        let per_joint = skel
            .iter()
            .map(|j| 4 + j.name.len() + 4 + 12 + 12 + 12 + 4)
            .sum::<usize>();
        assert_eq!(bytes.len(), 4 + 4 + 2 * 80 + 4 + 3 * 2 + 4 + per_joint);
    }

    #[test]
    fn vertex_layout_matches_msl() {
        // The RT skinning kernel reads `Vertex` by pointer at a 56-byte stride,
        // and the vertex descriptors use the same offsets.
        use core::mem::{offset_of, size_of};
        assert_eq!(size_of::<Vertex>(), 56);
        assert_eq!(offset_of!(Vertex, pos), 0);
        assert_eq!(offset_of!(Vertex, normal), 12);
        assert_eq!(offset_of!(Vertex, tangent), 24);
        assert_eq!(offset_of!(Vertex, color), 36);
        assert_eq!(offset_of!(Vertex, uv), 48);
    }

    #[test]
    fn skinned_vertex_layout_matches_msl() {
        // The RT skinning kernel reads `SkinnedVertex` by pointer at 80 bytes.
        use core::mem::{offset_of, size_of};
        assert_eq!(size_of::<SkinnedVertex>(), 80);
        assert_eq!(offset_of!(SkinnedVertex, pos), 0);
        assert_eq!(offset_of!(SkinnedVertex, normal), 12);
        assert_eq!(offset_of!(SkinnedVertex, tangent), 24);
        assert_eq!(offset_of!(SkinnedVertex, color), 36);
        assert_eq!(offset_of!(SkinnedVertex, uv), 48);
        assert_eq!(offset_of!(SkinnedVertex, joints), 56);
        assert_eq!(offset_of!(SkinnedVertex, weights), 64);
    }

    #[test]
    fn deserialize_skinned_rejects_missing_magic() {
        // The static payload format has no magic header, so feeding one in
        // must be rejected rather than silently misread.
        let static_bytes =
            serialize(&[([0.0; 3], [0.0; 3], [0.0; 3], [1.0; 3], [0.0; 2])], &[]).unwrap();
        assert!(deserialize_skinned(&static_bytes).is_err());
    }

    #[test]
    fn skinned_payload_round_trips_the_morph_block() {
        let vertices = vec![
            skinned_vertex([0.0, 0.0, 0.0]),
            skinned_vertex([1.0, 0.0, 0.0]),
        ];
        let joints = vec![PayloadJoint {
            name: "root".to_string(),
            parent: -1,
            translation: [0.0; 3],
            rotation_deg: [0.0; 3],
            scale: [1.0; 3],
            inverse_bind: None,
        }];
        let dense = vec![
            MorphDelta {
                position: [0.1, 0.2, 0.3],
                normal: [0.0, 0.0, 1.0],
            },
            MorphDelta::default(),
            MorphDelta::default(),
            MorphDelta {
                position: [-0.5, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
            },
        ];
        let morphs =
            PayloadMorphs::from_dense(vec!["smile".to_string(), "blink".to_string()], 2, &dense)
                .expect("sparse");
        assert_eq!(
            morphs.entries.len(),
            2,
            "only the two non-zero deltas are stored"
        );
        let lods = vec![(9.0_f32, vec![0u16, 1, 0])];
        let bytes =
            serialize_skinned_with_lods(&vertices, &[0, 1, 0], &joints, &morphs, &lods).unwrap();
        let p = deserialize_skinned_with_lods(&bytes).expect("deserialize");
        assert_eq!(p.vertices.len(), 2);
        assert_eq!(p.joints.len(), 1);
        assert_eq!(p.morphs, morphs, "morph block must round-trip exactly");
        assert_eq!(
            p.morphs.to_dense(),
            dense,
            "sparse block expands to the source"
        );
        assert_eq!(p.lods.len(), 1, "LOD trailer must survive after MRPS");
        assert_eq!(p.lods[0].1, vec![0u16, 1, 0]);
    }

    #[test]
    fn a_morph_block_whose_tables_disagree_is_rejected() {
        let vertices = vec![skinned_vertex([0.0, 0.0, 0.0])];
        let morphs = PayloadMorphs {
            names: vec!["t".to_string()],
            offsets: vec![0, 1],
            entries: vec![MorphEntry {
                target: 3,
                position: [1.0, 0.0, 0.0],
                normal: [0.0; 3],
            }],
        };
        let bytes = serialize_skinned_with_lods(&vertices, &[0, 0, 0], &[], &morphs, &[]).unwrap();
        let err = deserialize_skinned_with_lods(&bytes)
            .unwrap_err()
            .to_string();
        assert!(err.contains("morph block"), "{err}");
        assert!(err.contains("target 3 of 1"), "{err}");
    }

    #[test]
    fn skinned_payload_without_morphs_writes_no_morph_block() {
        let vertices = vec![skinned_vertex([0.0, 0.0, 0.0])];
        let plain = serialize_skinned(&vertices, &[0, 0, 0], &[]).unwrap();
        let with_empty =
            serialize_skinned_with_lods(&vertices, &[0, 0, 0], &[], &PayloadMorphs::default(), &[])
                .unwrap();
        assert_eq!(plain, with_empty, "empty morphs must add no bytes");
        let p = deserialize_skinned_with_lods(&plain).expect("deserialize");
        assert!(p.morphs.is_empty());
    }

    fn sample_static_verts() -> Vec<VertTuple> {
        vec![
            (
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0; 3],
                [0.0, 0.0],
            ),
            (
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0; 3],
                [1.0, 0.0],
            ),
            (
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0; 3],
                [0.0, 1.0],
            ),
        ]
    }

    #[test]
    fn serialize_with_no_lods_writes_no_trailer() {
        let verts = sample_static_verts();
        let idx = vec![0u16, 1, 2];
        let plain = serialize(&verts, &idx).unwrap();
        let with_lods = serialize_with_lods(&verts, &idx, &[]).unwrap();
        assert_eq!(plain, with_lods, "no alternates, no trailer bytes");
    }

    #[test]
    fn lod_trailer_roundtrip_preserves_distances_and_indices() {
        let verts = sample_static_verts();
        let lod0 = vec![0u16, 1, 2];
        let alternates = vec![(8.0_f32, vec![0u16, 2, 1]), (25.0_f32, vec![0u16, 1, 2])];
        let bytes = serialize_with_lods(&verts, &lod0, &alternates).unwrap();
        let (out_v, out_idx, out_alts) = deserialize_with_lods(&bytes).expect("deserialize");
        assert_eq!(out_v.len(), verts.len());
        assert_eq!(out_idx, lod0);
        assert_eq!(out_alts.len(), 2);
        assert_eq!(out_alts[0].0, 8.0);
        assert_eq!(out_alts[0].1, vec![0u16, 2, 1]);
        assert_eq!(out_alts[1].0, 25.0);
        assert_eq!(out_alts[1].1, vec![0u16, 1, 2]);
    }

    #[test]
    fn a_payload_without_a_trailer_reads_no_alternates() {
        let verts = sample_static_verts();
        let idx = vec![0u16, 1, 2];
        let bytes = serialize(&verts, &idx).unwrap();
        let (_, _, alts) = deserialize_with_lods(&bytes).expect("deserialize");
        assert!(alts.is_empty());
    }

    // A section longer than its u32 prefix can say is refused, never clamped
    // into a count the decoder would trust.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn a_count_past_u32_is_refused() {
        let past = usize::try_from(u64::from(u32::MAX) + 1).expect("a 64-bit host");
        let err = count(past, "vertices").unwrap_err();
        assert!(err.contains("vertices"), "{err}");
        assert_eq!(count(3, "vertices"), Ok(3u32.to_le_bytes()));
    }

    // A short skinned payload says it is short, and only a real mismatch
    // reports the tag.
    #[test]
    fn a_skinned_payload_reports_short_and_mistagged_apart() {
        assert!(matches!(
            deserialize_skinned_with_lods(b"SKMV"),
            Err(DecodeError::ShortHeader { need: 8, .. })
        ));
        assert!(matches!(
            deserialize_skinned_with_lods(b"NOPE\0\0\0\0"),
            Err(DecodeError::BadTag { .. })
        ));
    }
}
