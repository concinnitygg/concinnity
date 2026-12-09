//! glTF geometry / skeleton / animation import: turns a parsed glTF document
//! (binary `.glb` or text `.gltf`, see `crate::import::gltf_source`) into
//! the engine's inline mesh / skeleton / animation forms.
//!
//! glTF stores a skin's joints in an arbitrary order; this engine's `SkeletonJoint`
//! list requires parents before children. Joints are therefore topologically
//! reordered and a remap table rewrites both each joint's parent index and
//! every vertex's `JOINTS_0` binding into the new index space.
//!
//! This is the decode half of the glTF pipeline. The asset-level desugar
//! wrappers (`import_skinned_glb`, `import_glb_animation`, ...) live in
//! `crate::import::gltf` and call into here.

mod animation;
mod chunk;
mod curve;
mod primitive;
mod skeleton;
mod skinned;
#[cfg(test)]
pub(crate) mod test_fixtures;
#[cfg(test)]
mod tests;

use concinnity_engine::components::{MorphDelta, SkeletonJoint, SkinSelector, SkinnedVertexData};
use concinnity_engine::simulation::animation::skeleton::{Skeleton, blend_skin_matrices};
use concinnity_engine::transform::mat4_transform_point;
use std::path::Path;

use crate::import::gltf_source::GltfDoc;
pub use animation::{
    ImportedAnimation, ImportedAnimationTrack, ImportedKeyframe, ImportedMorphKey,
    import_glb_animation_from_doc,
};
pub(crate) use chunk::{U16_CAPACITY, split_into_u16_chunks, u16_chunks};
pub(crate) use primitive::{
    draws_triangles, import_static_glb_primitive_from_doc, read_primitive_geometry,
};
use skeleton::import_skeleton;
pub(crate) use skeleton::{ancestors, animated_nodes, node_parents, skeleton_nodes};
use skinned::SkinnedGeometry;
pub(crate) use skinned::is_skinned_surface;

// The inline `SkinnedMesh` fields produced from a glTF file.
pub(crate) struct ImportedSkinnedMesh {
    pub vertices: Vec<SkinnedVertexData>,
    pub indices: Vec<u16>,
    pub skeleton: Vec<SkeletonJoint>,
    // Morph-target names, one per target; empty when the mesh has none.
    pub(crate) morph_target_names: Vec<String>,
    // Dense target-major deltas: entry `t * vertices.len() + v`.
    pub(crate) morph_deltas: Vec<MorphDelta>,
}

// Import the slice of a parsed glTF document `selector` names. The asset
// hot-reload pass uses this directly so it can amortize the parse across every
// Mesh / SkinnedMesh entry that references the same file.
pub(crate) fn import_skinned_from_doc(
    doc: &GltfDoc,
    source: &str,
    selector: SkinSelector,
) -> Result<ImportedSkinnedMesh, String> {
    let (mesh, skeleton, geometry) = read_skinned(doc, source, selector)?;
    let packed = geometry.pack(selector)?;
    Ok(ImportedSkinnedMesh {
        vertices: packed.vertices,
        indices: packed.indices,
        skeleton,
        morph_target_names: morph_target_names(&mesh, packed.target_count),
        morph_deltas: packed.morph_deltas,
    })
}

// The mesh, joints and unchunked geometry of the primitives `selector` names,
// with the vertices in the space the joints skin them from.
fn read_skinned<'a>(
    doc: &'a GltfDoc,
    source: &str,
    selector: SkinSelector,
) -> Result<(gltf::Mesh<'a>, Vec<SkeletonJoint>, SkinnedGeometry), String> {
    let SkinnedNode { mesh, skin, .. } = skinned_node(doc, source, selector.skin_index)?;
    let skeleton = import_skeleton(doc, &skin)?;
    let mut geometry =
        SkinnedGeometry::read(doc, &mesh, &skeleton.remap, selector.primitive_index)?;
    if let Some(m) = &skeleton.vertex_transform {
        geometry.transform(m);
    }
    Ok((mesh, skeleton.joints, geometry))
}

// Where the engine draws each vertex of the `skin_index`-th skinned mesh with
// its joints at rest.
pub(crate) fn skinned_rest_positions(
    doc: &GltfDoc,
    source: &str,
    skin_index: u32,
) -> Result<Vec<[f32; 3]>, String> {
    let (_, joints, geometry) = read_skinned(doc, source, SkinSelector::whole(skin_index))?;
    let skin = Skeleton::from_joint_defs(&joints).bind_skinning_matrices();
    Ok(geometry
        .vertices
        .iter()
        .map(|v| {
            blend_skin_matrices(&skin, v.joints.map(|j| j as usize), v.weights)
                .map_or(v.pos, |m| mat4_transform_point(&m, v.pos))
        })
        .collect())
}

// How many chunks 16-bit indices need for one primitive of a skinned mesh.
pub(crate) fn skinned_chunk_count(
    doc: &GltfDoc,
    mesh: &gltf::Mesh<'_>,
    primitive_index: u32,
) -> Result<usize, String> {
    SkinnedGeometry::read(doc, mesh, &[], Some(primitive_index)).map(|g| g.chunk_count())
}

// Target names from the mesh extras `targetNames` convention, padded or
// truncated to `target_count`; a missing name falls back to `target_{i}`.
fn morph_target_names(mesh: &gltf::Mesh<'_>, target_count: usize) -> Vec<String> {
    let from_extras: Vec<String> = mesh
        .extras()
        .as_deref()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw.get()).ok())
        .and_then(|v| {
            v.get("targetNames").map(|names| {
                names.as_array().map_or_default(|a| {
                    a.iter()
                        .map(|n| n.as_str().unwrap_or("").to_string())
                        .collect()
                })
            })
        })
        .unwrap_or_default();
    (0..target_count)
        .map(|i| {
            from_extras
                .get(i)
                .filter(|n| !n.is_empty())
                .cloned()
                .unwrap_or_else(|| format!("target_{i}"))
        })
        .collect()
}

/// Parse the `.glb` or `.gltf` an authored `source` names, with every buffer
/// resolved, read under `root`. Shared by the skinned
/// and static importers; the desugar pass uses this directly so it can memoize
/// one document across many primitive/material/image lookups.
///
/// # Errors
///
/// Returns an error if the file cannot be read, is not a valid glTF, or a
/// buffer cannot be resolved.
pub fn parse_glb(source: &str, root: Option<&Path>) -> Result<GltfDoc, String> {
    GltfDoc::parse_file(&resolve_source(source, root))
}

// Resolve a model `source` to an on-disk path against the build's content root.
pub(crate) fn resolve_source(source: &str, root: Option<&Path>) -> std::path::PathBuf {
    concinnity_host::store::source::resolve(source, root)
}

// A glTF node carrying both a mesh and a skin, with both already resolved so
// callers never re-derive them from the node.
struct SkinnedNode<'a> {
    pub index: usize,
    pub mesh: gltf::Mesh<'a>,
    pub skin: gltf::Skin<'a>,
}

// The `skin_index`-th node in `doc` carrying both a mesh and a skin, counted
// in node declaration order. Shared by the skinned-mesh and animation
// importers so both resolve against the same skeleton.
//
// The selector counts skinned NODES, not entries in the glTF `skins` array:
// exporters share one skin across every mesh bound to an armature, so a
// character's body and hair typically differ only by node.
fn skinned_node<'a>(
    doc: &'a GltfDoc,
    source: &str,
    skin_index: u32,
) -> Result<SkinnedNode<'a>, String> {
    let skinned: Vec<SkinnedNode<'a>> = doc
        .doc
        .document
        .nodes()
        .filter_map(|n| {
            Some(SkinnedNode {
                index: n.index(),
                mesh: n.mesh()?,
                skin: n.skin()?,
            })
        })
        .collect();
    if skinned.is_empty() {
        return Err(format!("'{source}': no node with both a mesh and a skin"));
    }
    let count = skinned.len();
    skinned.into_iter().nth(skin_index as usize).ok_or_else(|| {
        format!(
            "'{}': skin_index {} out of range (file has {} skinned mesh{})",
            source,
            skin_index,
            count,
            if count == 1 { "" } else { "es" }
        )
    })
}
