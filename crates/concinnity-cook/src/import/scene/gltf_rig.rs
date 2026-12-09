// The `SkinnedMesh` parts a glTF file's skinned nodes expand into.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::SkinSelector;
use std::collections::HashSet;

use super::rig::SkinnedPart;
use crate::import::glb::{U16_CAPACITY, is_skinned_surface, skinned_chunk_count};
use crate::import::gltf_source::GltfDoc;

// One part per node of `skinned_nodes` (every node of the file with a mesh and
// a skin, in declaration order) that is not `hidden`. A `SkinnedMesh` has one
// material and 16-bit indices, so a mesh that needs more becomes one part per
// primitive, and a primitive too large for one part becomes one per chunk.
pub(super) fn skinned_parts(
    doc: &GltfDoc,
    source: &str,
    skinned_nodes: &[gltf::Node<'_>],
    hidden: &HashSet<usize>,
    material_of: &dyn Fn(&gltf::Primitive<'_>) -> String,
) -> Result<Vec<SkinnedPart>, String> {
    let mut parts = Vec::new();
    for (node_index, node) in skinned_nodes.iter().enumerate() {
        let Some(mesh) = node.mesh().filter(|_| !hidden.contains(&node.index())) else {
            continue;
        };
        let whole = SkinSelector::whole(u32::saturating_from(node_index));
        let surfaces: Vec<(u32, usize, String)> = mesh
            .primitives()
            .filter(is_skinned_surface)
            .map(|p| {
                let vertices = p.get(&gltf::Semantic::Positions).map_or(0, |a| a.count());
                (u32::saturating_from(p.index()), vertices, material_of(&p))
            })
            .collect();
        let Some((_, _, first)) = surfaces.first() else {
            continue;
        };
        let total: usize = surfaces.iter().map(|(_, vertices, _)| vertices).sum();
        if total <= U16_CAPACITY && surfaces.iter().all(|(_, _, m)| m == first) {
            parts.push(SkinnedPart {
                selector: whole,
                material: first.clone(),
            });
            continue;
        }
        for (primitive, vertices, material) in surfaces {
            let selector = SkinSelector {
                primitive_index: Some(primitive),
                ..whole
            };
            if vertices <= U16_CAPACITY {
                parts.push(SkinnedPart { selector, material });
                continue;
            }
            let chunks = skinned_chunk_count(doc, &mesh, primitive)
                .map_err(|e| format!("'{source}': {e}"))?;
            parts.extend((0..u32::saturating_from(chunks)).map(|chunk| SkinnedPart {
                selector: SkinSelector {
                    chunk_index: Some(chunk),
                    ..selector
                },
                material: material.clone(),
            }));
        }
    }
    Ok(parts)
}
