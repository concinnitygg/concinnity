//! Entries for the tests of what reads the source maps.

use super::{MeshSourceEntry, SkinnedMeshSourceEntry};
use crate::components::SkinSelector;
use crate::gfx::render_types::{DrawIndex, SkinnedIndex};
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;

/// A mesh file's entry, feeding the first draw.
pub fn mesh_entry(source: &str) -> MeshSourceEntry {
    MeshSourceEntry {
        source: source.to_string(),
        primitive_index: 0,
        lod_levels: 1,
        lod_distances: Vec::new(),
        draw_indices: vec![DrawIndex(0)],
    }
}

/// A skinned mesh file's entry, with one triangle and one joint.
pub fn skinned_entry(source: &str) -> SkinnedMeshSourceEntry {
    SkinnedMeshSourceEntry {
        source: source.to_string(),
        selector: SkinSelector::default(),
        skinned_index: SkinnedIndex(0),
        vertex_base: 0,
        vertex_count: 3,
        index_count: 3,
        joint_count: 1,
        joints: Vec::new(),
    }
}
