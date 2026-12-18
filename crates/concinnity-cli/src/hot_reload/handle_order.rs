//! Where the compile hands out resource handles. A resource's handle is its
//! position in its kind's space: declaration order, and for meshes the block
//! order across the four geometry producers. The compile numbers each save
//! afresh, so an entry added ahead of one the running world loaded moves that
//! one's handle, and the two worlds' handles no longer line up.

use concinnity_cook::authoring::resource_type::{asset_resource_kind, mesh_source_block};
use concinnity_cook::authoring::world::WorldJsonlAsset;

// A handle space: a resource kind's, or the meshes' shared one. The second
// field orders an entry within it ahead of declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Space {
    Kind(u8),
    Mesh,
}

fn space(asset: &WorldJsonlAsset) -> Option<(Space, u8)> {
    if let Some(block) = mesh_source_block(asset.asset_type, &asset.args) {
        return Some((Space::Mesh, block.order()));
    }
    asset_resource_kind(asset.asset_type).map(|kind| (Space::Kind(kind as u8), 0))
}

/// Whether `asset` takes a resource handle.
pub(super) fn is_resource(asset: &WorldJsonlAsset) -> bool {
    space(asset).is_some()
}

/// The entries of `assets` that take a handle in the space of the mesh
/// sources, by index, in handle order: the entry at position `h` holds handle
/// `h`.
pub(super) fn mesh_sources(assets: &[WorldJsonlAsset]) -> Vec<usize> {
    in_handle_order(assets, Space::Mesh)
}

/// The handle the compile gives entry `entry` of `assets`, or `None` when it
/// takes none.
pub(super) fn handle_of(assets: &[WorldJsonlAsset], entry: usize) -> Option<usize> {
    let (wanted, _) = space(assets.get(entry)?)?;
    in_handle_order(assets, wanted)
        .iter()
        .position(|&i| i == entry)
}

fn in_handle_order(assets: &[WorldJsonlAsset], wanted: Space) -> Vec<usize> {
    let mut entries: Vec<(u8, usize)> = assets
        .iter()
        .enumerate()
        .filter_map(|(i, a)| match space(a) {
            Some((s, block)) if s == wanted => Some((block, i)),
            _ => None,
        })
        .collect();
    // Stable, so declaration order holds within a block.
    entries.sort_by_key(|&(block, _)| block);
    entries.into_iter().map(|(_, i)| i).collect()
}

/// The first entry of `new` that was added ahead of one it continues in the
/// same handle space, by index: the compile gives it the handle the running
/// world gave the one it continues. `pairs` holds the old entry each new one
/// continues.
pub(super) fn added_ahead(new: &[WorldJsonlAsset], pairs: &[Option<usize>]) -> Option<usize> {
    let mut spaces: Vec<Space> = Vec::new();
    for (s, _) in new.iter().filter_map(space) {
        if !spaces.contains(&s) {
            spaces.push(s);
        }
    }
    spaces.into_iter().find_map(|s| {
        let mut added = None;
        for n in in_handle_order(new, s) {
            match (pairs[n], added) {
                (None, None) => added = Some(n),
                (Some(_), Some(first)) => return Some(first),
                _ => {}
            }
        }
        None
    })
}

#[cfg(test)]
mod tests {
    use concinnity_cook::authoring::registry::RegisteredType;
    use serde_json::json;

    use super::*;

    fn asset(id: &str, ty: RegisteredType, args: serde_json::Value) -> WorldJsonlAsset {
        WorldJsonlAsset {
            id: id.to_string(),
            asset_type: ty,
            args,
        }
    }

    fn procedural(id: &str) -> WorldJsonlAsset {
        asset(
            id,
            RegisteredType::ProceduralMesh,
            json!({"generator": "box"}),
        )
    }

    fn material(id: &str) -> WorldJsonlAsset {
        asset(id, RegisteredType::Material, json!({}))
    }

    #[test]
    fn mesh_handles_follow_the_blocks_then_declaration_order() {
        let assets = [
            procedural("p0"),
            asset("m0", RegisteredType::Mesh, json!({})),
            material("steel"),
            asset("obj", RegisteredType::File, json!({"kind": "obj"})),
            asset("png", RegisteredType::File, json!({"kind": "png"})),
            procedural("p1"),
        ];
        assert_eq!(mesh_sources(&assets), [1, 0, 5, 3]);
    }

    #[test]
    fn an_addition_after_its_space_moves_no_handle() {
        // Old: steel, box. New: steel, box, glass, ball, with a prop between.
        let new = [
            material("steel"),
            procedural("box"),
            asset("Prop#0", RegisteredType::Prop, json!({})),
            material("glass"),
            procedural("ball"),
        ];
        let pairs = [Some(0), Some(1), None, None, None];
        assert_eq!(added_ahead(&new, &pairs), None);
    }

    #[test]
    fn an_addition_ahead_of_a_loaded_resource_of_its_space_is_found() {
        let new = [material("glass"), material("steel")];
        assert_eq!(added_ahead(&new, &[None, Some(0)]), Some(0));

        // A Mesh is in an earlier block than every ProceduralMesh, wherever it
        // is declared.
        let new = [
            procedural("box"),
            asset("m0", RegisteredType::Mesh, json!({})),
        ];
        assert_eq!(added_ahead(&new, &[Some(0), None]), Some(1));
    }
}
