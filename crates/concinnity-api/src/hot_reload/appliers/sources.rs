//! The source catalogs the asset watcher reloads from, kept in step with what
//! a save adds or removes: which draws show each reloadable mesh, so a later
//! mesh reload reaches a copied draw and skips a retired one, and a mesh a prop
//! added live draws first is listed from then on; and which pool slot each
//! file-backed texture fills, so one added live reloads when its file changes.

use concinnity_engine::components::ProceduralMesh;
use concinnity_engine::gfx::render_types::DrawIndex;
use concinnity_engine::render::world_load::source_maps::{
    MeshSourceEntry, MeshSourceMap, ProceduralMeshSourceEntry, ProceduralMeshSourceMap,
    SkinnedMeshSourceMap, TextureSourceMap,
};
use concinnity_engine::resource::MeshSource;

/// A mesh no draw showed before, by where its geometry comes from.
pub(super) enum NewMesh {
    /// A `ProceduralMesh`, by its name and its args as compiled.
    Procedural {
        name: String,
        args: Box<ProceduralMesh>,
    },
    /// A file-backed mesh.
    File(MeshSource),
}

/// The renderer's mesh catalogs, file-backed, skinned and procedural, and its
/// texture catalog.
pub(in crate::hot_reload) struct Sources<'a> {
    pub(in crate::hot_reload) files: &'a mut MeshSourceMap,
    pub(in crate::hot_reload) skinned: &'a mut SkinnedMeshSourceMap,
    pub(in crate::hot_reload) procedural: &'a mut ProceduralMeshSourceMap,
    pub(in crate::hot_reload) textures: &'a mut TextureSourceMap,
}

impl Sources<'_> {
    pub(in crate::hot_reload) fn reborrow(&mut self) -> Sources<'_> {
        Sources {
            files: self.files,
            skinned: self.skinned,
            procedural: self.procedural,
            textures: self.textures,
        }
    }

    /// List the texture read from image `image_index` of `source` as filling
    /// pool slot `slot`, its color sRGB-encoded where `srgb`.
    pub(super) fn track_texture(
        &mut self,
        source: &str,
        image_index: u32,
        srgb: bool,
        slot: usize,
    ) {
        self.textures
            .push_texture(source.to_string(), image_index, srgb, slot);
    }

    /// List the file-backed skinned meshes in `added`.
    pub(super) fn track_skinned(&mut self, added: SkinnedMeshSourceMap) {
        self.skinned.entries.extend(added.entries);
    }

    /// List each draw in `copies` wherever the draw at the same position in
    /// `sources` is listed.
    pub(super) fn copy(&mut self, sources: &[DrawIndex], copies: &[DrawIndex]) {
        let lists = self
            .files
            .entries
            .iter_mut()
            .map(|e| &mut e.draw_indices)
            .chain(
                self.procedural
                    .entries
                    .iter_mut()
                    .map(|e| &mut e.draw_indices),
            );
        for draws in lists {
            for (source, &copy) in sources.iter().zip(copies) {
                if draws.contains(source) {
                    draws.push(copy);
                }
            }
        }
    }

    /// List `mesh`, which no draw showed before, as shown by `draws`.
    pub(super) fn track(&mut self, mesh: NewMesh, draws: Vec<DrawIndex>) {
        match mesh {
            NewMesh::Procedural { name, args } => {
                self.procedural.entries.push(ProceduralMeshSourceEntry {
                    name,
                    args: *args,
                    draw_indices: draws,
                });
            }
            NewMesh::File(source) => self.files.entries.push(MeshSourceEntry {
                source: source.source,
                primitive_index: source.primitive_index,
                lod_levels: source.lod_levels,
                lod_distances: source.lod_distances,
                draw_indices: draws,
            }),
        }
    }

    /// Drop `retired` from every list.
    pub(super) fn forget(&mut self, retired: &[DrawIndex]) {
        for e in &mut self.files.entries {
            e.draw_indices.retain(|d| !retired.contains(d));
        }
        for e in &mut self.procedural.entries {
            e.draw_indices.retain(|d| !retired.contains(d));
        }
    }
}

#[cfg(test)]
mod tests {
    use concinnity_engine::components::ProceduralMesh;
    use concinnity_engine::render::world_load::source_maps::{
        MeshSourceEntry, ProceduralMeshSourceEntry,
    };

    use super::*;

    fn lists() -> (MeshSourceMap, ProceduralMeshSourceMap) {
        let mut files = MeshSourceMap::default();
        files.entries.push(MeshSourceEntry {
            source: "crate.glb".to_string(),
            primitive_index: 0,
            lod_levels: 1,
            lod_distances: Vec::new(),
            draw_indices: vec![DrawIndex(0), DrawIndex(1)],
        });
        let mut procedural = ProceduralMeshSourceMap::default();
        procedural.entries.push(ProceduralMeshSourceEntry {
            name: "box".to_string(),
            args: ProceduralMesh::default(),
            draw_indices: vec![DrawIndex(2)],
        });
        (files, procedural)
    }

    #[test]
    fn a_copy_is_listed_with_the_draw_it_copies() {
        let (mut files, mut procedural) = lists();
        let mut textures = TextureSourceMap::new();
        let mut draws = Sources {
            files: &mut files,
            skinned: &mut SkinnedMeshSourceMap::default(),
            procedural: &mut procedural,
            textures: &mut textures,
        };
        draws.copy(&[DrawIndex(1), DrawIndex(2)], &[DrawIndex(7), DrawIndex(8)]);
        assert_eq!(
            files.entries[0].draw_indices,
            [DrawIndex(0), DrawIndex(1), DrawIndex(7)]
        );
        assert_eq!(
            procedural.entries[0].draw_indices,
            [DrawIndex(2), DrawIndex(8)]
        );
    }

    #[test]
    fn a_retired_draw_leaves_every_list() {
        let (mut files, mut procedural) = lists();
        Sources {
            files: &mut files,
            skinned: &mut SkinnedMeshSourceMap::default(),
            procedural: &mut procedural,
            textures: &mut TextureSourceMap::new(),
        }
        .forget(&[DrawIndex(0), DrawIndex(2)]);
        assert_eq!(files.entries[0].draw_indices, [DrawIndex(1)]);
        assert!(procedural.entries[0].draw_indices.is_empty());
    }
}
