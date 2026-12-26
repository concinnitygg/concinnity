//! `SkinnedMesh` assets read from a source file or a character model.

use concinnity_host::store::source::Root;
use std::collections::HashMap;
use std::io;

use super::super::skin_selector;
use super::{MeshFormat, cached, invalid, is_built, source_arg, write_args};
use crate::authoring::registry::RegisteredType;
use crate::authoring::world::WorldJsonlAsset;
use crate::import::glb::ImportedSkinnedMesh;
use crate::pipeline::pack::MeshCacheEntry;
use crate::pipeline::progress::StageProgress;
use concinnity_engine::components::SkinSelector;

// Expand SkinnedMesh assets that have a `source`, a `character_model` or a
// `body` in place: the imported or generated geometry and skeleton land in the
// asset's inline `vertices` / `indices` / `skeleton` args, with any morph
// targets beside them. A source that names no other format is read as glTF. Any
// other SkinnedMesh is left untouched, so an inline-authored mesh is
// byte-for-byte unchanged.
pub(in crate::pipeline) fn desugar_skinned_meshes(
    assets: &mut [WorldJsonlAsset],
    mesh_cache: &HashMap<String, MeshCacheEntry>,
    root: Option<&Root>,
    progress: &StageProgress<'_>,
) -> io::Result<()> {
    for asset in assets.iter_mut() {
        if asset.asset_type != RegisteredType::SkinnedMesh {
            continue;
        }
        let source = source_arg(asset).to_owned();
        if !is_built(asset) || cached(mesh_cache, asset) {
            continue;
        }
        let character_model = asset.args.get("character_model").cloned();

        let item = if source.is_empty() {
            asset.id.clone()
        } else {
            source.clone()
        };
        progress.begin(&item);
        let (label, imported) = if let Some(arg) = character_model {
            ("character model", import_character(&asset.id, arg, root)?)
        } else if source.is_empty() {
            ("body", build_body(asset)?)
        } else {
            let format = MeshFormat::of(&source).unwrap_or(MeshFormat::Gltf);
            let selector = skin_selector(asset).map_err(invalid)?;
            let imported = import(format, &source, selector, root).map_err(|e| {
                invalid(format!(
                    "Asset '{}': {} import failed: {e}",
                    asset.id,
                    format.label()
                ))
            })?;
            (format.label(), imported)
        };

        let mut fields = vec![
            ("vertices", serde_json::to_value(&imported.vertices)),
            ("indices", serde_json::to_value(&imported.indices)),
            ("skeleton", serde_json::to_value(&imported.skeleton)),
        ];
        if !imported.morph_target_names.is_empty() {
            fields.push((
                "morph_target_names",
                serde_json::to_value(&imported.morph_target_names),
            ));
            fields.push(("morph_deltas", serde_json::to_value(&imported.morph_deltas)));
        }
        write_args(asset, fields)?;
        if let Some(obj) = asset.args.as_object_mut() {
            obj.remove("character_model");
            obj.remove("body");
        }
        tracing::info!(
            "Asset '{}': built {label} '{item}': {} vertices, {} indices, {} joints, {} morph target(s)",
            asset.id,
            imported.vertices.len(),
            imported.indices.len(),
            imported.skeleton.len(),
            imported.morph_target_names.len()
        );
        progress.end(&item, false);
    }
    Ok(())
}

// Generate the mesh the asset's `body` arg describes.
fn build_body(asset: &WorldJsonlAsset) -> io::Result<ImportedSkinnedMesh> {
    let named = |e: String| invalid(format!("Asset '{}': {e}", asset.id));
    let args = crate::compile::geometry::skinned_mesh_args(&asset.args).map_err(named)?;
    let body = args.body.unwrap_or_default();
    crate::compile::character::body::build(&body, &args.skeleton).map_err(named)
}

// Build the skinned mesh a `character_model` arg describes.
fn import_character(
    name: &str,
    arg: serde_json::Value,
    root: Option<&Root>,
) -> io::Result<ImportedSkinnedMesh> {
    let arg: crate::compile::character::import::CharacterModelArg = serde_json::from_value(arg)
        .map_err(|e| invalid(format!("Asset '{name}': character_model: {e}")))?;
    crate::compile::character::import::import_model(name, &arg.schema, &arg.model, root)
        .map_err(invalid)
}

// Read the slice of `source` under `root` that `selector` names.
fn import(
    format: MeshFormat,
    source: &str,
    selector: SkinSelector,
    root: Option<&Root>,
) -> Result<ImportedSkinnedMesh, String> {
    match format {
        MeshFormat::Gltf => crate::import::gltf::import_skinned_glb(source, selector, root),
        MeshFormat::Fbx => {
            if selector != SkinSelector::whole(selector.skin_index) {
                return Err("primitive_index and chunk_index need a glTF source".to_string());
            }
            let path =
                concinnity_host::store::source::resolve(source, root).map_err(|e| e.to_string())?;
            crate::import::fbx::import_skinned_fbx(&path.to_string_lossy(), selector.skin_index)
        }
    }
}
