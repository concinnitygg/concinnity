//! Build-time expansion of a scene file into Concinnity asset entries
//! (Texture / Material / Mesh / Model / Prop / `InstancedProp` / lights /
//! `Camera3D`, plus `SkinnedMesh` / Animation for a file that carries rigs, see
//! `rig`). Each entry references
//! the source file by path: geometry is filled in later by the desugar passes
//! in `pipeline::desugar` and texture pixels by `compile_texture_payload`, so the
//! generated entries carry no inline vertex or pixel data. The expansion is
//! driven from a `SceneImport` asset by
//! `crate::build_only::scene_import::expand::expand_scene_imports`.
//!
//! Two container formats are supported, dispatched by `source` extension:
//!   - `.fbx` via `crate::import::fbx`
//!   - `.glb` / `.gltf` via `crate::import::gltf` / `crate::import::glb`
//!
//! Each format writes its own textures, materials and meshes and reads its nodes
//! into a `graph::SceneGraph` (`fbx_nodes`, `gltf_nodes`). `emit` turns that into
//! everything the scene places, the same way for both.
//!
//! PBR mapping, FBX texture slot -> Concinnity Material field:
//!   `DiffuseColor`  -> albedo
//!   `NormalMap`     -> `normal_map`
//!   `SpecularColor` -> `orm_map`      (packed occlusion / roughness / metalness)
//!   `EmissiveColor` -> `emissive_map`
//!   (the diffuse and emissive textures are sRGB, the others linear data)
//!
//! PBR mapping, glTF -> Concinnity Material:
//!   baseColorTexture         -> albedo
//!   baseColorFactor.rgb      -> tint
//!   normalTexture            -> `normal_map`
//!   metallicRoughnessTexture -> `orm_map`  (glTF packs G = roughness, B = metalness)
//!   emissiveTexture          -> `emissive_map`
//!   (the base color and emissive textures are sRGB, the others linear data)
//!   metallicFactor           -> metallic
//!   roughnessFactor          -> roughness
//!   emissiveFactor           -> `emissive_factor`
//!   alphaMode MASK           -> `alpha_cutoff` (from alphaCutoff, default 0.5)
//! Anything else a file uses is named in a warning, see `gltf_report`.
//! occlusionTexture is dropped on purpose: the screen-space pass is the engine's
//! ambient-occlusion source, and `Material::orm_map` reserves its red channel for
//! that reason. alphaMode BLEND is dropped too, because `Material::transparent`
//! means refracting glass, not a blended card.

mod bounds;
mod camera;
mod emit;
mod fbx_nodes;
mod gltf_instances;
mod gltf_material;
mod gltf_nodes;
mod gltf_report;
mod gltf_rig;
mod graph;
mod light;
mod names;
mod rig;

use crate::authoring::world::args_with_id;
use bounds::{Bounds, include_point};
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::SkinSelector;
use concinnity_host::store::source::Root;
use graph::{ModelPart, SceneGraph, SceneModel};
use rig::{SkinnedPart, rig_entries};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

use crate::import::glb::{U16_CAPACITY, draws_triangles, skinned_rest_positions, u16_chunks};

// Knobs threaded in from the `SceneImport` asset's args. `name_prefix` is the
// import's (unique) asset name, sanitized; every generated asset name carries
// it so the expansion never collides with hand-authored assets.
#[derive(Debug, Clone)]
pub(crate) struct ImportOptions {
    pub(crate) name_prefix: String,
    pub texture_max_size: u32,
    pub(crate) emissive_map_strength: f32,
    pub(crate) light_intensity_scale: f32,
    pub(crate) emit_camera: bool,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            name_prefix: "scene".to_string(),
            texture_max_size: 512,
            emissive_map_strength: 3.0,
            light_intensity_scale: 1.0,
            emit_camera: true,
        }
    }
}

// What a scene file expands into.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct SceneExpansion {
    pub entries: Vec<serde_json::Value>,
    // One line per feature of the file that `entries` leaves out.
    pub dropped: Vec<String>,
}

// Expand a scene file into asset entries, dispatching on the source extension.
pub(crate) fn expand_scene(
    source: &str,
    opts: &ImportOptions,
    root: Option<&Root>,
) -> std::io::Result<SceneExpansion> {
    let ext = Path::new(source)
        .extension()
        .and_then(|e| e.to_str())
        .map_or_default(str::to_ascii_lowercase);
    match ext.as_str() {
        "fbx" => expand_fbx(source, opts, root),
        "glb" | "gltf" => expand_glb(source, opts, root),
        other => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "SceneImport source '{source}': unsupported format '.{other}' (supported: .fbx, .glb, .gltf)"
            ),
        )),
    }
}

// Lowercase ASCII-alphanumeric/underscore sanitizer for an asset-name prefix
// and for node-derived prop names. Everything else collapses to underscore so
// the result reads like an identifier.
pub(crate) fn sanitize_name(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "scene".to_string()
    } else {
        out
    }
}

// FBX -> asset entries, which name the source as the world declared it and each
// texture from `root`, as a world names a file.
fn expand_fbx(
    source: &str,
    opts: &ImportOptions,
    root: Option<&Root>,
) -> std::io::Result<SceneExpansion> {
    let path = concinnity_host::store::source::resolve(source, root)?;
    let path = &*path.to_string_lossy();
    // A texture's path is the root's with `/` separators and the rest after it,
    // which on Windows no longer reads as the same path.
    let dir = root.map(|root| root.dir().to_string_lossy().replace('\\', "/"));
    let from_root = |texture: &str| {
        dir.as_deref()
            .and_then(|dir| texture.strip_prefix(dir)?.strip_prefix('/'))
            .unwrap_or(texture)
            .to_string()
    };
    let scene = crate::import::fbx::parse_fbx(path).map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, format!("'{path}': {e}"))
    })?;

    let prefix = &opts.name_prefix;
    let mut entries: Vec<serde_json::Value> = Vec::new();

    // Materials -> entries, interning each referenced texture path once as color
    // and once as data.
    let mut tex_names = TextureNames::new();
    let default_mat = push_default_material(prefix, &mut entries);

    let mut material_names: Vec<String> = Vec::with_capacity(scene.materials.len());
    for (i, m) in scene.materials.iter().enumerate() {
        let name = format!("{prefix}_mat_{i}");
        let mut args = serde_json::Map::new();
        // Smooth, see-through glass: flagged transparent by the FBX, or named
        // like glass/window. Glass renders smooth + translucent (transparent
        // pass when ray tracing is available, else a smooth reflective opaque
        // surface). Frosted glass stays rough/diffuse and emissive "glass"
        // (lamp lenses) stays an opaque glow, so both are excluded.
        let lname = m.name.to_lowercase();
        let is_glass = (m.opacity < 0.95 || lname.contains("glass") || lname.contains("window"))
            && !lname.contains("frosted")
            && !lname.contains("emissive");
        // Glass drops the packed ORM map: its per-texel roughness would override
        // the low scalar roughness below and leave the surface non-reflective.
        let maps = [
            ("albedo", m.albedo.as_ref(), true),
            ("normal_map", m.normal.as_ref(), false),
            ("orm_map", m.orm.as_ref().filter(|_| !is_glass), false),
            ("emissive_map", m.emissive.as_ref(), true),
        ];
        for (field, map, srgb) in maps {
            let Some(map) = map else { continue };
            let texture = intern_texture(
                &from_root(map),
                srgb,
                prefix,
                opts.texture_max_size,
                &mut tex_names,
                &mut entries,
            );
            args.insert(field.into(), serde_json::Value::String(texture));
        }
        args.insert(
            "tint".into(),
            serde_json::json!([m.diffuse[0], m.diffuse[1], m.diffuse[2]]),
        );
        // A textured emissive drives the glow through a punchy factor; without a
        // map, fall back to the FBX emissive factor (usually zero).
        let emissive_factor = if m.emissive.is_some() {
            [opts.emissive_map_strength; 3]
        } else {
            m.emissive_factor
        };
        args.insert(
            "emissive_factor".into(),
            serde_json::json!([emissive_factor[0], emissive_factor[1], emissive_factor[2]]),
        );
        // The scalars multiply the orm_map, so a mapped material leaves both at
        // 1. Glass dropped its map above.
        if is_glass {
            // Smooth dielectric so the reflection passes (SSR / RT) pick it up,
            // plus the transparency that routes it through the transparent pass.
            args.insert("roughness".into(), serde_json::json!(0.08));
            args.insert("metallic".into(), serde_json::json!(0.0));
            let opacity = if m.opacity < 0.95 { m.opacity } else { 0.25 };
            args.insert("opacity".into(), serde_json::json!(opacity));
            args.insert("transparent".into(), serde_json::json!(true));
        } else {
            let (roughness, metallic) = if m.orm.is_some() {
                (1.0, 1.0)
            } else {
                (0.7, 0.0)
            };
            args.insert("roughness".into(), serde_json::json!(roughness));
            args.insert("metallic".into(), serde_json::json!(metallic));
        }

        entries.push(serde_json::json!({
            "type": "Material",
            "args": args_with_id(serde_json::Value::Object(args), &name),
        }));
        material_names.push(name);
    }

    // Primitives drawn by a skin-deformed node expand as a SkinnedMesh below,
    // so they emit no static entries; the primitive index space is the
    // parser's and stays untouched either way.
    let skinned_primitives: HashSet<usize> = scene
        .nodes
        .iter()
        .filter(|p| p.skin_index.is_some())
        .flat_map(|p| p.primitives.iter().copied())
        .collect();

    // Meshes: one per primitive, fanning oversized primitives into u16 chunks.
    // Record the mesh asset name(s) produced for each primitive so a node's
    // model can list them.
    let mut primitive_meshes: Vec<Vec<String>> = vec![Vec::new(); scene.primitives.len()];
    for (i, prim) in scene.primitives.iter().enumerate() {
        if skinned_primitives.contains(&i) {
            continue;
        }
        let chunks = (prim.vertices.len() > U16_CAPACITY).then(|| u16_chunks(&prim.indices).len());
        primitive_meshes[i] = push_mesh_entries(prefix, source, i, chunks, &mut entries);
    }

    let material_of = |primitive: usize| {
        scene.primitives[primitive]
            .material
            .and_then(|mi| material_names.get(mi))
            .unwrap_or(&default_mat)
            .clone()
    };

    // SkinnedMesh + Animation, one set per skin-deformed node.
    let mut parts: Vec<SkinnedPart> = scene
        .nodes
        .iter()
        .filter_map(|node| {
            Some(SkinnedPart {
                selector: SkinSelector::whole(u32::saturating_from(node.skin_index?)),
                material: material_of(*node.primitives.first()?),
            })
        })
        .collect();
    if !parts.is_empty() {
        parts.sort_by_key(|p| p.selector.skin_index);
        let clips = crate::import::fbx::fbx_animation_names(path)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        entries.extend(rig_entries(prefix, source, &parts, &clips));
    }

    let graph = fbx_nodes::scene_graph(&scene, &|primitive| {
        model_parts(&primitive_meshes[primitive], &material_of(primitive))
    });
    let dropped = emit::emit(&graph, opts, &mut entries);
    Ok(SceneExpansion { entries, dropped })
}

// glTF (.glb / .gltf) -> asset entries. The generated entries name the source
// exactly as the world declared it, so each compiles through the same
// resolution the import ran here.
fn expand_glb(
    path: &str,
    opts: &ImportOptions,
    root: Option<&Root>,
) -> std::io::Result<SceneExpansion> {
    let doc = crate::import::glb::parse_glb(path, root)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    let prefix = &opts.name_prefix;
    let mut entries: Vec<serde_json::Value> = Vec::new();

    // Textures: one entry per glTF image, referencing the GLB binary chunk, and
    // a second where materials read the image both as color and as data.
    let images = gltf_material::ImageUses::of(&doc.doc.document);
    for i in 0..doc.doc.document.images().len() {
        for (name, srgb) in images.textures(prefix, i) {
            let mut args = serde_json::Map::new();
            args.insert("source".into(), serde_json::Value::String(path.to_string()));
            args.insert("image_index".into(), serde_json::json!(i));
            if opts.texture_max_size > 0 {
                args.insert("max_size".into(), serde_json::json!(opts.texture_max_size));
            }
            if srgb {
                args.insert("srgb".into(), serde_json::json!(true));
            }
            entries.push(serde_json::json!({
                "type": "Texture",
                "args": args_with_id(serde_json::Value::Object(args), &name),
            }));
        }
    }

    // Materials: one entry per glTF material, mapped onto Concinnity's PBR
    // subset. An asset that references a default (unnamed) glTF material would
    // need a fallback, so emit one extra "default" material the meshes fall
    // back to.
    let default_mat_name = push_default_material(prefix, &mut entries);
    let material_names: Vec<String> = doc
        .doc
        .document
        .materials()
        .enumerate()
        .map(|(i, mat)| {
            let name = format!("{prefix}_mat_{i}");
            let args = gltf_material::map_material(prefix, &mat, &images);
            entries.push(serde_json::json!({
                "type": "Material",
                "args": args_with_id(serde_json::Value::Object(args), &name),
            }));
            name
        })
        .collect();
    let material_of = |primitive: &gltf::Primitive<'_>| {
        primitive
            .material()
            .index()
            .and_then(|i| material_names.get(i))
            .unwrap_or(&default_mat_name)
            .clone()
    };

    // Meshes: one source-referencing entry per primitive, or per u16-safe chunk of an
    // oversized one. Skinned-only meshes emit nothing here but still advance
    // `primitive_index`, which addresses the file's flattened primitive list.
    let skinned_nodes: Vec<gltf::Node<'_>> = doc
        .doc
        .document
        .nodes()
        .filter(|n| n.mesh().is_some() && n.skin().is_some())
        .collect();
    let drawn_static: HashSet<usize> = doc
        .doc
        .document
        .nodes()
        .filter(|n| n.skin().is_none())
        .filter_map(|n| n.mesh().map(|m| m.index()))
        .collect();
    let skinned_only: HashSet<usize> = skinned_nodes
        .iter()
        .filter_map(|n| n.mesh().map(|m| m.index()))
        .filter(|i| !drawn_static.contains(i))
        .collect();

    let mut primitive_counter: usize = 0;
    let mut models: Vec<SceneModel> = Vec::new();
    for gltf_mesh in doc.doc.document.meshes() {
        // One model per glTF mesh. A mesh drawn only by skins, or only as points
        // and lines, leaves an empty one.
        let mut model = SceneModel::default();
        let skip_static = skinned_only.contains(&gltf_mesh.index());
        for primitive in gltf_mesh.primitives() {
            let prim_idx = primitive_counter;
            primitive_counter += 1;

            if skip_static || !draws_triangles(primitive.mode()) {
                continue;
            }
            let material_name = material_of(&primitive);

            let vert_count = primitive
                .get(&gltf::Semantic::Positions)
                .map_or(0, |a| a.count());

            // An oversized primitive's geometry is read now solely to learn how
            // many u16-safe chunks the build will produce.
            let chunks = if vert_count > U16_CAPACITY {
                let (_, indices32) = crate::import::glb::read_primitive_geometry(
                    &doc,
                    path,
                    u32::saturating_from(prim_idx),
                )
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
                Some(u16_chunks(&indices32).len())
            } else {
                None
            };
            let meshes = push_mesh_entries(prefix, path, prim_idx, chunks, &mut entries);
            model.parts.extend(model_parts(&meshes, &material_name));
            let bounds = primitive.bounding_box();
            include_point(&mut model.bounds, bounds.min);
            include_point(&mut model.bounds, bounds.max);
        }
        models.push(model);
    }

    // SkinnedMesh + Animation, one set per skinned part. A skinned node's own
    // transform is not applied to its geometry (the skin's joints place it),
    // so each part renders at the origin.
    let hidden = gltf_nodes::hidden_nodes(&doc.doc.document);
    let parts = gltf_rig::skinned_parts(&doc, path, &skinned_nodes, &hidden, &material_of)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let clips: Vec<String> = doc
        .doc
        .document
        .animations()
        .map(|a| a.name().unwrap_or("").to_string())
        .collect();
    entries.extend(rig_entries(prefix, path, &parts, &clips));

    let graph = SceneGraph {
        nodes: gltf_nodes::scene_nodes(&doc).map_err(|e| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, format!("'{path}': {e}"))
        })?,
        models,
        skinned_bounds: skinned_bounds(&doc, path, &parts)?,
    };
    let mut dropped = gltf_report::dropped_features(&doc.doc.document);
    dropped.extend(emit::emit(&graph, opts, &mut entries));
    Ok(SceneExpansion { entries, dropped })
}

// World-space bounds of each skinned mesh where its joints at rest draw it.
fn skinned_bounds(
    doc: &crate::import::gltf_source::GltfDoc,
    source: &str,
    parts: &[SkinnedPart],
) -> std::io::Result<Option<Bounds>> {
    let mut bounds = None;
    let skins: BTreeSet<u32> = parts.iter().map(|p| p.selector.skin_index).collect();
    for skin_index in skins {
        let drawn = skinned_rest_positions(doc, source, skin_index)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        for p in drawn {
            include_point(&mut bounds, p);
        }
    }
    Ok(bounds)
}

// The material a primitive that names none falls back to. Returns its name.
fn push_default_material(prefix: &str, entries: &mut Vec<serde_json::Value>) -> String {
    let name = format!("{prefix}_mat_default");
    entries.push(serde_json::json!({
        "type": "Material",
        "args": { "$id": name, "roughness": 0.8, "metallic": 0.0 }
    }));
    name
}

// The Mesh entries of one primitive, returning their names: a single entry, or
// one per chunk, each carrying the `chunk_index` the desugar pass slices on,
// when `chunks` says the primitive exceeds the u16 index limit.
fn push_mesh_entries(
    prefix: &str,
    source: &str,
    primitive: usize,
    chunks: Option<usize>,
    entries: &mut Vec<serde_json::Value>,
) -> Vec<String> {
    let mut push = |name: String, chunk: Option<usize>| {
        let mut args = serde_json::json!({
            "$id": name,
            "source": source,
            "primitive_index": primitive,
        });
        if let Some(chunk) = chunk {
            args["chunk_index"] = chunk.into();
        }
        entries.push(serde_json::json!({ "type": "Mesh", "args": args }));
        name
    };
    let name = format!("{prefix}_prim_{primitive}");
    match chunks {
        None => vec![push(name, None)],
        Some(count) => (0..count)
            .map(|c| push(format!("{name}_chunk_{c}"), Some(c)))
            .collect(),
    }
}

// The parts drawing each of `meshes` with `material`.
fn model_parts(meshes: &[String], material: &str) -> Vec<ModelPart> {
    meshes
        .iter()
        .map(|mesh| ModelPart {
            mesh: mesh.clone(),
            material: material.to_string(),
        })
        .collect()
}

// The Texture asset holding each on-disk path, as sRGB color or as linear data.
type TextureNames = HashMap<(String, bool), String>;

// Intern a texture path: emit one Texture asset per unique on-disk path and
// encoding, and return its asset name. A non-zero `max_size` caps the longest
// edge so very large source maps don't bloat the compiled (uncompressed) blob.
fn intern_texture(
    path: &str,
    srgb: bool,
    prefix: &str,
    max_size: u32,
    tex_names: &mut TextureNames,
    entries: &mut Vec<serde_json::Value>,
) -> String {
    let key = (path.to_string(), srgb);
    if let Some(name) = tex_names.get(&key) {
        return name.clone();
    }
    let name = format!("{prefix}_tex_{}", tex_names.len());
    let mut args = serde_json::Map::new();
    args.insert("source".into(), serde_json::Value::String(path.to_string()));
    if max_size > 0 {
        args.insert("max_size".into(), serde_json::json!(max_size));
    }
    if srgb {
        args.insert("srgb".into(), serde_json::json!(true));
    }
    entries.push(serde_json::json!({
        "type": "Texture",
        "args": args_with_id(serde_json::Value::Object(args), &name),
    }));
    tex_names.insert(key, name.clone());
    name
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::glb::test_fixtures::{make_glb, static_triangle_bin, static_triangle_json};
    use concinnity_core::math::SaturatingFrom;

    fn entries_from_scene(
        source: &str,
        opts: &ImportOptions,
        root: Option<&Root>,
    ) -> std::io::Result<Vec<serde_json::Value>> {
        expand_scene(source, opts, root).map(|e| e.entries)
    }

    #[test]
    fn sanitize_name_lowercases_and_replaces_punctuation() {
        assert_eq!(sanitize_name("BistroExterior"), "bistroexterior");
        assert_eq!(sanitize_name("My-Cool.Asset"), "my_cool_asset");
        assert_eq!(sanitize_name(""), "scene");
    }

    #[test]
    fn unsupported_format_errors() {
        let err = entries_from_scene("model.obj", &ImportOptions::default(), None)
            .expect_err("'.obj' is not a SceneImport container format");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains(".obj"));
    }

    #[test]
    fn intern_texture_reuses_name_and_honors_max_size() {
        let mut names = TextureNames::new();
        let mut entries: Vec<serde_json::Value> = Vec::new();

        let a = intern_texture("wall.dds", false, "scn", 512, &mut names, &mut entries);
        let b = intern_texture("wall.dds", false, "scn", 512, &mut names, &mut entries);
        // Same path interns to the same name and emits only one Texture entry.
        assert_eq!(a, b);
        assert_eq!(a, "scn_tex_0");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["args"]["max_size"], serde_json::json!(512));

        // A distinct path gets the next index; max_size 0 omits the cap.
        let c = intern_texture("floor.dds", false, "scn", 0, &mut names, &mut entries);
        assert_eq!(c, "scn_tex_1");
        assert_eq!(entries.len(), 2);
        assert!(entries[1]["args"].get("max_size").is_none());

        // A path read as color too takes a second entry, which is sRGB.
        let color = intern_texture("wall.dds", true, "scn", 512, &mut names, &mut entries);
        assert_eq!(color, "scn_tex_2");
        assert!(entries[0]["args"].get("srgb").is_none());
        assert_eq!(entries[2]["args"]["srgb"], serde_json::json!(true));
    }

    // Assemble a valid binary glTF container: 12-byte header, a JSON chunk
    // padded with spaces, and a BIN chunk padded with zeros.
    fn glb_bytes(json: &str, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = json.as_bytes().to_vec();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let mut bin_bytes = bin.to_vec();
        while !bin_bytes.len().is_multiple_of(4) {
            bin_bytes.push(0);
        }
        let total = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&u32::saturating_from(total).to_le_bytes());
        out.extend_from_slice(&u32::saturating_from(json_bytes.len()).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&u32::saturating_from(bin_bytes.len()).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin_bytes);
        out
    }

    // One scene holding a transform-only pivot at (0,0,1) whose child node
    // "Crate Box" sits at (1,2,3) and carries a single triangle primitive of
    // `vertex_count` positions plus one PBR material. Growing `vertex_count`
    // past the u16 limit exercises the chunking path.
    fn triangle_glb(vertex_count: usize) -> Vec<u8> {
        triangle_glb_with_mode(vertex_count, 4)
    }

    // As above, with an explicit glTF primitive mode (4 = TRIANGLES).
    fn triangle_glb_with_mode(vertex_count: usize, mode: u32) -> Vec<u8> {
        let mut bin = Vec::with_capacity(vertex_count * 12 + 12);
        for i in 0..vertex_count {
            let p: [f32; 3] = match i {
                0 => [0.0, 0.0, 0.0],
                1 => [1.0, 0.0, 0.0],
                2 => [0.0, 1.0, 0.0],
                _ => [0.0; 3],
            };
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let pos_len = bin.len();
        for idx in [0u32, 1, 2] {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        let json = format!(
            r#"{{
  "asset": {{"version": "2.0"}},
  "scene": 0,
  "scenes": [{{"nodes": [0]}}],
  "nodes": [
    {{"name": "Pivot", "children": [1], "translation": [0, 0, 1]}},
    {{"mesh": 0, "name": "Crate Box", "translation": [1, 2, 3]}}
  ],
  "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1, "material": 0, "mode": {mode}}}]}}],
  "materials": [{{"pbrMetallicRoughness": {{"baseColorFactor": [0.5, 0.25, 0.125, 1.0], "metallicFactor": 0.5, "roughnessFactor": 0.25}}, "emissiveFactor": [0.5, 0.0, 0.0]}}],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": {vc}, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}},
    {{"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}}
  ],
  "bufferViews": [
    {{"buffer": 0, "byteOffset": 0, "byteLength": {pos_len}}},
    {{"buffer": 0, "byteOffset": {pos_len}, "byteLength": 12}}
  ],
  "buffers": [{{"byteLength": {total}}}]
}}"#,
            vc = vertex_count,
            mode = mode,
            pos_len = pos_len,
            total = bin.len(),
        );
        glb_bytes(&json, &bin)
    }

    fn find<'a>(entries: &'a [serde_json::Value], name: &str, ty: &str) -> &'a serde_json::Value {
        entries
            .iter()
            .find(|e| e["args"]["$id"] == name && e["type"] == ty)
            .unwrap_or_else(|| panic!("expected entry {name} of type {ty} in {entries:#?}"))
    }

    #[test]
    fn glb_scene_expands_to_materials_meshes_models_props_and_camera() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tri.glb");
        std::fs::write(&path, triangle_glb(3)).unwrap();
        let path = path.to_str().unwrap();

        let opts = ImportOptions {
            name_prefix: "scn".to_string(),
            ..ImportOptions::default()
        };
        let entries = entries_from_scene(path, &opts, None).expect("expand glb");

        // Material 0 maps the glTF PBR factors; the powers of two used in the
        // fixture are exact in f32/f64, so equality holds.
        let mat = find(&entries, "scn_mat_0", "Material");
        assert_eq!(mat["args"]["tint"], serde_json::json!([0.5, 0.25, 0.125]));
        assert_eq!(mat["args"]["metallic"], serde_json::json!(0.5));
        assert_eq!(mat["args"]["roughness"], serde_json::json!(0.25));
        assert_eq!(
            mat["args"]["emissive_factor"],
            serde_json::json!([0.5, 0.0, 0.0])
        );

        // A fallback material is always emitted for unassigned primitives.
        find(&entries, "scn_mat_default", "Material");

        // The mesh entry references the source by path with no inline data.
        let mesh = find(&entries, "scn_prim_0", "Mesh");
        assert_eq!(mesh["args"]["source"], serde_json::json!(path));
        assert_eq!(mesh["args"]["primitive_index"], serde_json::json!(0));
        assert!(mesh["args"].get("chunk_index").is_none());
        assert!(mesh["args"].get("vertices").is_none());

        // The model groups the primitive with its material.
        let model = find(&entries, "scn_model_0", "Model");
        assert_eq!(model["args"]["meshes"][0]["mesh"], "scn_prim_0");
        assert_eq!(model["args"]["meshes"][0]["material"], "scn_mat_0");

        // The mesh-bearing node becomes a Prop named from its sanitized node
        // name, under the Prop of the node above it.
        let prop = find(&entries, "scn_crate_box", "Prop");
        assert_eq!(prop["args"]["model"], "scn_model_0");
        assert_eq!(prop["args"]["position"], serde_json::json!([1.0, 2.0, 3.0]));
        assert_eq!(prop["args"]["parent"], "scn_pivot");
        let pivot = find(&entries, "scn_pivot", "Prop");
        assert_eq!(
            pivot["args"]["position"],
            serde_json::json!([0.0, 0.0, 1.0])
        );

        // A camera is framed to the world-space AABB.
        let cam = find(&entries, "scn_cam", "Camera3D");
        assert!(cam["args"]["position"][2].as_f64().unwrap() > 4.0);
    }

    #[test]
    fn glb_skinned_nodes_expand_to_skinned_meshes_and_clips_not_props() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hero.glb");
        std::fs::write(&path, crate::import::glb::test_fixtures::two_skin_glb()).unwrap();
        let path = path.to_str().unwrap();

        let opts = ImportOptions {
            name_prefix: "hero".to_string(),
            ..ImportOptions::default()
        };
        let entries = entries_from_scene(path, &opts, None).expect("expand glb");

        // One SkinnedMesh per skinned node, each selecting its own part and
        // taking its mesh's material.
        let body = find(&entries, "hero_skin_0", "SkinnedMesh");
        assert_eq!(body["args"]["source"], serde_json::json!(path));
        assert_eq!(body["args"]["skin_index"], serde_json::json!(0));
        assert_eq!(body["args"]["material"], "hero_mat_0");
        let hair = find(&entries, "hero_skin_1", "SkinnedMesh");
        assert_eq!(hair["args"]["skin_index"], serde_json::json!(1));
        assert_eq!(hair["args"]["material"], "hero_mat_1");

        // Every part gets the clip, targeting its own mesh.
        let body_clip = find(&entries, "hero_anim_0_wave_0", "Animation");
        assert_eq!(body_clip["args"]["target"], "hero_skin_0");
        assert_eq!(body_clip["args"]["source"], serde_json::json!(path));
        let hair_clip = find(&entries, "hero_anim_1_wave_0", "Animation");
        assert_eq!(hair_clip["args"]["target"], "hero_skin_1");

        // The skinned geometry must not also expand statically: a Prop beside
        // the SkinnedMesh would draw the character twice, once in bind pose.
        assert!(
            entries.iter().all(|e| e["type"] != "Prop"),
            "skinned nodes emit no Prop: {entries:#?}"
        );
        assert!(entries.iter().all(|e| e["type"] != "Mesh"));
        assert!(entries.iter().all(|e| e["type"] != "Model"));

        // The character still bounds a camera, framed where it renders.
        find(&entries, "hero_cam", "Camera3D");
    }

    #[test]
    fn glb_mesh_drawn_by_both_a_skinned_and_a_static_node_keeps_its_static_entries() {
        // Only geometry drawn *exclusively* by skinned nodes drops its static
        // entries; a mesh a plain node also draws still needs them.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mixed.glb");
        let mut json = crate::import::glb::test_fixtures::two_skin_json();
        json["nodes"] = serde_json::json!([
            {"mesh": 0, "skin": 0, "name": "body"},
            {"name": "root", "children": [2], "translation": [0.0, 1.0, 0.0]},
            {"name": "tip", "translation": [0.0, 0.5, 0.0]},
            {"mesh": 1, "skin": 0, "name": "hair"},
            {"mesh": 1, "name": "hair_prop", "translation": [9.0, 0.0, 0.0]}
        ]);
        json["scenes"] = serde_json::json!([{"nodes": [0, 1, 3, 4]}]);
        let bytes = make_glb(
            &json,
            Some(&crate::import::glb::test_fixtures::two_skin_bin()),
        );
        std::fs::write(&path, bytes).unwrap();

        let opts = ImportOptions {
            name_prefix: "mix".to_string(),
            ..ImportOptions::default()
        };
        let entries = entries_from_scene(path.to_str().unwrap(), &opts, None).expect("expand glb");

        // Mesh 1 keeps its static entries for the plain node...
        find(&entries, "mix_prim_1", "Mesh");
        find(&entries, "mix_model_1", "Model");
        let prop = find(&entries, "mix_hair_prop", "Prop");
        assert_eq!(prop["args"]["model"], "mix_model_1");
        // ...while mesh 0, drawn only by the skinned body, drops them. Its
        // primitive index is still 0, so `mix_prim_1` addresses the file's
        // second primitive as it always did.
        assert!(entries.iter().all(|e| e["args"]["$id"] != "mix_prim_0"));
        assert!(entries.iter().all(|e| e["args"]["$id"] != "mix_model_0"));
        // Both skinned parts still expand.
        find(&entries, "mix_skin_0", "SkinnedMesh");
        find(&entries, "mix_skin_1", "SkinnedMesh");
    }

    #[test]
    fn glb_without_skins_generates_no_rig_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tri.glb");
        std::fs::write(&path, triangle_glb(3)).unwrap();

        let entries = entries_from_scene(path.to_str().unwrap(), &ImportOptions::default(), None)
            .expect("expand");
        assert!(entries.iter().all(|e| e["type"] != "SkinnedMesh"));
        assert!(entries.iter().all(|e| e["type"] != "Animation"));
    }

    // A character modeled in centimeters, lying down, under an armature that
    // scales it to meters and stands it up.
    #[test]
    fn glb_camera_frames_a_skinned_mesh_as_its_armature_draws_it() {
        use crate::import::glb::test_fixtures::Fixture;

        let mut f = Fixture::new();
        let pos = f.positions(&[[-50.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, 0.0, 200.0]]);
        let joints = f.accessor(&[0; 12], 5121, 3, "VEC4");
        let weights = f.vec4(&[[1.0, 0.0, 0.0, 0.0]; 3]);
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let glb = f.build(serde_json::json!({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {
                "POSITION": pos, "JOINTS_0": joints, "WEIGHTS_0": weights
            }}]}],
            "skins": [{"joints": [2]}],
            "nodes": [
                {"mesh": 0, "skin": 0},
                {"children": [2], "scale": [0.01, 0.01, 0.01],
                 "rotation": [-half, 0.0, 0.0, half]},
                {"name": "hips"}
            ],
            "scenes": [{"nodes": [0, 1]}],
            "scene": 0
        }));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hero.glb");
        std::fs::write(&path, glb).unwrap();
        let entries =
            entries_from_scene(path.to_str().unwrap(), &scene_opts(), None).expect("expand");

        let camera = find(&entries, "scn_cam", "Camera3D");
        let drawn = camera::framed_camera("scn", Some(([-0.5, 0.0, 0.0], [0.5, 2.0, 0.0])))
            .expect("a camera");
        for axis in 0..3 {
            let at = |c: &serde_json::Value| c["args"]["position"][axis].as_f64().unwrap();
            assert!(
                (at(camera) - at(&drawn)).abs() < 1e-3,
                "{camera} is not {drawn}"
            );
        }
    }

    #[test]
    fn glb_skin_without_clips_generates_the_mesh_only() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bind.glb");
        let bytes = make_glb(
            &crate::import::glb::test_fixtures::skinned_json(true, true, false),
            Some(&crate::import::glb::test_fixtures::skinned_bin()),
        );
        std::fs::write(&path, bytes).unwrap();

        let opts = ImportOptions {
            name_prefix: "rig".to_string(),
            ..ImportOptions::default()
        };
        let entries = entries_from_scene(path.to_str().unwrap(), &opts, None).expect("expand");
        find(&entries, "rig_skin_0", "SkinnedMesh");
        assert!(entries.iter().all(|e| e["type"] != "Animation"));
    }

    #[test]
    fn glb_scene_with_emit_camera_false_omits_the_camera() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tri.glb");
        std::fs::write(&path, triangle_glb(3)).unwrap();

        let opts = ImportOptions {
            name_prefix: "scn".to_string(),
            emit_camera: false,
            ..ImportOptions::default()
        };
        let entries = entries_from_scene(path.to_str().unwrap(), &opts, None).expect("expand glb");
        assert!(entries.iter().all(|e| e["type"] != "Camera3D"));
    }

    #[test]
    fn glb_oversized_primitive_fans_into_chunked_meshes() {
        // One more vertex than the u16 index space forces the chunk path.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("big.glb");
        std::fs::write(&path, triangle_glb(U16_CAPACITY + 1)).unwrap();
        let path = path.to_str().unwrap();

        let opts = ImportOptions {
            name_prefix: "big".to_string(),
            ..ImportOptions::default()
        };
        let entries = entries_from_scene(path, &opts, None).expect("expand glb");

        // The single triangle re-chunks into one u16-safe slice; the entry
        // carries the chunk index and there is no unchunked mesh entry.
        let mesh = find(&entries, "big_prim_0_chunk_0", "Mesh");
        assert_eq!(mesh["args"]["chunk_index"], serde_json::json!(0));
        assert!(entries.iter().all(|e| e["args"]["$id"] != "big_prim_0"));

        let model = find(&entries, "big_model_0", "Model");
        assert_eq!(model["args"]["meshes"][0]["mesh"], "big_prim_0_chunk_0");
    }

    #[test]
    fn glb_without_a_scene_emits_geometry_but_no_props_or_camera() {
        // A glTF may omit the scene graph entirely. There is then no node to
        // place, so no Prop is emitted and nothing bounds a camera, but the
        // mesh and material entries still expand.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("no_scene.glb");
        let json = r#"{
  "asset": {"version": "2.0"},
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
    {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}
  ],
  "bufferViews": [
    {"buffer": 0, "byteOffset": 0, "byteLength": 36},
    {"buffer": 0, "byteOffset": 36, "byteLength": 12}
  ],
  "buffers": [{"byteLength": 48}]
}"#;
        let mut bin: Vec<u8> = Vec::new();
        for c in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            bin.extend_from_slice(&c.to_le_bytes());
        }
        for idx in [0u32, 1, 2] {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        std::fs::write(&path, glb_bytes(json, &bin)).unwrap();

        let opts = ImportOptions {
            name_prefix: "scn".to_string(),
            ..ImportOptions::default()
        };
        let entries = entries_from_scene(path.to_str().unwrap(), &opts, None).expect("expand glb");
        find(&entries, "scn_prim_0", "Mesh");
        find(&entries, "scn_model_0", "Model");
        assert!(entries.iter().all(|e| e["type"] != "Prop"));
        assert!(entries.iter().all(|e| e["type"] != "Camera3D"));
    }

    #[test]
    fn glb_points_are_skipped_without_renumbering_the_other_primitives() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mixed.glb");
        let mut json = static_triangle_json();
        let triangle = json["meshes"][0]["primitives"][0].clone();
        let mut points = triangle.clone();
        points["mode"] = 0.into();
        json["meshes"] = serde_json::json!([
            {"primitives": [points, triangle]}, {"primitives": [points]}
        ]);
        json["nodes"] = serde_json::json!([{"mesh": 0}, {"mesh": 1}]);
        json["scenes"] = serde_json::json!([{"nodes": [0, 1]}]);
        std::fs::write(&path, make_glb(&json, Some(&static_triangle_bin()))).unwrap();

        let entries = entries_from_scene(path.to_str().unwrap(), &scene_opts(), None).unwrap();
        let mesh = find(&entries, "scn_prim_1", "Mesh");
        assert_eq!(mesh["args"]["primitive_index"], 1);
        let count = |ty: &str| entries.iter().filter(|e| e["type"] == ty).count();
        // The mesh that holds nothing but points leaves no empty Model behind.
        assert_eq!((count("Mesh"), count("Model"), count("Prop")), (1, 1, 1));
    }

    #[test]
    fn glb_nodes_sharing_a_name_become_distinct_props() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("twins.glb");
        let mut json = static_triangle_json();
        json["nodes"] = serde_json::json!([
            {"mesh": 0, "name": "Crate"},
            {"mesh": 0, "name": "Crate"},
            {"mesh": 0, "name": "crate"},
            {"mesh": 0, "name": "cam"}
        ]);
        json["scenes"] = serde_json::json!([{"nodes": [0, 1, 2, 3]}]);
        std::fs::write(&path, make_glb(&json, Some(&static_triangle_bin()))).unwrap();

        let entries = entries_from_scene(path.to_str().unwrap(), &scene_opts(), None).unwrap();
        let props: Vec<&str> = entries
            .iter()
            .filter(|e| e["type"] == "Prop")
            .filter_map(|e| e["args"]["$id"].as_str())
            .collect();
        assert_eq!(
            props,
            ["scn_crate", "scn_crate_2", "scn_crate_3", "scn_cam_2"]
        );
        find(&entries, "scn_cam", "Camera3D");
    }

    // Everything a glTF scene can place, through the file and back out.
    #[test]
    fn glb_lights_camera_instances_and_hidden_nodes_expand() {
        let mut f = crate::import::glb::test_fixtures::Fixture::new();
        let pos = f.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let places = f.vec3(&[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]);
        let extensions = [
            "KHR_lights_punctual",
            "EXT_mesh_gpu_instancing",
            "KHR_node_visibility",
        ];
        let glb = f.build(serde_json::json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": extensions,
            "extensionsRequired": extensions,
            "extensions": {"KHR_lights_punctual": {"lights": [{"type": "point", "range": 5.0}]}},
            "cameras": [{"type": "perspective", "perspective": {"yfov": 1.0, "znear": 0.1}}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": pos}}]}],
            "nodes": [
                {"name": "Post", "translation": [0.0, 4.0, 0.0], "children": [1, 2, 3]},
                {"name": "Shade", "mesh": 0},
                {"name": "Bulb", "extensions": {"KHR_lights_punctual": {"light": 0}}},
                {"name": "Eye", "camera": 0},
                {"name": "Trees", "mesh": 0, "extensions": {"EXT_mesh_gpu_instancing": {
                    "attributes": {"TRANSLATION": places}
                }}},
                {"name": "Ghost", "mesh": 0, "extensions": {
                    "KHR_node_visibility": {"visible": false}
                }}
            ],
            "scenes": [{"nodes": [0, 4, 5]}]
        }));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("all.glb");
        std::fs::write(&path, glb).unwrap();

        let SceneExpansion { entries, dropped } =
            expand_scene(path.to_str().unwrap(), &scene_opts(), None).unwrap();
        assert!(dropped.is_empty(), "{dropped:?}");
        let shade = find(&entries, "scn_shade", "Prop");
        assert_eq!(shade["args"]["parent"], "scn_post");
        find(&entries, "scn_post", "Prop");
        let count = |ty: &str| entries.iter().filter(|e| e["type"] == ty).count();
        assert_eq!(count("Prop"), 2);

        let up = serde_json::json!([0.0, 4.0, 0.0]);
        let bulb = find(&entries, "scn_bulb_light", "PointLight");
        assert_eq!(bulb["args"]["position"], up);
        assert_eq!(bulb["args"]["range"], 5.0);
        assert_eq!(
            find(&entries, "scn_cam", "Camera3D")["args"]["position"],
            up
        );
        let trees = find(&entries, "scn_trees_instances", "InstancedProp");
        assert_eq!(trees["args"]["mesh"], "scn_prim_0");
        assert_eq!(trees["args"]["instances"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn a_hidden_skinned_node_leaves_the_others_their_numbers() {
        let mut json = crate::import::glb::test_fixtures::two_skin_json();
        json["extensionsUsed"] = serde_json::json!(["KHR_node_visibility"]);
        json["nodes"][0]["extensions"] =
            serde_json::json!({"KHR_node_visibility": {"visible": false}});
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hidden.glb");
        let bin = crate::import::glb::test_fixtures::two_skin_bin();
        std::fs::write(&path, make_glb(&json, Some(&bin))).unwrap();

        let entries = entries_from_scene(path.to_str().unwrap(), &scene_opts(), None).unwrap();
        let skins: Vec<&serde_json::Value> = entries
            .iter()
            .filter(|e| e["type"] == "SkinnedMesh")
            .map(|e| &e["args"]["skin_index"])
            .collect();
        assert_eq!(skins, [1]);
    }

    // The two-part character fixture with both triangles on one mesh, which
    // `materials` gives a material each.
    fn two_primitive_skin(materials: [u32; 2]) -> Vec<u8> {
        use crate::import::glb::test_fixtures::{two_skin_bin, two_skin_json};
        let mut json = two_skin_json();
        let mut primitives = [
            json["meshes"][0]["primitives"][0].clone(),
            json["meshes"][1]["primitives"][0].clone(),
        ];
        for (primitive, material) in primitives.iter_mut().zip(materials) {
            primitive["material"] = material.into();
        }
        json["meshes"] = serde_json::json!([{"primitives": primitives}]);
        json["nodes"].as_array_mut().unwrap().truncate(3);
        json["scenes"] = serde_json::json!([{"nodes": [0, 1]}]);
        make_glb(&json, Some(&two_skin_bin()))
    }

    #[test]
    fn a_skinned_mesh_with_several_materials_expands_to_one_part_per_primitive() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hero.glb");
        std::fs::write(&path, two_primitive_skin([0, 1])).unwrap();
        let entries = entries_from_scene(path.to_str().unwrap(), &scene_opts(), None).unwrap();
        for i in 0..2 {
            let part = find(&entries, &format!("scn_skin_0_prim_{i}"), "SkinnedMesh");
            assert_eq!(part["args"]["primitive_index"], i);
            assert_eq!(part["args"]["material"], format!("scn_mat_{i}"));
            let clip = find(
                &entries,
                &format!("scn_anim_0_prim_{i}_wave_0"),
                "Animation",
            );
            assert_eq!(clip["args"]["target"], part["args"]["$id"]);
        }

        // One shared material needs no split.
        std::fs::write(&path, two_primitive_skin([1, 1])).unwrap();
        let entries = entries_from_scene(path.to_str().unwrap(), &scene_opts(), None).unwrap();
        let whole = find(&entries, "scn_skin_0", "SkinnedMesh");
        assert_eq!(whole["args"]["material"], "scn_mat_1");
        assert!(whole["args"].get("primitive_index").is_none());
    }

    #[test]
    fn glb_extension_dispatch_is_case_insensitive() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("upper.GLB");
        std::fs::write(&path, triangle_glb(3)).unwrap();

        let entries = entries_from_scene(path.to_str().unwrap(), &ImportOptions::default(), None)
            .expect("expand");
        assert!(entries.iter().any(|e| e["type"] == "Mesh"));
    }

    #[test]
    fn missing_glb_file_errors_with_the_path() {
        let err = entries_from_scene("/no/such/scene.glb", &ImportOptions::default(), None)
            .expect_err("missing file");
        assert!(err.to_string().contains("/no/such/scene.glb"));
    }

    #[test]
    fn corrupt_glb_errors_as_invalid_data() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("junk.glb");
        std::fs::write(&path, b"definitely not a glb").unwrap();

        let err = entries_from_scene(path.to_str().unwrap(), &ImportOptions::default(), None)
            .expect_err("corrupt file");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("not a valid glTF"));
    }

    #[test]
    fn missing_fbx_file_errors() {
        let err = entries_from_scene("/no/such/scene.fbx", &ImportOptions::default(), None)
            .expect_err("missing file");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("/no/such/scene.fbx"));
    }

    // Like `triangle_glb`, but with one embedded image and a material that
    // binds it as both base-color and normal texture, exercising the images()
    // loop and the texture-reference branches in `expand_glb`.
    fn textured_triangle_glb() -> Vec<u8> {
        let mut bin = Vec::new();
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let pos_len = bin.len();
        for idx in [0u32, 1, 2] {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        let idx_end = bin.len();
        // The image bytes are never decoded during expansion (only a Texture
        // entry pointing at the source is emitted), so arbitrary padding stands
        // in for the encoded pixels. Its odd length leaves the binary chunk
        // needing tail padding.
        bin.extend_from_slice(&[0u8; 14]);
        let json = format!(
            r#"{{
  "asset": {{"version": "2.0"}},
  "scene": 0,
  "scenes": [{{"nodes": [0, 1]}}],
  "nodes": [
    {{"mesh": 0, "name": "Crate", "translation": [0, 0, 0]}},
    {{"mesh": 0, "translation": [5, 0, 0]}}
  ],
  "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1, "material": 0, "mode": 4}}]}}],
  "materials": [{{
    "pbrMetallicRoughness": {{
      "baseColorTexture": {{"index": 0}},
      "metallicRoughnessTexture": {{"index": 1}},
      "metallicFactor": 0.0,
      "roughnessFactor": 1.0
    }},
    "normalTexture": {{"index": 0}},
    "emissiveTexture": {{"index": 2}},
    "emissiveFactor": [1.0, 1.0, 1.0],
    "occlusionTexture": {{"index": 3}}
  }}, {{
    "pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}},
    "alphaMode": "MASK",
    "alphaCutoff": 0.25
  }}, {{
    "pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}},
    "alphaMode": "BLEND"
  }}, {{
    "pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0, "texCoord": 1}}}}
  }}],
  "textures": [{{"source": 0}}, {{"source": 1}}, {{"source": 2}}, {{"source": 3}}],
  "images": [
    {{"bufferView": 2, "mimeType": "image/png"}},
    {{"bufferView": 2, "mimeType": "image/png"}},
    {{"bufferView": 2, "mimeType": "image/png"}},
    {{"bufferView": 2, "mimeType": "image/png"}}
  ],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}},
    {{"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}}
  ],
  "bufferViews": [
    {{"buffer": 0, "byteOffset": 0, "byteLength": {pos_len}}},
    {{"buffer": 0, "byteOffset": {pos_len}, "byteLength": 12}},
    {{"buffer": 0, "byteOffset": {idx_end}, "byteLength": 14}}
  ],
  "buffers": [{{"byteLength": {total}}}]
}}"#,
            pos_len = pos_len,
            idx_end = idx_end,
            total = bin.len(),
        );
        glb_bytes(&json, &bin)
    }

    // Minimal binary FBX writer: emits only the nodes `crate::import::fbx::parse_fbx`
    // reads, so a fixture scene can be assembled without a checked-in file.
    struct FbxWriter {
        writer: fbxcel::writer::v7400::binary::Writer<std::io::Cursor<Vec<u8>>>,
    }

    impl FbxWriter {
        fn new() -> Self {
            Self {
                writer: fbxcel::writer::v7400::binary::Writer::new(
                    std::io::Cursor::new(Vec::new()),
                    fbxcel::low::FbxVersion::V7_4,
                )
                .expect("fbx writer"),
            }
        }

        fn open(&mut self, name: &str) {
            self.writer.new_node(name).expect("open node");
        }

        fn close(&mut self) {
            self.writer.close_node().expect("close node");
        }

        // Object header: id, then the `Name\0\u{1}Class` pair exporters emit.
        fn open_object(&mut self, class: &str, id: i64, name: &str) {
            let mut attrs = self.writer.new_node(class).expect("open object");
            attrs.append_i64(id).expect("object id");
            attrs
                .append_string_direct(&format!("{name}\u{0}\u{1}{class}"))
                .expect("object name");
            attrs.append_string_direct("").expect("object subclass");
        }

        fn text(&mut self, name: &str, value: &str) {
            let mut attrs = self.writer.new_node(name).expect("open node");
            attrs.append_string_direct(value).expect("text value");
            self.close();
        }

        fn f64_array(&mut self, name: &str, values: &[f64]) {
            let mut attrs = self.writer.new_node(name).expect("open node");
            attrs
                .append_arr_f64_from_iter(None, values.iter().copied())
                .expect("f64 array");
            self.close();
        }

        fn i32_array(&mut self, name: &str, values: &[i32]) {
            let mut attrs = self.writer.new_node(name).expect("open node");
            attrs
                .append_arr_i32_from_iter(None, values.iter().copied())
                .expect("i32 array");
            self.close();
        }

        // A `Properties70` entry: name, type, subtype, flags, then values.
        fn prop_header(
            &mut self,
            name: &str,
            ty: &str,
        ) -> fbxcel::writer::v7400::binary::AttributesWriter<'_, std::io::Cursor<Vec<u8>>> {
            let mut attrs = self.writer.new_node("P").expect("open P");
            for field in [name, ty, "", "A"] {
                attrs.append_string_direct(field).expect("P field");
            }
            attrs
        }

        fn prop_vec3(&mut self, name: &str, value: [f64; 3]) {
            let mut attrs = self.prop_header(name, "Vector3D");
            for v in value {
                attrs.append_f64(v).expect("P value");
            }
            self.close();
        }

        fn prop_scalar(&mut self, name: &str, value: f64) {
            let mut attrs = self.prop_header(name, "double");
            attrs.append_f64(value).expect("P value");
            self.close();
        }

        fn connect(&mut self, kind: &str, child: i64, parent: i64, property: Option<&str>) {
            let mut attrs = self.writer.new_node("C").expect("open C");
            attrs.append_string_direct(kind).expect("connection kind");
            attrs.append_i64(child).expect("child id");
            attrs.append_i64(parent).expect("parent id");
            if let Some(property) = property {
                attrs.append_string_direct(property).expect("property");
            }
            self.close();
        }

        fn write(self, path: &Path) {
            let sink = self
                .writer
                .finalize_and_flush(&fbxcel::writer::v7400::binary::FbxFooter::default())
                .expect("finalize fbx");
            std::fs::write(path, sink.into_inner()).expect("write fbx");
        }
    }

    // A two-model scene: "Crate Box" carries a quad split across an opaque and
    // a glass material slot; the second model is unnamed and has no material.
    // Two further materials cover the frosted and named-glass paths.
    fn write_scene_fbx(path: &Path) {
        let mut f = FbxWriter::new();
        f.open("Objects");

        f.open_object("Geometry", 100, "CubeMesh");
        f.f64_array(
            "Vertices",
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        );
        // Two triangles; the last corner of each polygon is stored complemented.
        f.i32_array("PolygonVertexIndex", &[0, 1, !2, 1, 3, !2]);
        f.open("LayerElementMaterial");
        f.text("MappingInformationType", "ByPolygon");
        f.i32_array("Materials", &[0, 1]);
        f.close();
        f.close();

        f.open_object("Model", 200, "Crate Box");
        f.open("Properties70");
        f.prop_vec3("Lcl Translation", [1.0, 2.0, 3.0]);
        f.close();
        f.close();

        f.open_object("Geometry", 101, "PlaneMesh");
        f.f64_array("Vertices", &[0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0]);
        f.i32_array("PolygonVertexIndex", &[0, 1, !2]);
        f.close();

        f.open_object("Model", 201, "");
        f.close();

        f.open_object("Material", 300, "Stone");
        f.open("Properties70");
        f.prop_vec3("DiffuseColor", [0.5, 0.25, 0.125]);
        f.close();
        f.close();

        f.open_object("Material", 301, "GlassPane");
        f.open("Properties70");
        f.prop_scalar("Opacity", 0.25);
        f.prop_vec3("EmissiveColor", [0.25, 0.5, 0.75]);
        f.close();
        f.close();

        f.open_object("Material", 302, "FrostedGlass");
        f.close();

        f.open_object("Material", 303, "WindowPane");
        f.open("Properties70");
        f.prop_scalar("TransparencyFactor", 0.0);
        f.close();
        f.close();

        for (id, file) in [
            (400, "tex/stone_albedo.png"),
            (401, "tex/stone_normal.png"),
            (402, "tex/stone_orm.png"),
            (403, "tex/stone_emissive.png"),
            (404, "tex/glass_orm.png"),
        ] {
            f.open_object("Texture", id, file);
            f.text("RelativeFilename", file);
            f.close();
        }
        f.close();

        f.open("Connections");
        f.connect("OO", 100, 200, None);
        f.connect("OO", 200, 0, None);
        f.connect("OO", 300, 200, None);
        f.connect("OO", 301, 200, None);
        f.connect("OO", 101, 201, None);
        f.connect("OO", 201, 0, None);
        f.connect("OP", 400, 300, Some("DiffuseColor"));
        f.connect("OP", 401, 300, Some("NormalMap"));
        f.connect("OP", 402, 300, Some("SpecularColor"));
        f.connect("OP", 403, 300, Some("EmissiveColor"));
        f.connect("OP", 404, 301, Some("SpecularColor"));
        f.close();

        f.write(path);
    }

    fn scene_opts() -> ImportOptions {
        ImportOptions {
            name_prefix: "scn".to_string(),
            texture_max_size: 256,
            emissive_map_strength: 2.5,
            light_intensity_scale: 1.0,
            emit_camera: true,
        }
    }

    // Under a root, what an FBX import writes names each file from it, as an
    // application does, so the files are read through the same check.
    #[test]
    fn an_fbx_under_a_root_names_its_files_from_the_root() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().canonicalize().unwrap();
        std::fs::create_dir(folder.join("models")).unwrap();
        write_scene_fbx(&folder.join("models/scene.fbx"));
        let root = Root::at(&folder);
        let entries =
            entries_from_scene("models/scene.fbx", &scene_opts(), Some(&root)).expect("expand");
        let tex = find(&entries, "scn_tex_0", "Texture");
        assert_eq!(tex["args"]["source"], "models/tex/stone_albedo.png");
        let sources: Vec<&str> = entries
            .iter()
            .filter(|entry| entry["type"] == "Mesh")
            .filter_map(|entry| entry["args"]["source"].as_str())
            .collect();
        assert!(!sources.is_empty());
        assert!(sources.iter().all(|source| *source == "models/scene.fbx"));

        let err = entries_from_scene("../scene.fbx", &scene_opts(), Some(&root)).unwrap_err();
        assert!(
            err.to_string().contains("outside the content root"),
            "{err}"
        );
    }

    #[test]
    fn fbx_materials_map_textures_factors_and_glass_onto_the_pbr_subset() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("scene.fbx");
        write_scene_fbx(&path);
        let entries =
            entries_from_scene(path.to_str().unwrap(), &scene_opts(), None).expect("expand");

        // Each referenced texture is interned once, in material/slot order, and
        // resolves relative to the .fbx directory.
        let tex = find(&entries, "scn_tex_0", "Texture");
        assert_eq!(
            tex["args"]["source"],
            serde_json::json!(
                dir.path()
                    .join("tex/stone_albedo.png")
                    .to_string_lossy()
                    .replace('\\', "/")
            )
        );
        assert_eq!(tex["args"]["max_size"], serde_json::json!(256));

        let stone = find(&entries, "scn_mat_0", "Material");
        assert_eq!(stone["args"]["albedo"], "scn_tex_0");
        assert_eq!(stone["args"]["normal_map"], "scn_tex_1");
        assert_eq!(stone["args"]["orm_map"], "scn_tex_2");
        assert_eq!(stone["args"]["emissive_map"], "scn_tex_3");
        // The diffuse and emissive maps are color; the others are data.
        let srgb: Vec<bool> = (0..4)
            .map(|i| find(&entries, &format!("scn_tex_{i}"), "Texture")["args"]["srgb"] == true)
            .collect();
        assert_eq!(srgb, [true, false, false, true]);
        assert_eq!(stone["args"]["tint"], serde_json::json!([0.5, 0.25, 0.125]));
        // A textured emissive drives the glow from the import option, not the
        // FBX factor.
        assert_eq!(
            stone["args"]["emissive_factor"],
            serde_json::json!([2.5, 2.5, 2.5])
        );
        // The packed map is the surface: scalars of one leave it unscaled.
        assert_eq!(stone["args"]["roughness"], serde_json::json!(1.0));
        assert_eq!(stone["args"]["metallic"], serde_json::json!(1.0));
        assert!(stone["args"].get("transparent").is_none());

        // Glass keeps its FBX emissive factor, drops the packed ORM map, and
        // turns smooth + transparent.
        let glass = find(&entries, "scn_mat_1", "Material");
        assert!(glass["args"].get("orm_map").is_none());
        assert!(
            !entries.iter().any(|e| e["args"]["source"]
                .as_str()
                .is_some_and(|s| s.contains("glass_orm"))),
            "the dropped glass ORM map must not be interned"
        );
        assert_eq!(
            glass["args"]["emissive_factor"],
            serde_json::json!([0.25, 0.5, 0.75])
        );
        assert_eq!(glass["args"]["roughness"], serde_json::json!(0.08));
        assert_eq!(glass["args"]["opacity"], serde_json::json!(0.25));
        assert_eq!(glass["args"]["transparent"], serde_json::json!(true));

        // Frosted glass stays a rough opaque surface.
        let frosted = find(&entries, "scn_mat_2", "Material");
        assert_eq!(frosted["args"]["roughness"], serde_json::json!(0.7));
        assert!(frosted["args"].get("transparent").is_none());

        // An opaque material named like a window is glass with a default
        // see-through amount.
        let window = find(&entries, "scn_mat_3", "Material");
        assert_eq!(window["args"]["roughness"], serde_json::json!(0.08));
        assert_eq!(window["args"]["opacity"], serde_json::json!(0.25));

        // The fallback material unassigned primitives use.
        let default_mat = find(&entries, "scn_mat_default", "Material");
        assert_eq!(default_mat["args"]["roughness"], serde_json::json!(0.8));
    }

    #[test]
    fn fbx_scene_expands_to_meshes_models_props_and_a_framed_camera() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("scene.fbx");
        write_scene_fbx(&path);
        let source = path.to_str().unwrap();
        let entries = entries_from_scene(source, &scene_opts(), None).expect("expand");

        // One Mesh per material group, referencing the source by path only.
        for i in 0..3 {
            let mesh = find(&entries, &format!("scn_prim_{i}"), "Mesh");
            assert_eq!(mesh["args"]["source"], serde_json::json!(source));
            assert_eq!(mesh["args"]["primitive_index"], serde_json::json!(i));
            assert!(mesh["args"].get("chunk_index").is_none());
        }
        assert!(entries.iter().all(|e| e["args"]["$id"] != "scn_prim_3"));

        // The first model groups both of its material slots.
        let model = find(&entries, "scn_model_0", "Model");
        assert_eq!(
            model["args"]["meshes"],
            serde_json::json!([
                {"mesh": "scn_prim_0", "material": "scn_mat_0"},
                {"mesh": "scn_prim_1", "material": "scn_mat_1"},
            ])
        );
        // The second has no material connection and falls back to the default.
        let model = find(&entries, "scn_model_1", "Model");
        assert_eq!(
            model["args"]["meshes"],
            serde_json::json!([{"mesh": "scn_prim_2", "material": "scn_mat_default"}])
        );

        // A named node becomes a sanitized Prop at its own
        // transform; an unnamed one falls back to its index.
        let prop = find(&entries, "scn_crate_box", "Prop");
        assert_eq!(prop["args"]["model"], "scn_model_0");
        assert_eq!(prop["args"]["position"], serde_json::json!([1.0, 2.0, 3.0]));
        assert_eq!(prop["args"]["scale"], serde_json::json!([1.0, 1.0, 1.0]));
        let unnamed = find(&entries, "scn_node_1", "Prop");
        assert_eq!(unnamed["args"]["model"], "scn_model_1");

        // The camera is framed to the scene's world-space bounds.
        let cam = find(&entries, "scn_cam", "Camera3D");
        assert!(cam["args"]["position"][2].as_f64().unwrap() > 3.0);
    }

    #[test]
    fn fbx_scene_with_emit_camera_false_omits_the_camera() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("scene.fbx");
        write_scene_fbx(&path);
        let opts = ImportOptions {
            emit_camera: false,
            ..scene_opts()
        };
        let entries = entries_from_scene(path.to_str().unwrap(), &opts, None).expect("expand");
        assert!(entries.iter().all(|e| e["type"] != "Camera3D"));
    }

    // One primitive whose polygon-vertex corners outnumber the u16 index
    // space: corners never share a vertex, so 21846 triangles over three
    // control points overflow it.
    fn write_oversized_fbx(path: &Path) {
        let mut f = FbxWriter::new();
        f.open("Objects");
        f.open_object("Geometry", 100, "BigMesh");
        f.f64_array("Vertices", &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let triangles = U16_CAPACITY / 3 + 1;
        let mut pvi: Vec<i32> = Vec::with_capacity(triangles * 3);
        for _ in 0..triangles {
            pvi.extend_from_slice(&[0, 1, !2]);
        }
        f.i32_array("PolygonVertexIndex", &pvi);
        f.close();
        f.open_object("Model", 200, "Big");
        f.close();
        f.close();

        f.open("Connections");
        f.connect("OO", 100, 200, None);
        f.connect("OO", 200, 0, None);
        f.close();
        f.write(path);
    }

    #[test]
    fn fbx_oversized_primitive_fans_into_chunked_meshes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("big.fbx");
        write_oversized_fbx(&path);
        let opts = ImportOptions {
            name_prefix: "big".to_string(),
            ..ImportOptions::default()
        };
        let entries = entries_from_scene(path.to_str().unwrap(), &opts, None).expect("expand");

        // 65538 vertices split into a full u16 chunk plus the remainder, each
        // emitted as its own Mesh carrying the chunk index to re-slice on.
        for chunk in 0..2 {
            let mesh = find(&entries, &format!("big_prim_0_chunk_{chunk}"), "Mesh");
            assert_eq!(mesh["args"]["primitive_index"], serde_json::json!(0));
            assert_eq!(mesh["args"]["chunk_index"], serde_json::json!(chunk));
        }
        assert!(entries.iter().all(|e| e["args"]["$id"] != "big_prim_0"));

        let model = find(&entries, "big_model_0", "Model");
        assert_eq!(model["args"]["meshes"][0]["mesh"], "big_prim_0_chunk_0");
        assert_eq!(model["args"]["meshes"][1]["mesh"], "big_prim_0_chunk_1");
    }

    #[test]
    fn fbx_skinned_nodes_expand_to_skinned_meshes_and_clips_not_props() {
        let file = crate::import::fbx::fixtures::two_part_rig_with_clip();
        let opts = ImportOptions {
            name_prefix: "hero".to_string(),
            ..ImportOptions::default()
        };
        let entries = entries_from_scene(file.path(), &opts, None).expect("expand fbx");

        // Both skin-deformed geometries expand, ranked in Geometry declaration
        // order so the selector matches the importer's own scan.
        let body = find(&entries, "hero_skin_0", "SkinnedMesh");
        assert_eq!(body["args"]["source"], serde_json::json!(file.path()));
        assert_eq!(body["args"]["skin_index"], serde_json::json!(0));
        let hair = find(&entries, "hero_skin_1", "SkinnedMesh");
        assert_eq!(hair["args"]["skin_index"], serde_json::json!(1));

        // The clip is generated for each part against its own mesh.
        assert_eq!(
            find(&entries, "hero_anim_0_wave_0", "Animation")["args"]["target"],
            "hero_skin_0"
        );
        assert_eq!(
            find(&entries, "hero_anim_1_wave_0", "Animation")["args"]["target"],
            "hero_skin_1"
        );

        // No static twin of the skinned geometry.
        assert!(
            entries.iter().all(|e| e["type"] != "Prop"),
            "skinned nodes emit no Prop: {entries:#?}"
        );
        assert!(entries.iter().all(|e| e["type"] != "Mesh"));
    }

    #[test]
    fn fbx_static_scene_generates_no_rig_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("scene.fbx");
        write_scene_fbx(&path);
        let entries =
            entries_from_scene(path.to_str().unwrap(), &scene_opts(), None).expect("expand");
        assert!(entries.iter().all(|e| e["type"] != "SkinnedMesh"));
        assert!(entries.iter().all(|e| e["type"] != "Animation"));
        // The static expansion is untouched: every prop and mesh still lands.
        find(&entries, "scn_prim_0", "Mesh");
        find(&entries, "scn_crate_box", "Prop");
    }

    #[test]
    fn corrupt_fbx_errors_as_invalid_data() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("junk.fbx");
        std::fs::write(&path, b"definitely not an fbx").unwrap();

        let err = entries_from_scene(path.to_str().unwrap(), &ImportOptions::default(), None)
            .expect_err("corrupt file");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("not a valid FBX file"), "{err}");
    }

    #[test]
    fn glb_embedded_image_becomes_a_texture_bound_to_the_material() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tex.glb");
        std::fs::write(&path, textured_triangle_glb()).unwrap();
        let path = path.to_str().unwrap();

        let opts = ImportOptions {
            name_prefix: "scn".to_string(),
            ..ImportOptions::default()
        };
        let entries = entries_from_scene(path, &opts, None).expect("expand glb");

        // The image yields a Texture entry referencing the GLB by path + index.
        let tex = find(&entries, "scn_tex_0", "Texture");
        assert_eq!(tex["args"]["source"], serde_json::json!(path));
        assert_eq!(tex["args"]["image_index"], serde_json::json!(0));

        // The material reads that image as both albedo and normal map, so its
        // color is a texture of its own. It carries the packed
        // metallic-roughness + emissive images from the file.
        let mat = find(&entries, "scn_mat_0", "Material");
        assert_eq!(mat["args"]["albedo"], "scn_tex_0_color");
        assert_eq!(mat["args"]["normal_map"], "scn_tex_0");
        assert_eq!(mat["args"]["orm_map"], "scn_tex_1");
        assert_eq!(mat["args"]["emissive_map"], "scn_tex_2");
        assert_eq!(
            mat["args"]["emissive_factor"],
            serde_json::json!([1.0, 1.0, 1.0])
        );
        // Only the color images are sRGB; the data and the unused one are not.
        for (name, image, srgb) in [
            ("scn_tex_0", 0, false),
            ("scn_tex_0_color", 0, true),
            ("scn_tex_1", 1, false),
            ("scn_tex_2", 2, true),
            ("scn_tex_3", 3, false),
        ] {
            let tex = find(&entries, name, "Texture");
            assert_eq!(tex["args"]["image_index"], image, "{name}");
            assert_eq!(tex["args"]["srgb"] == true, srgb, "{name}");
        }
        // The source's occlusion texture (image 3) is deliberately unwired:
        // ambient occlusion comes from the screen-space pass, and `orm_map`
        // reserves its red channel for exactly that reason.
        assert!(
            mat["args"]
                .as_object()
                .expect("material args")
                .values()
                .all(|v| v.as_str() != Some("scn_tex_3")),
            "the occlusion image must not be bound: {}",
            mat["args"]
        );

        // alphaMode MASK becomes a cutout threshold; BLEND stays unmapped
        // (`transparent` means refracting glass, not a blended card).
        let cutout = find(&entries, "scn_mat_1", "Material");
        assert_eq!(cutout["args"]["alpha_cutoff"], serde_json::json!(0.25));
        let blended = find(&entries, "scn_mat_2", "Material");
        assert!(blended["args"].get("alpha_cutoff").is_none());
        assert!(blended["args"].get("transparent").is_none());
        assert!(mat["args"].get("alpha_cutoff").is_none());

        // The second node draws the same mesh but carries no name, so it is
        // named after its walk order instead.
        let unnamed = find(&entries, "scn_node_1", "Prop");
        assert_eq!(unnamed["args"]["model"], "scn_model_0");
        assert_eq!(
            unnamed["args"]["position"],
            serde_json::json!([5.0, 0.0, 0.0])
        );
    }

    #[test]
    fn glb_texture_max_size_of_zero_leaves_the_texture_uncapped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tex.glb");
        std::fs::write(&path, textured_triangle_glb()).unwrap();

        let opts = ImportOptions {
            name_prefix: "scn".to_string(),
            texture_max_size: 0,
            ..ImportOptions::default()
        };
        let entries = entries_from_scene(path.to_str().unwrap(), &opts, None).expect("expand glb");
        let tex = find(&entries, "scn_tex_0", "Texture");
        assert!(tex["args"].get("max_size").is_none());
    }
}
