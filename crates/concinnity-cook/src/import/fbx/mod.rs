//! Imports a binary FBX scene (v7.4 / v7.5) into engine-native assets. The
//! scene is reduced to three flat lists: materials (with their resolved texture
//! paths), geometry primitives (one per material group within a mesh, in
//! geometry-local space), and scene nodes (each with its parent, its transform
//! under it, and the indices of its primitives).
//!
//! Only what the renderer needs is extracted: positions, the first UV set, and
//! per-polygon material assignment. Normals and tangents are recomputed by the
//! mesh build, so FBX normal layers are ignored. Geometry is kept in local space
//! and the node transform travels on the node, mirroring the glTF import.
//!
//! FBX texture slots are mapped from the connection property they bind to:
//! `DiffuseColor` -> albedo, `NormalMap` -> normal, `SpecularColor` -> packed ORM
//! (occlusion/roughness/metalness), `EmissiveColor` -> emissive.

mod anim;
#[cfg(test)]
pub(super) mod fixtures;
mod graph;
mod skin;

pub(crate) use anim::fbx_animation_names;
pub use anim::import_fbx_animation;
use concinnity_core::math::{SaturatingFrom, narrow_f32};
use concinnity_engine::components::VertexData;
use concinnity_engine::transform::{
    IDENTITY, Mat4, Transform, decompose, euler_yxz_from_quat, mat4_mul,
};
use fbxcel::low::v7400::AttributeValue;
use fbxcel::tree::any::AnyTree;
use fbxcel::tree::v7400::NodeHandle;
use graph::{Kind, ObjectGraph};
pub(crate) use skin::import_skinned_fbx;
use std::collections::HashMap;
use std::path::Path;

use crate::import::NEUTRAL_COLOR;

/// A material with its scalar factors and resolved on-disk texture paths.
pub(crate) struct FbxMaterial {
    /// The material's name in the FBX document.
    pub name: String,
    /// Albedo texture path, when the material names one.
    pub albedo: Option<String>,
    /// Normal-map path, when the material names one.
    pub normal: Option<String>,
    /// Occlusion / roughness / metalness texture path, when named.
    pub orm: Option<String>,
    /// Emissive texture path, when the material names one.
    pub emissive: Option<String>,
    /// Diffuse color, linear RGB.
    pub diffuse: [f32; 3],
    /// Emissive color times its strength, linear RGB.
    pub emissive_factor: [f32; 3],
    /// Surface opacity in [0, 1]; 1 = fully opaque. Read from the FBX Opacity /
    /// `TransparencyFactor` property (glass/windows export < 1). 1.0 when absent.
    pub opacity: f32,
}

/// One material group of a mesh: geometry-local vertices and triangle indices.
pub(crate) struct FbxPrimitive {
    /// The primitive's vertices.
    pub vertices: Vec<VertexData>,
    /// Triangle indices into `vertices`.
    pub indices: Vec<u32>,
    /// Index into the scene's material list, when the primitive names one.
    pub material: Option<usize>,
}

/// A scene node: where it stands under its parent, and the geometry drawn there.
pub(crate) struct FbxNode {
    /// The node's name in the FBX document.
    pub name: String,
    /// Index into the scene's node list of the node above, if any.
    pub parent: Option<usize>,
    /// Placement relative to the parent.
    pub local: Transform,
    /// Further offset of the node's own geometry, which its children do not
    /// inherit. `None` when there is none.
    pub geometric: Option<Transform>,
    /// Indices into the scene's primitive list.
    pub primitives: Vec<usize>,
    /// Rank of this node's geometry among the file's skin-deformed geometries,
    /// in Geometry declaration order, or `None` when it is static. Matches the
    /// `skin_index` the skinned importer selects on.
    pub skin_index: Option<usize>,
}

/// The fully extracted scene.
pub(crate) struct FbxScene {
    /// Materials declared by the document.
    pub materials: Vec<FbxMaterial>,
    /// Primitives declared by the document.
    pub primitives: Vec<FbxPrimitive>,
    /// Nodes in declaration order, where a child can precede its parent.
    pub nodes: Vec<FbxNode>,
}

// Raw geometry of a primitive (clones out of the parsed scene), in the same
// `(Vec<VertexData>, Vec<u32>)` shape the glTF importer produces so the shared
// `split_into_u16_chunks` chunker applies unchanged.
pub(crate) fn read_primitive_geometry(
    scene: &FbxScene,
    index: u32,
) -> Result<(Vec<VertexData>, Vec<u32>), String> {
    scene
        .primitives
        .get(index as usize)
        .map(|p| (p.vertices.clone(), p.indices.clone()))
        .ok_or_else(|| format!("fbx primitive_index {index} out of range"))
}

fn attr_i64(a: &AttributeValue) -> Option<i64> {
    match a {
        AttributeValue::I64(v) => Some(*v),
        AttributeValue::I32(v) => Some(i64::from(*v)),
        _ => None,
    }
}

fn attr_str(a: &AttributeValue) -> Option<&str> {
    match a {
        AttributeValue::String(s) => Some(s.as_str()),
        _ => None,
    }
}

fn attr_f64(a: &AttributeValue) -> Option<f64> {
    match a {
        AttributeValue::F64(v) => Some(*v),
        AttributeValue::F32(v) => Some(f64::from(*v)),
        AttributeValue::I32(v) => Some(f64::from(*v)),
        AttributeValue::I64(v) => Some(*v as f64),
        _ => None,
    }
}

// First attribute of a node as a typed array, one accessor per FBX array
// attribute kind.
macro_rules! arr_accessors {
    ($($name:ident => $ty:ty, $variant:ident;)*) => {$(
        fn $name<'a>(n: &NodeHandle<'a>) -> Option<&'a [$ty]> {
            match n.attributes().first()? {
                AttributeValue::$variant(v) => Some(v),
                _ => None,
            }
        }
    )*};
}

arr_accessors! {
    arr_f64 => f64, ArrF64;
    arr_i32 => i32, ArrI32;
    arr_i64 => i64, ArrI64;
    arr_f32 => f32, ArrF32;
}

// First string attribute of a named child node (e.g. RelativeFilename).
fn child_str<'a>(n: &NodeHandle<'a>, name: &str) -> Option<&'a str> {
    n.first_child_by_name(name)
        .and_then(|c| c.attributes().first().and_then(attr_str))
}

// An object's clean name (second attribute, trimmed at the FBX
// `name\0\u{1}Class` separator).
fn object_name(n: &NodeHandle<'_>) -> String {
    n.attributes()
        .get(1)
        .and_then(attr_str)
        .map_or_default(|s| s.split('\u{0}').next().unwrap_or(s).to_string())
}

// Read a `Properties70` P entry's three numeric values (x, y, z at attribute
// indices 4..7).
fn prop_vec3(p70: &NodeHandle<'_>, name: &str) -> Option<[f64; 3]> {
    for p in p70.children_by_name("P") {
        let a = p.attributes();
        if a.first().and_then(attr_str) == Some(name) {
            return Some([
                a.get(4).and_then(attr_f64)?,
                a.get(5).and_then(attr_f64)?,
                a.get(6).and_then(attr_f64)?,
            ]);
        }
    }
    None
}

// Read a `Properties70` P entry's single numeric value (at attribute index 4).
fn prop_scalar(p70: &NodeHandle<'_>, name: &str) -> Option<f64> {
    for p in p70.children_by_name("P") {
        let a = p.attributes();
        if a.first().and_then(attr_str) == Some(name) {
            return a.get(4).and_then(attr_f64);
        }
    }
    None
}

fn translate(t: [f64; 3]) -> Mat4 {
    let mut m = IDENTITY;
    m[3][0] = narrow_f32(t[0]);
    m[3][1] = narrow_f32(t[1]);
    m[3][2] = narrow_f32(t[2]);
    m
}

fn scale_mat(s: [f64; 3]) -> Mat4 {
    let mut m = IDENTITY;
    m[0][0] = narrow_f32(s[0]);
    m[1][1] = narrow_f32(s[1]);
    m[2][2] = narrow_f32(s[2]);
    m
}

fn rot_x(deg: f64) -> Mat4 {
    let (s, c) = narrow_f32(deg).to_radians().sin_cos();
    let mut m = IDENTITY;
    m[1][1] = c;
    m[1][2] = s;
    m[2][1] = -s;
    m[2][2] = c;
    m
}

fn rot_y(deg: f64) -> Mat4 {
    let (s, c) = narrow_f32(deg).to_radians().sin_cos();
    let mut m = IDENTITY;
    m[0][0] = c;
    m[0][2] = -s;
    m[2][0] = s;
    m[2][2] = c;
    m
}

fn rot_z(deg: f64) -> Mat4 {
    let (s, c) = narrow_f32(deg).to_radians().sin_cos();
    let mut m = IDENTITY;
    m[0][0] = c;
    m[0][1] = s;
    m[1][0] = -s;
    m[1][1] = c;
    m
}

// XYZ euler composition, the order FBX PreRotation always uses.
fn rot_ordered_xyz(r_deg: [f64; 3]) -> Mat4 {
    rot_ordered(r_deg, 0)
}

// Euler composition honoring an FBX RotationOrder enum: 0 XYZ, 1 XZY,
// 2 YZX, 3 YXZ, 4 ZXY, 5 ZYX (application order; matrices multiply
// right-to-left for column vectors). SphericXYZ (6) falls back to XYZ.
fn rot_ordered(r_deg: [f64; 3], order: i32) -> Mat4 {
    let x = rot_x(r_deg[0]);
    let y = rot_y(r_deg[1]);
    let z = rot_z(r_deg[2]);
    let [a, b, c] = match order {
        1 => [x, z, y],
        2 => [y, z, x],
        3 => [y, x, z],
        4 => [z, x, y],
        5 => [z, y, x],
        _ => [x, y, z],
    };
    mat4_mul(c, mat4_mul(b, a))
}

// Scene-pose local transform of a node including its PreRotation and
// RotationOrder: T * Rpre * R * S. Used for skeleton joints that carry no
// cluster bind matrix.
fn node_scene_local(model: &NodeHandle<'_>) -> Mat4 {
    let Some(p70) = model.first_child_by_name("Properties70") else {
        return IDENTITY;
    };
    let t = prop_vec3(&p70, "Lcl Translation").unwrap_or([0.0, 0.0, 0.0]);
    let r = prop_vec3(&p70, "Lcl Rotation").unwrap_or([0.0, 0.0, 0.0]);
    let s = prop_vec3(&p70, "Lcl Scaling").unwrap_or([1.0, 1.0, 1.0]);
    let pre = prop_vec3(&p70, "PreRotation").unwrap_or([0.0, 0.0, 0.0]);
    let order = i32::saturating_from(prop_scalar(&p70, "RotationOrder").unwrap_or(0.0));
    let rot = mat4_mul(rot_ordered_xyz(pre), rot_ordered(r, order));
    mat4_mul(translate(t), mat4_mul(rot, scale_mat(s)))
}

// The translation, XYZ rotation and scale of `model` under the three property
// names given, or `None` when it sets none of them.
fn placement(model: &NodeHandle<'_>, names: [&str; 3]) -> Option<Transform> {
    let p70 = model.first_child_by_name("Properties70")?;
    let [translation, rotation, scale] = names.map(|name| prop_vec3(&p70, name));
    if translation.is_none() && rotation.is_none() && scale.is_none() {
        return None;
    }
    let (_, turn, _) = decompose(rot_ordered_xyz(rotation.unwrap_or_default()));
    Some(Transform {
        position: translation.unwrap_or_default().map(narrow_f32),
        rotation_deg: euler_yxz_from_quat(turn),
        scale: scale.unwrap_or([1.0; 3]).map(narrow_f32),
    })
}

// Where a Model node stands under its parent.
fn local_transform(model: &NodeHandle<'_>) -> Transform {
    let names = ["Lcl Translation", "Lcl Rotation", "Lcl Scaling"];
    placement(model, names).unwrap_or_default()
}

// The offset of a Model node's own geometry, when it has one.
fn geometric_transform(model: &NodeHandle<'_>) -> Option<Transform> {
    let names = [
        "GeometricTranslation",
        "GeometricRotation",
        "GeometricScaling",
    ];
    placement(model, names).filter(|t| t.model_matrix() != IDENTITY)
}

// Whether an FBX-authored path is absolute on the machine that wrote it.
// `Path::is_absolute` cannot answer this: an FBX may come from any OS, and a
// POSIX "/tex/x.png" is not absolute on Windows while a "C:/tex/x.png" is not
// absolute anywhere else. Separators are normalized to "/" before this runs.
fn is_author_absolute(path: &str) -> bool {
    let bytes = path.as_bytes();
    path.starts_with('/')
        || (bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':')
}

// Resolve an FBX texture's RelativeFilename to a path under the FBX directory.
fn resolve_texture_path(tex: &NodeHandle<'_>, fbx_dir: &Path) -> Option<String> {
    let rel = child_str(tex, "RelativeFilename").or_else(|| child_str(tex, "FileName"))?;
    let rel = rel.replace('\\', "/");
    let joined = if is_author_absolute(&rel) {
        // Absolute author-machine path: keep only the file name under the local dir.
        match Path::new(&rel).file_name() {
            Some(name) => fbx_dir.join(name),
            // Nothing to rebase (e.g. a bare root); leave it as authored.
            None => return Some(rel),
        }
    } else {
        fbx_dir.join(&rel)
    };
    // `join` uses the host separator; the result is an asset source string that
    // keys the cook cache, so keep it forward-slashed on every platform.
    Some(joined.to_string_lossy().replace('\\', "/"))
}

// Meters per FBX file unit, from GlobalSettings. FBX's native unit is the
// centimeter: UnitScaleFactor 1.0 means cm, 100.0 means meters. The skinned
// and animation importers normalize to meters so characters, capsules, and
// root motion agree with the glTF path; the static-scene path keeps file
// units (Bistro-era worlds are authored against them).
fn unit_scale_to_meters(root: &NodeHandle<'_>) -> f32 {
    let factor = root
        .first_child_by_name("GlobalSettings")
        .and_then(|gs| gs.first_child_by_name("Properties70"))
        .and_then(|p| prop_scalar(&p, "UnitScaleFactor"))
        .unwrap_or(1.0);
    narrow_f32(factor / 100.0)
}

// Read a binary FBX file into its v7.4/7.5 node tree.
fn load_tree(path: &str) -> Result<fbxcel::tree::v7400::Tree, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("could not open '{path}': {e}"))?;
    let reader = std::io::BufReader::new(file);
    match AnyTree::from_seekable_reader(reader)
        .map_err(|e| format!("'{path}': not a valid FBX file: {e}"))?
    {
        AnyTree::V7400(_ver, tree, _footer) => Ok(tree),
        _ => Err(format!("'{path}': unsupported FBX version")),
    }
}

/// Parse a binary FBX file into an [`FbxScene`].
pub(crate) fn parse_fbx(path: &str) -> Result<FbxScene, String> {
    let tree = load_tree(path)?;
    let root = tree.root();
    let graph = ObjectGraph::read(&root, path)?;
    let fbx_dir = Path::new(path).parent().unwrap_or_else(|| Path::new("."));
    let (materials, material_index) = read_materials(&graph, fbx_dir);

    let model_parent: HashMap<i64, i64> = graph.links(Kind::Model, Kind::Model).collect();
    let model_geometry: HashMap<i64, i64> = graph
        .links(Kind::Geometry, Kind::Model)
        .map(|(geometry, model)| (model, geometry))
        .collect();
    let mut model_materials: HashMap<i64, Vec<Option<usize>>> = HashMap::new();
    for (material, model) in graph.links(Kind::Material, Kind::Model) {
        model_materials
            .entry(model)
            .or_default()
            .push(material_index.get(&material).copied());
    }
    let node_index: HashMap<i64, usize> = graph
        .objects(Kind::Model)
        .enumerate()
        .map(|(i, (id, _))| (id, i))
        .collect();
    let skin_rank: HashMap<i64, usize> = graph
        .skinned_geometries()
        .into_iter()
        .enumerate()
        .map(|(rank, (geometry, _))| (geometry, rank))
        .collect();

    // Models are visited in object order for a stable primitive index space
    // (desugar and the scene expansion must agree).
    let mut primitives: Vec<FbxPrimitive> = Vec::new();
    let mut nodes: Vec<FbxNode> = Vec::with_capacity(node_index.len());
    for (model_id, model) in graph.objects(Kind::Model) {
        let geometry_id = model_geometry.get(&model_id);
        let first = primitives.len();
        if let Some(geometry) = geometry_id.and_then(|&id| graph.get(Kind::Geometry, id)) {
            let local_mats = model_materials.get(&model_id).map_or_default(Vec::as_slice);
            primitives.extend(
                extract_geometry_groups(&geometry, local_mats)
                    .into_iter()
                    .filter(|(_, vertices, indices)| !vertices.is_empty() && !indices.is_empty())
                    .map(|(material, vertices, indices)| FbxPrimitive {
                        vertices,
                        indices,
                        material,
                    }),
            );
        }
        nodes.push(FbxNode {
            name: object_name(&model),
            parent: model_parent
                .get(&model_id)
                .and_then(|p| node_index.get(p))
                .copied(),
            local: local_transform(&model),
            geometric: geometric_transform(&model),
            primitives: (first..primitives.len()).collect(),
            skin_index: geometry_id.and_then(|id| skin_rank.get(id)).copied(),
        });
    }

    Ok(FbxScene {
        materials,
        primitives,
        nodes,
    })
}

// Every material in declaration order, and its index in that list by object id.
fn read_materials(
    graph: &ObjectGraph<'_>,
    fbx_dir: &Path,
) -> (Vec<FbxMaterial>, HashMap<i64, usize>) {
    let mut index: HashMap<i64, usize> = HashMap::new();
    let mut materials: Vec<FbxMaterial> = Vec::new();
    for (id, node) in graph.objects(Kind::Material) {
        index.insert(id, materials.len());
        materials.push(read_material(&node));
    }
    for (texture, material, property) in graph.property_links(Kind::Texture, Kind::Material) {
        let Some(material) = index.get(&material).and_then(|&i| materials.get_mut(i)) else {
            continue;
        };
        let slot = match property {
            "DiffuseColor" => &mut material.albedo,
            "NormalMap" => &mut material.normal,
            "SpecularColor" => &mut material.orm,
            "EmissiveColor" => &mut material.emissive,
            _ => continue,
        };
        *slot = graph
            .get(Kind::Texture, texture)
            .and_then(|t| resolve_texture_path(&t, fbx_dir));
    }
    (materials, index)
}

// A material's name and scalar factors, with no texture bound.
fn read_material(node: &NodeHandle<'_>) -> FbxMaterial {
    let p70 = node.first_child_by_name("Properties70");
    let diffuse = p70
        .and_then(|p| prop_vec3(&p, "DiffuseColor"))
        .map_or([1.0; 3], |v| v.map(narrow_f32));
    // A material that does not glow can still name a color, with a factor of 0.
    // An absent factor is 1, the FBX default.
    let emissive_strength = p70
        .and_then(|p| prop_scalar(&p, "EmissiveFactor"))
        .unwrap_or(1.0);
    let emissive_factor = p70
        .and_then(|p| prop_vec3(&p, "EmissiveColor").or_else(|| prop_vec3(&p, "Emissive")))
        .map_or([0.0; 3], |v| v.map(|c| narrow_f32(c * emissive_strength)));
    // Opacity: `Opacity` (1 = opaque) preferred; else `TransparencyFactor`
    // (0 = opaque, so invert). Absent -> fully opaque.
    let opacity = p70
        .and_then(|p| {
            prop_scalar(&p, "Opacity")
                .or_else(|| prop_scalar(&p, "TransparencyFactor").map(|t| 1.0 - t))
        })
        .map_or(1.0, |v| narrow_f32(v.clamp(0.0, 1.0)));
    FbxMaterial {
        name: object_name(node),
        albedo: None,
        normal: None,
        orm: None,
        emissive: None,
        diffuse,
        emissive_factor,
        opacity,
    }
}

// Decode the control-point index of a polygon-vertex entry. The last vertex of
// each polygon is stored as the bitwise complement of its index.
fn decode_pvi(raw: i32) -> (i32, bool) {
    if raw < 0 { (!raw, true) } else { (raw, false) }
}

// Look up a polygon-vertex UV, flipping V from FBX bottom-up to top-down.
fn lookup_uv(uv: Option<&[f64]>, indexed: bool, uv_index: Option<&[i32]>, pv: usize) -> [f32; 2] {
    let Some(uv) = uv else { return [0.0, 0.0] };
    let k = if indexed {
        uv_index
            .and_then(|ui| ui.get(pv))
            .copied()
            .map_or(0, usize::saturating_from)
    } else {
        pv
    };
    let u = narrow_f32(uv.get(k * 2).copied().unwrap_or(0.0));
    let v = narrow_f32(uv.get(k * 2 + 1).copied().unwrap_or(0.0));
    [u, 1.0 - v]
}

// Split a geometry into per-material primitives: triangulate polygons (fan) and
// deduplicate vertices by (control point, UV index) so UV seams stay sharp.
fn extract_geometry_groups(
    geom: &NodeHandle<'_>,
    local_mats: &[Option<usize>],
) -> Vec<(Option<usize>, Vec<VertexData>, Vec<u32>)> {
    let positions = geom
        .first_child_by_name("Vertices")
        .as_ref()
        .and_then(arr_f64);
    let pvi = geom
        .first_child_by_name("PolygonVertexIndex")
        .as_ref()
        .and_then(arr_i32);
    let (Some(positions), Some(pvi)) = (positions, pvi) else {
        return Vec::new();
    };

    // First texture UV layer (prefer the one named "TextureUV").
    let uv_layer = geom
        .children_by_name("LayerElementUV")
        .find(|l| child_str(l, "Name") == Some("TextureUV"))
        .or_else(|| geom.children_by_name("LayerElementUV").next());
    let (uv, uv_index, uv_indexed) = match uv_layer {
        Some(l) => (
            l.first_child_by_name("UV").as_ref().and_then(arr_f64),
            l.first_child_by_name("UVIndex").as_ref().and_then(arr_i32),
            child_str(&l, "ReferenceInformationType") == Some("IndexToDirect"),
        ),
        None => (None, None, false),
    };

    // Per-polygon material assignment.
    let mat_layer = geom.first_child_by_name("LayerElementMaterial");
    let mat_all_same =
        mat_layer.is_none_or(|l| child_str(&l, "MappingInformationType") == Some("AllSame"));
    let mat_per_poly = mat_layer.and_then(|l| {
        l.first_child_by_name("Materials")
            .as_ref()
            .and_then(arr_i32)
    });

    type Group = (HashMap<(i32, i32), u32>, Vec<VertexData>, Vec<u32>);
    let mut groups: HashMap<Option<usize>, Group> = HashMap::new();
    let mut corners: Vec<(i32, usize)> = Vec::new();
    // Reused across polygons alongside `corners`, so a millions-of-polygons
    // scene does not allocate a fresh index buffer per face.
    let mut corner_idx: Vec<u32> = Vec::new();
    let mut poly = 0usize;

    for (pv, &raw) in pvi.iter().enumerate() {
        let (cp, end) = decode_pvi(raw);
        corners.push((cp, pv));
        if !end {
            continue;
        }

        let local_mat = if mat_all_same {
            mat_per_poly.and_then(|m| m.first()).copied()
        } else {
            mat_per_poly.and_then(|m| m.get(poly)).copied()
        };
        let material = match local_mat {
            Some(li) if li >= 0 => local_mats
                .get(usize::saturating_from(li))
                .copied()
                .flatten(),
            _ => None,
        };

        let group = groups
            .entry(material)
            .or_insert_with(|| (HashMap::new(), Vec::new(), Vec::new()));
        for &(cp, pv) in &corners {
            let uv_key = if uv_indexed {
                uv_index.and_then(|ui| ui.get(pv)).copied().unwrap_or(0)
            } else {
                i32::saturating_from(pv)
            };
            let key = (cp, uv_key);
            let out = if let Some(&i) = group.0.get(&key) {
                i
            } else {
                let c = usize::saturating_from(cp) * 3;
                let pos = [
                    narrow_f32(positions.get(c).copied().unwrap_or(0.0)),
                    narrow_f32(positions.get(c + 1).copied().unwrap_or(0.0)),
                    narrow_f32(positions.get(c + 2).copied().unwrap_or(0.0)),
                ];
                let vd = VertexData {
                    pos,
                    color: NEUTRAL_COLOR,
                    uv: lookup_uv(uv, uv_indexed, uv_index, pv),
                    normal: None,
                };
                let i = u32::saturating_from(group.1.len());
                group.1.push(vd);
                group.0.insert(key, i);
                i
            };
            corner_idx.push(out);
        }
        // Fan triangulation.
        for k in 1..corner_idx.len().saturating_sub(1) {
            group.2.push(corner_idx[0]);
            group.2.push(corner_idx[k]);
            group.2.push(corner_idx[k + 1]);
        }

        corners.clear();
        corner_idx.clear();
        poly += 1;
    }

    // Deterministic primitive order: by material index, untextured group last.
    let mut out: Vec<(Option<usize>, Vec<VertexData>, Vec<u32>)> =
        groups.into_iter().map(|(m, (_, v, i))| (m, v, i)).collect();
    out.sort_by_key(|(m, _, _)| m.map_or(i64::MAX, i64::saturating_from));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::fbx::fixtures as fx;
    use crate::import::fbx::fixtures::assert_vec3_eq;
    use concinnity_engine::transform::mat4_transform_point;

    #[test]
    fn decode_pvi_marks_polygon_end() {
        assert_eq!(decode_pvi(5), (5, false));
        // ~5 == -6 marks the last vertex of a polygon and decodes back to 5.
        assert_eq!(decode_pvi(!5), (5, true));
        assert_eq!(decode_pvi(0), (0, false));
        assert_eq!(decode_pvi(!0), (0, true));
    }

    #[test]
    fn lookup_uv_flips_v() {
        let uv = [0.25f64, 0.75];
        // Direct mapping, pv 0 -> (0.25, 1 - 0.75).
        let out = lookup_uv(Some(&uv), false, None, 0);
        assert!((out[0] - 0.25).abs() < 1e-6);
        assert!((out[1] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn lookup_uv_indexed() {
        let uv = [0.0f64, 0.0, 0.5, 0.5];
        let idx = [1i32];
        // IndexToDirect: pv 0 -> uv[idx[0]=1] = (0.5, 0.5) -> v flipped to 0.5.
        let out = lookup_uv(Some(&uv), true, Some(&idx), 0);
        assert!((out[0] - 0.5).abs() < 1e-6);
        assert!((out[1] - 0.5).abs() < 1e-6);
    }

    // rot_x(90) sends +Y to +Z (column-major, right-handed).
    #[test]
    fn rot_x_90_maps_y_to_z() {
        let m = rot_x(90.0);
        // Column 1 is the image of the Y basis vector.
        assert!((m[1][1]).abs() < 1e-6);
        assert!((m[1][2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rot_y_90_maps_z_to_x() {
        assert_vec3_eq(
            mat4_transform_point(&rot_y(90.0), [0.0, 0.0, 1.0]),
            [1.0, 0.0, 0.0],
        );
    }

    #[test]
    fn rot_z_90_maps_x_to_y() {
        assert_vec3_eq(
            mat4_transform_point(&rot_z(90.0), [1.0, 0.0, 0.0]),
            [0.0, 1.0, 0.0],
        );
    }

    fn vert(pos: [f32; 3]) -> VertexData {
        VertexData {
            pos,
            color: NEUTRAL_COLOR,
            uv: [0.0, 0.0],
            normal: None,
        }
    }

    #[test]
    fn lookup_uv_defaults_to_zero_without_a_layer() {
        assert_eq!(lookup_uv(None, false, None, 3), [0.0, 0.0]);
    }

    #[test]
    fn lookup_uv_indexed_falls_back_to_the_first_entry_when_out_of_range() {
        let uv = [0.25f64, 0.75, 0.5, 0.5];
        let idx = [1i32];
        // pv 5 is past the index array: k falls back to 0 -> uv[0].
        let out = lookup_uv(Some(&uv), true, Some(&idx), 5);
        assert!((out[0] - 0.25).abs() < 1e-6);
        assert!((out[1] - 0.25).abs() < 1e-6);
    }

    // Attribute coercions

    #[test]
    fn attr_i64_accepts_both_integer_widths() {
        assert_eq!(attr_i64(&AttributeValue::I64(7)), Some(7));
        assert_eq!(attr_i64(&AttributeValue::I32(-3)), Some(-3));
        assert_eq!(attr_i64(&AttributeValue::F64(1.0)), None);
    }

    #[test]
    fn attr_f64_coerces_numeric_variants() {
        assert_eq!(attr_f64(&AttributeValue::F64(1.5)), Some(1.5));
        assert_eq!(attr_f64(&AttributeValue::F32(0.5)), Some(0.5));
        assert_eq!(attr_f64(&AttributeValue::I32(2)), Some(2.0));
        assert_eq!(attr_f64(&AttributeValue::I64(3)), Some(3.0));
        assert_eq!(attr_f64(&AttributeValue::Bool(true)), None);
    }

    #[test]
    fn attr_str_only_accepts_strings() {
        assert_eq!(attr_str(&AttributeValue::String("hi".into())), Some("hi"));
        assert_eq!(attr_str(&AttributeValue::I32(1)), None);
    }

    // Scene accessors

    fn one_primitive_scene() -> FbxScene {
        FbxScene {
            materials: Vec::new(),
            primitives: vec![FbxPrimitive {
                vertices: vec![vert([0.0, 0.0, 0.0]), vert([1.0, 0.0, 0.0])],
                indices: vec![0, 1, 0],
                material: None,
            }],
            nodes: Vec::new(),
        }
    }

    #[test]
    fn read_primitive_geometry_clones_out_of_the_scene() {
        let scene = one_primitive_scene();
        let (vertices, indices) = read_primitive_geometry(&scene, 0).expect("geometry");
        assert_eq!(vertices.len(), 2);
        assert_eq!(indices, vec![0, 1, 0]);
        let err = read_primitive_geometry(&scene, 9).unwrap_err();
        assert!(err.contains("primitive_index 9 out of range"), "got: {err}");
    }

    // parse_fbx error paths (a valid binary FBX fixture requires a writer we
    // do not link; the tree-walking import itself stays covered by the real
    // asset imports exercised in `cn add`).

    #[test]
    fn parse_fbx_reports_a_missing_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("missing.fbx");
        let err = parse_fbx(path.to_str().unwrap())
            .err()
            .expect("expected error");
        assert!(err.contains("could not open"), "got: {err}");
    }

    #[test]
    fn parse_fbx_rejects_non_fbx_content() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("junk.fbx");
        std::fs::write(&path, b"this is not an fbx file at all").expect("write junk");
        let err = parse_fbx(path.to_str().unwrap())
            .err()
            .expect("expected error");
        assert!(err.contains("not a valid FBX file"), "got: {err}");
    }

    // Node-tree accessors, read back off synthetic FBX documents.

    #[test]
    fn array_accessors_only_accept_their_own_element_type() {
        let tree = fx::tree(&[fx::node("Arrays")
            .child(fx::node("F64").arr_f64(vec![1.0, 2.0]))
            .child(fx::node("I32").arr_i32(vec![3, 4]))
            .child(fx::node("I64").arr_i64(vec![5, 6]))
            .child(fx::node("F32").arr_f32(vec![7.0, 8.0]))
            .child(fx::node("NoAttributes"))]);
        let arrays = tree.root().first_child_by_name("Arrays").expect("Arrays");
        let by = |name: &str| arrays.first_child_by_name(name).expect("child node");

        assert_eq!(arr_f64(&by("F64")), Some(&[1.0f64, 2.0][..]));
        assert_eq!(arr_i32(&by("I32")), Some(&[3i32, 4][..]));
        assert_eq!(arr_i64(&by("I64")), Some(&[5i64, 6][..]));
        assert_eq!(arr_f32(&by("F32")), Some(&[7.0f32, 8.0][..]));

        assert_eq!(arr_f64(&by("I32")), None);
        assert_eq!(arr_i32(&by("F64")), None);
        assert_eq!(arr_i64(&by("F32")), None);
        assert_eq!(arr_f32(&by("I64")), None);

        assert_eq!(arr_f64(&by("NoAttributes")), None);
        assert_eq!(arr_i32(&by("NoAttributes")), None);
        assert_eq!(arr_i64(&by("NoAttributes")), None);
        assert_eq!(arr_f32(&by("NoAttributes")), None);
    }

    #[test]
    fn child_str_reads_the_first_string_of_a_named_child() {
        let tree = fx::tree(&[fx::texture(1, "Tex", "textures/wall.png")]);
        let tex = tree.root().first_child_by_name("Texture").expect("Texture");
        assert_eq!(
            child_str(&tex, "RelativeFilename"),
            Some("textures/wall.png")
        );
        assert_eq!(child_str(&tex, "FileName"), None);
    }

    #[test]
    fn object_name_strips_the_class_suffix() {
        let tree = fx::tree(&[fx::model(77, "Cube", "Mesh"), fx::node("Model")]);
        let mut models = tree.root().children_by_name("Model");
        let named = models.next().expect("first Model");
        assert_eq!(object_name(&named), "Cube");
        // An attribute-less node has no name.
        let bare = models.next().expect("second Model");
        assert_eq!(object_name(&bare), "");
    }

    #[test]
    fn properties70_lookups_read_vectors_and_scalars() {
        let tree = fx::tree(&[fx::properties70(vec![
            fx::p_vec3("Lcl Translation", [1.0, 2.0, 3.0]),
            fx::p_scalar("RotationOrder", 4.0),
            fx::node("P").text("Truncated").text("Vector3D"),
            fx::p_scalar("OneValue", 1.0),
            fx::node("P")
                .text("TwoValues")
                .text("Vector3D")
                .text("Vector")
                .text("A")
                .float(1.0)
                .float(2.0),
        ])]);
        let p70 = tree
            .root()
            .first_child_by_name("Properties70")
            .expect("Properties70");
        assert_eq!(prop_vec3(&p70, "Lcl Translation"), Some([1.0, 2.0, 3.0]));
        assert_eq!(prop_scalar(&p70, "RotationOrder"), Some(4.0));
        assert_eq!(prop_vec3(&p70, "Missing"), None);
        assert_eq!(prop_scalar(&p70, "Missing"), None);
        // P entries short of their value attributes read as absent.
        assert_eq!(prop_vec3(&p70, "Truncated"), None);
        assert_eq!(prop_scalar(&p70, "Truncated"), None);
        assert_eq!(prop_vec3(&p70, "OneValue"), None);
        assert_eq!(prop_vec3(&p70, "TwoValues"), None);
    }

    #[test]
    fn rot_ordered_applies_the_axes_in_the_declared_order() {
        // Each order permutes 90 degrees about all three axes differently, so
        // the image of (1, 2, 3) identifies the composition uniquely.
        let r = [90.0, 90.0, 90.0];
        let cases: [(i32, [f32; 3]); 7] = [
            (0, [3.0, 2.0, -1.0]),
            (1, [2.0, 1.0, -3.0]),
            (2, [-2.0, 1.0, 3.0]),
            (3, [-1.0, 3.0, 2.0]),
            (4, [1.0, -3.0, 2.0]),
            (5, [3.0, -2.0, 1.0]),
            // SphericXYZ is unsupported and falls back to XYZ.
            (6, [3.0, 2.0, -1.0]),
        ];
        for (order, expected) in cases {
            let got = mat4_transform_point(&rot_ordered(r, order), [1.0, 2.0, 3.0]);
            assert_vec3_eq(got, expected);
        }
    }

    // Model transforms

    #[test]
    fn node_scene_local_scales_then_rotates_then_translates() {
        let tree = fx::tree(&[
            fx::model(1, "Joint", "LimbNode").child(fx::properties70(vec![
                fx::p_vec3("Lcl Translation", [0.0, 1.0, 0.0]),
                fx::p_vec3("Lcl Rotation", [0.0, 0.0, 90.0]),
                fx::p_vec3("Lcl Scaling", [2.0, 2.0, 2.0]),
            ])),
        ]);
        let model = tree.root().first_child_by_name("Model").expect("Model");
        // (1,0,0) scales to (2,0,0), rotates about Z to (0,2,0), translates up.
        assert_vec3_eq(
            mat4_transform_point(&node_scene_local(&model), [1.0, 0.0, 0.0]),
            [0.0, 3.0, 0.0],
        );
    }

    #[test]
    fn node_scene_local_applies_prerotation_before_the_local_rotation() {
        let tree = fx::tree(&[
            fx::model(1, "Joint", "LimbNode").child(fx::properties70(vec![
                fx::p_vec3("Lcl Rotation", [0.0, 0.0, 90.0]),
                fx::p_vec3("PreRotation", [90.0, 0.0, 0.0]),
            ])),
        ]);
        let model = tree.root().first_child_by_name("Model").expect("Model");
        // Rz90 takes +X to +Y, then the PreRotation Rx90 takes +Y to +Z.
        assert_vec3_eq(
            mat4_transform_point(&node_scene_local(&model), [1.0, 0.0, 0.0]),
            [0.0, 0.0, 1.0],
        );
    }

    #[test]
    fn node_scene_local_honors_the_rotation_order_property() {
        let tree = fx::tree(&[
            fx::model(1, "Joint", "LimbNode").child(fx::properties70(vec![
                fx::p_vec3("Lcl Rotation", [90.0, 0.0, 90.0]),
                fx::p_scalar("RotationOrder", 5.0),
            ])),
        ]);
        let model = tree.root().first_child_by_name("Model").expect("Model");
        // ZYX applies Z first: +X to +Y, then Rx90 to +Z. XYZ would end at +Y.
        assert_vec3_eq(
            mat4_transform_point(&node_scene_local(&model), [1.0, 0.0, 0.0]),
            [0.0, 0.0, 1.0],
        );
    }

    #[test]
    fn node_scene_local_without_properties_is_identity() {
        let tree = fx::tree(&[fx::model(1, "Bare", "Null")]);
        let model = tree.root().first_child_by_name("Model").expect("Model");
        assert_eq!(node_scene_local(&model), IDENTITY);
    }

    #[test]
    fn a_model_keeps_its_own_transform_apart_from_its_geometrys() {
        let tree = fx::tree(&[
            fx::model(1, "Mesh", "Mesh").child(fx::properties70(vec![
                fx::p_vec3("Lcl Translation", [1.0, 0.0, 0.0]),
                fx::p_vec3("Lcl Rotation", [0.0, 0.0, 90.0]),
                fx::p_vec3("Lcl Scaling", [-2.0, 2.0, 2.0]),
                fx::p_vec3("GeometricTranslation", [0.0, 0.0, 2.0]),
                fx::p_vec3("GeometricScaling", [2.0, 2.0, 2.0]),
            ])),
            fx::model(2, "Bare", "Null"),
            fx::model(3, "Zeroed", "Mesh").child(fx::properties70(vec![fx::p_vec3(
                "GeometricTranslation",
                [0.0; 3],
            )])),
        ]);
        let mut models = tree.root().children_by_name("Model");
        let model = models.next().expect("first Model");
        let local = local_transform(&model);
        assert_vec3_eq(local.scale, [-2.0, 2.0, 2.0]);
        // Scaled to (-2, 0, 0), turned about Z to (0, -2, 0), then moved.
        assert_vec3_eq(
            mat4_transform_point(&local.model_matrix(), [1.0, 0.0, 0.0]),
            [1.0, -2.0, 0.0],
        );
        let geometric = geometric_transform(&model).expect("an offset");
        assert_vec3_eq(
            mat4_transform_point(&geometric.model_matrix(), [1.0, 0.0, 0.0]),
            [2.0, 0.0, 2.0],
        );

        let bare = models.next().expect("second Model");
        assert_eq!(local_transform(&bare).model_matrix(), IDENTITY);
        assert!(geometric_transform(&bare).is_none());
        // An offset that moves nothing is none at all.
        assert!(geometric_transform(&models.next().expect("third Model")).is_none());
    }

    #[test]
    fn unit_scale_to_meters_reads_the_global_unit_factor() {
        let meters = fx::tree(&[fx::global_settings(100.0)]);
        assert!((unit_scale_to_meters(&meters.root()) - 1.0).abs() < 1e-6);
        let centimeters = fx::tree(&[fx::global_settings(1.0)]);
        assert!((unit_scale_to_meters(&centimeters.root()) - 0.01).abs() < 1e-6);
        // No GlobalSettings: FBX's native centimeter unit.
        let bare = fx::tree(&[fx::node("Objects")]);
        assert!((unit_scale_to_meters(&bare.root()) - 0.01).abs() < 1e-6);
    }

    #[test]
    fn resolve_texture_path_rebases_onto_the_fbx_directory() {
        let tree = fx::tree(&[
            fx::texture(1, "Backslashes", "textures\\wall.png"),
            fx::object("Texture", 2, "Absolute", "")
                .child(fx::node("FileName").text("/authors/machine/wall.png")),
            fx::object("Texture", 3, "RootOnly", "").child(fx::node("FileName").text("/")),
            fx::object("Texture", 4, "Unresolvable", ""),
        ]);
        let dir = Path::new("/scene");
        let mut texs = tree.root().children_by_name("Texture");
        let mut next = || resolve_texture_path(&texs.next().expect("Texture"), dir);

        assert_eq!(next().as_deref(), Some("/scene/textures/wall.png"));
        // An absolute author-machine path keeps only its file name.
        assert_eq!(next().as_deref(), Some("/scene/wall.png"));
        assert_eq!(next().as_deref(), Some("/"));
        assert_eq!(next(), None);
    }

    // parse_fbx

    #[test]
    fn parse_fbx_reports_a_file_without_an_objects_section() {
        let file = fx::write(&[fx::node("Definitions")]);
        let err = parse_fbx(file.path()).err().expect("no Objects section");
        assert!(err.contains("FBX has no Objects section"), "got: {err}");
    }

    #[test]
    fn parse_fbx_extracts_materials_props_and_per_material_primitives() {
        let mut doc = fx::doc();
        doc.objects = vec![
            fx::geometry(
                100,
                "quad",
                vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                vec![0, 1, -3, 0, 2, -4],
            )
            .child(fx::uv_layer(
                "TextureUV",
                vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
                None,
            ))
            .child(fx::material_layer("ByPolygon", vec![0, 1])),
            fx::model(200, "Cube", "Mesh").child(fx::properties70(vec![fx::p_vec3(
                "Lcl Translation",
                [5.0, 0.0, 0.0],
            )])),
            fx::material(300, "Red").child(fx::properties70(vec![
                fx::p_vec3("DiffuseColor", [1.0, 0.0, 0.0]),
                fx::p_vec3("EmissiveColor", [0.0, 0.5, 0.0]),
                fx::p_scalar("Opacity", 0.25),
            ])),
            fx::material(301, "Blue"),
            fx::texture(400, "Albedo", "textures/albedo.png"),
            fx::texture(401, "Normal", "textures/normal.png"),
            fx::texture(402, "Orm", "textures/orm.png"),
            fx::texture(403, "Emissive", "textures/emissive.png"),
        ];
        doc.connections = vec![
            fx::oo(100, 200),
            fx::oo(200, 0),
            fx::oo(300, 200),
            fx::oo(301, 200),
            fx::op(400, 300, "DiffuseColor"),
            fx::op(401, 300, "NormalMap"),
            fx::op(402, 300, "SpecularColor"),
            fx::op(403, 300, "EmissiveColor"),
            // An unrecognized texture slot is ignored.
            fx::op(401, 300, "AmbientColor"),
        ];
        let file = doc.write();
        let scene = parse_fbx(file.path()).expect("parse");

        assert_eq!(scene.materials.len(), 2);
        let red = &scene.materials[0];
        assert_eq!(red.name, "Red");
        assert_vec3_eq(red.diffuse, [1.0, 0.0, 0.0]);
        assert_vec3_eq(red.emissive_factor, [0.0, 0.5, 0.0]);
        assert!((red.opacity - 0.25).abs() < 1e-6);
        let dir = file.dir();
        assert_eq!(red.albedo, Some(fx::under(dir, "textures/albedo.png")));
        assert_eq!(red.normal, Some(fx::under(dir, "textures/normal.png")));
        assert_eq!(red.orm, Some(fx::under(dir, "textures/orm.png")));
        assert_eq!(red.emissive, Some(fx::under(dir, "textures/emissive.png")));

        let blue = &scene.materials[1];
        assert_eq!(blue.name, "Blue");
        assert_vec3_eq(blue.diffuse, [1.0, 1.0, 1.0]);
        assert_vec3_eq(blue.emissive_factor, [0.0, 0.0, 0.0]);
        assert!((blue.opacity - 1.0).abs() < 1e-6);
        assert_eq!(blue.albedo, None);

        assert_eq!(scene.nodes.len(), 1);
        let node = &scene.nodes[0];
        assert_eq!(node.name, "Cube");
        assert_vec3_eq(node.local.position, [5.0, 0.0, 0.0]);
        assert_vec3_eq(node.local.scale, [1.0, 1.0, 1.0]);
        assert_eq!(node.primitives, vec![0, 1]);

        // One primitive per material, ordered by material index.
        assert_eq!(scene.primitives.len(), 2);
        assert_eq!(scene.primitives[0].material, Some(0));
        assert_eq!(scene.primitives[1].material, Some(1));
        let first = &scene.primitives[0];
        assert_eq!(first.indices, vec![0, 1, 2]);
        assert_vec3_eq(first.vertices[0].pos, [0.0, 0.0, 0.0]);
        assert_vec3_eq(first.vertices[1].pos, [1.0, 0.0, 0.0]);
        assert_vec3_eq(first.vertices[2].pos, [1.0, 1.0, 0.0]);
        // V is flipped from FBX bottom-up to top-down.
        assert_eq!(first.vertices[0].uv, [0.0, 1.0]);
        assert_eq!(first.vertices[1].uv, [1.0, 1.0]);
        assert_eq!(first.vertices[2].uv, [1.0, 0.0]);
        assert_vec3_eq(first.vertices[0].color, NEUTRAL_COLOR);
    }

    // A single-triangle mesh whose polygons carry the given material layer.
    fn material_layer_scene(layer: Option<fx::Node>, pvi: Vec<i32>, materials: &[i64]) -> FbxScene {
        let mut geom = fx::geometry(
            100,
            "mesh",
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            pvi,
        );
        if let Some(layer) = layer {
            geom = geom.child(layer);
        }
        let mut doc = fx::doc();
        doc.objects = vec![geom, fx::model(200, "Mesh", "Mesh")];
        doc.connections = vec![fx::oo(100, 200), fx::oo(200, 0)];
        for id in materials {
            doc.objects.push(fx::material(*id, "M"));
            doc.connections.push(fx::oo(*id, 200));
        }
        let file = doc.write();
        parse_fbx(file.path()).expect("parse")
    }

    #[test]
    fn parse_fbx_applies_an_all_same_material_to_every_polygon() {
        let scene = material_layer_scene(
            Some(fx::material_layer("AllSame", vec![1])),
            vec![0, 1, -3, 0, 2, -4],
            &[300, 301],
        );
        assert_eq!(scene.primitives.len(), 1);
        assert_eq!(scene.primitives[0].material, Some(1));
        assert_eq!(scene.primitives[0].indices.len(), 6);
    }

    #[test]
    fn parse_fbx_leaves_geometry_without_a_material_layer_unassigned() {
        let scene = material_layer_scene(None, vec![0, 1, -3], &[300]);
        assert_eq!(scene.primitives.len(), 1);
        assert_eq!(scene.primitives[0].material, None);
    }

    #[test]
    fn parse_fbx_sorts_unresolved_material_groups_last() {
        // Polygon 0 is unassigned, 1 uses material 0, 2 indexes past the model's
        // material list; both unresolved polygons share the trailing group.
        let scene = material_layer_scene(
            Some(fx::material_layer("ByPolygon", vec![-1, 0, 5])),
            vec![0, 1, -3, 0, 2, -4, 1, 2, -4],
            &[300],
        );
        assert_eq!(scene.primitives.len(), 2);
        assert_eq!(scene.primitives[0].material, Some(0));
        assert_eq!(scene.primitives[0].vertices.len(), 3);
        assert_eq!(scene.primitives[1].material, None);
        assert_eq!(scene.primitives[1].vertices.len(), 6);
    }

    #[test]
    fn parse_fbx_triangulates_a_quad_as_a_fan() {
        let scene = material_layer_scene(None, vec![0, 1, 2, -4], &[]);
        assert_eq!(scene.primitives.len(), 1);
        assert_eq!(scene.primitives[0].vertices.len(), 4);
        assert_eq!(scene.primitives[0].indices, vec![0, 1, 2, 0, 2, 3]);
    }

    #[test]
    fn parse_fbx_drops_polygons_with_fewer_than_three_corners() {
        // Two corners produce no triangles, so the model has nothing to draw.
        let scene = material_layer_scene(None, vec![0, -2], &[]);
        assert!(scene.primitives.is_empty());
        assert!(scene.nodes[0].primitives.is_empty());
    }

    #[test]
    fn parse_fbx_skips_geometry_without_polygon_data() {
        let mut doc = fx::doc();
        doc.objects = vec![
            fx::object("Geometry", 100, "mesh", "Mesh")
                .child(fx::node("Vertices").arr_f64(vec![0.0, 0.0, 0.0])),
            fx::model(200, "Mesh", "Mesh"),
        ];
        doc.connections = vec![fx::oo(100, 200), fx::oo(200, 0)];
        let file = doc.write();
        let scene = parse_fbx(file.path()).expect("parse");
        assert!(scene.primitives.is_empty());
        assert!(scene.nodes[0].primitives.is_empty());
    }

    #[test]
    fn parse_fbx_prefers_the_texture_uv_layer_over_other_uv_sets() {
        let mut doc = fx::doc();
        doc.objects = vec![
            fx::geometry(
                100,
                "mesh",
                vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                vec![0, 1, -3],
            )
            .child(fx::uv_layer(
                "Lightmap",
                vec![0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
                None,
            ))
            .child(fx::uv_layer(
                "TextureUV",
                vec![0.25, 0.0, 0.25, 0.0, 0.25, 0.0],
                None,
            )),
            fx::model(200, "Mesh", "Mesh"),
        ];
        doc.connections = vec![fx::oo(100, 200), fx::oo(200, 0)];
        let file = doc.write();
        let scene = parse_fbx(file.path()).expect("parse");
        assert_eq!(scene.primitives[0].vertices[0].uv, [0.25, 1.0]);
    }

    #[test]
    fn parse_fbx_deduplicates_vertices_sharing_an_indexed_uv() {
        let mut doc = fx::doc();
        doc.objects = vec![
            fx::geometry(
                100,
                "quad",
                vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                vec![0, 1, -3, 0, 2, -4],
            )
            .child(fx::uv_layer(
                "TextureUV",
                vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
                Some(vec![0, 1, 2, 0, 2, 3]),
            )),
            fx::model(200, "Mesh", "Mesh"),
        ];
        doc.connections = vec![fx::oo(100, 200), fx::oo(200, 0)];
        let file = doc.write();
        let scene = parse_fbx(file.path()).expect("parse");
        // Six polygon-vertices collapse onto the four distinct (point, uv) pairs.
        assert_eq!(scene.primitives[0].vertices.len(), 4);
        assert_eq!(scene.primitives[0].indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(scene.primitives[0].vertices[3].uv, [0.0, 0.0]);
    }

    #[test]
    fn parse_fbx_derives_opacity_from_transparency_and_clamps_it() {
        let mut doc = fx::doc();
        doc.objects = vec![
            fx::material(300, "Glass").child(fx::properties70(vec![fx::p_scalar(
                "TransparencyFactor",
                0.25,
            )])),
            fx::material(301, "Overbright")
                .child(fx::properties70(vec![fx::p_scalar("Opacity", 2.0)])),
            fx::material(302, "Negative")
                .child(fx::properties70(vec![fx::p_scalar("Opacity", -1.0)])),
            // `Emissive` is the fallback spelling of `EmissiveColor`.
            fx::material(303, "Lamp").child(fx::properties70(vec![fx::p_vec3(
                "Emissive",
                [0.0, 0.0, 4.0],
            )])),
        ];
        let file = doc.write();
        let scene = parse_fbx(file.path()).expect("parse");
        assert!((scene.materials[0].opacity - 0.75).abs() < 1e-6);
        assert!((scene.materials[1].opacity - 1.0).abs() < 1e-6);
        assert!((scene.materials[2].opacity - 0.0).abs() < 1e-6);
        assert_vec3_eq(scene.materials[3].emissive_factor, [0.0, 0.0, 4.0]);
    }

    #[test]
    fn parse_fbx_scales_the_emissive_color_by_its_factor() {
        let mut doc = fx::doc();
        let glowing = |id, color, factor| {
            fx::material(id, "Mat").child(fx::properties70(vec![
                fx::p_vec3("EmissiveColor", color),
                fx::p_scalar("EmissiveFactor", factor),
            ]))
        };
        doc.objects = vec![
            // What Blender writes for a material that does not glow.
            glowing(300, [1.0, 1.0, 1.0], 0.0),
            glowing(301, [0.0, 1.0, 0.5], 4.0),
        ];
        let file = doc.write();
        let scene = parse_fbx(file.path()).expect("parse");
        assert_vec3_eq(scene.materials[0].emissive_factor, [0.0, 0.0, 0.0]);
        assert_vec3_eq(scene.materials[1].emissive_factor, [0.0, 4.0, 2.0]);
    }

    #[test]
    fn parse_fbx_skips_objects_without_an_id() {
        let mut doc = fx::doc();
        doc.objects = vec![
            fx::node("Material"),
            fx::node("Model"),
            fx::material(300, "Only"),
            // An object kind the static-scene import does not index.
            fx::object("Deformer", 400, "skin", "Skin"),
        ];
        let file = doc.write();
        let scene = parse_fbx(file.path()).expect("parse");
        assert_eq!(scene.materials.len(), 1);
        assert_eq!(scene.materials[0].name, "Only");
        assert!(scene.nodes.is_empty());
    }

    #[test]
    fn parse_fbx_ignores_malformed_and_unrelated_connections() {
        let mut doc = fx::doc();
        doc.objects = vec![
            fx::geometry(
                100,
                "mesh",
                vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                vec![0, 1, -3],
            )
            .child(fx::material_layer("AllSame", vec![0])),
            fx::model(200, "Mesh", "Mesh"),
            fx::material(300, "Red"),
        ];
        doc.connections = vec![
            fx::oo(100, 200),
            fx::oo(200, 0),
            fx::oo(300, 200),
            // A record without object ids.
            fx::node("C").text("OO"),
            // A property link whose child is a material, not a texture.
            fx::op(300, 200, "DiffuseColor"),
            // An unknown connection kind.
            fx::node("C").text("PP").int64(300).int64(200),
        ];
        let file = doc.write();
        let scene = parse_fbx(file.path()).expect("parse");
        assert_eq!(scene.nodes[0].primitives, [0]);
        assert_eq!(scene.primitives[0].material, Some(0));
        assert_eq!(scene.materials[0].albedo, None);
    }

    #[test]
    fn parse_fbx_without_connections_finds_no_geometry_for_its_models() {
        let mut doc = fx::doc();
        doc.objects = vec![
            fx::geometry(100, "mesh", vec![0.0; 9], vec![0, 1, -3]),
            fx::model(200, "Mesh", "Mesh"),
            fx::material(300, "Red"),
        ];
        let file = fx::write(&[fx::objects(doc.objects)]);
        let scene = parse_fbx(file.path()).expect("parse");
        assert_eq!(scene.materials.len(), 1);
        assert!(scene.nodes[0].primitives.is_empty());
        assert!(scene.primitives.is_empty());
    }

    // A bone is also linked to the cluster it drives, which is not its parent in
    // the hierarchy.
    #[test]
    fn parse_fbx_keeps_the_hierarchy_of_a_bone_bound_to_a_cluster() {
        let at = |id, name, class, t| {
            fx::model(id, name, class)
                .child(fx::properties70(vec![fx::p_vec3("Lcl Translation", t)]))
        };
        let file = fx::write(&[
            fx::objects(vec![
                fx::geometry(
                    1,
                    "g",
                    vec![0., 0., 0., 1., 0., 0., 0., 1., 0.],
                    vec![0, 1, -3],
                ),
                at(10, "Root", "LimbNode", [5.0, 0.0, 0.0]),
                at(11, "Hand", "LimbNode", [0.0, 2.0, 0.0]),
                at(12, "Sword", "Mesh", [0.0, 0.0, 1.0]),
                fx::cluster(20, "HandCluster", vec![], vec![]),
            ]),
            fx::connections(vec![
                fx::oo(1, 12),
                fx::oo(10, 0),
                fx::oo(11, 10),
                fx::oo(12, 11),
                fx::oo(11, 20),
            ]),
        ]);
        let scene = parse_fbx(file.path()).expect("parse");
        let parents: Vec<Option<usize>> = scene.nodes.iter().map(|n| n.parent).collect();
        assert_eq!(parents, [None, Some(0), Some(1)]);
    }

    #[test]
    fn parse_fbx_keeps_each_node_under_its_parent() {
        let mut doc = fx::doc();
        doc.objects = vec![
            fx::geometry(
                100,
                "mesh",
                vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                vec![0, 1, -3],
            ),
            fx::model(200, "Child", "Mesh").child(fx::properties70(vec![fx::p_vec3(
                "Lcl Translation",
                [1.0, 0.0, 0.0],
            )])),
            fx::model(210, "Parent", "Null").child(fx::properties70(vec![fx::p_vec3(
                "Lcl Translation",
                [0.0, 10.0, 0.0],
            )])),
        ];
        doc.connections = vec![
            fx::oo(100, 200),
            fx::oo(200, 210),
            fx::oo(210, 0),
            // A geometry connected to a non-model parent is not a mesh binding.
            fx::oo(100, 999),
        ];
        let file = doc.write();
        let scene = parse_fbx(file.path()).expect("parse");
        assert_eq!(scene.nodes.len(), 2);
        assert_eq!(scene.nodes[0].parent, Some(1));
        assert_vec3_eq(scene.nodes[0].local.position, [1.0, 0.0, 0.0]);
        assert_vec3_eq(scene.nodes[1].local.position, [0.0, 10.0, 0.0]);
    }
}
