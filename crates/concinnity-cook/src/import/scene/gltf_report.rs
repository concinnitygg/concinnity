// What a glTF file uses that the import leaves out, one line per item, so
// nothing disappears without the author being told.

use concinnity_engine::gfx::render_types::MAX_JOINTS;
use gltf::accessor::Dimensions;
use gltf::camera::Projection;
use gltf::material::AlphaMode;
use gltf::texture::WrappingMode;
use gltf::{Document, Semantic};
use std::collections::HashSet;

use super::gltf_instances::{custom_attributes, is_instanced};
use super::gltf_material::{extra_uv_sets, imported_textures};
use super::graph::label;
use crate::import::glb::{
    ancestors, animated_nodes, draws_triangles, node_parents, skeleton_nodes,
};
use crate::import::gltf_source::IMPORTED_EXTENSIONS;

// Every dropped feature of `document`, in a stable order.
pub(super) fn dropped_features(document: &Document) -> Vec<String> {
    let mut out: Vec<String> = document
        .extensions_used()
        .filter(|e| !IMPORTED_EXTENSIONS.contains(e))
        .map(|e| format!("extension {e} is not imported"))
        .collect();
    materials(document, &mut out);
    meshes(document, &mut out);
    nodes(document, &mut out);
    skins(document, &mut out);
    out
}

fn materials(document: &Document, out: &mut Vec<String>) {
    for (i, mat) in document.materials().enumerate() {
        let who = label("material", mat.name(), i);
        if mat.alpha_mode() == AlphaMode::Blend {
            out.push(format!("{who} is alpha blended; it is imported opaque"));
        }
        if mat.occlusion_texture().is_some() {
            out.push(format!(
                "{who} has an occlusion texture, which is not imported"
            ));
        }
        if mat
            .normal_texture()
            .is_some_and(|n| (n.scale() - 1.0).abs() > 1.0e-3)
        {
            out.push(format!(
                "{who} scales its normal map; the scale is not imported"
            ));
        }
        if mat.alpha_mode() == AlphaMode::Mask
            && (mat.pbr_metallic_roughness().base_color_factor()[3] - 1.0).abs() > 1.0e-3
        {
            out.push(format!(
                "{who} scales its cutout alpha by its base color factor; \
                 the scale is not imported"
            ));
        }
        let repeats = |t: &gltf::Texture<'_>| {
            let sampler = t.sampler();
            sampler.wrap_s() == WrappingMode::Repeat && sampler.wrap_t() == WrappingMode::Repeat
        };
        if !imported_textures(&mat).all(|(t, _)| repeats(&t)) {
            out.push(format!(
                "{who} clamps or mirrors a texture at its edges; it is imported repeating"
            ));
        }
        let sets = extra_uv_sets(&mat);
        if !sets.is_empty() {
            out.push(format!(
                "{who} samples UV set(s) {sets:?}; only set 0 is imported, \
                 so those textures sample the wrong coordinates"
            ));
        }
    }
}

fn meshes(document: &Document, out: &mut Vec<String>) {
    for mesh in document.meshes() {
        let who = label("mesh", mesh.name(), mesh.index());
        for primitive in mesh.primitives() {
            if !draws_triangles(primitive.mode()) {
                out.push(format!(
                    "{who} primitive {} draws {:?}, which is not imported",
                    primitive.index(),
                    primitive.mode()
                ));
            }
            // Only a cutout reads it: opaque surfaces ignore alpha, and blended
            // ones are reported by their material.
            if primitive.material().alpha_mode() == AlphaMode::Mask
                && primitive
                    .get(&Semantic::Colors(0))
                    .is_some_and(|a| a.dimensions() == Dimensions::Vec4)
            {
                out.push(format!(
                    "{who} primitive {} has vertex color alpha, which its cutout ignores",
                    primitive.index()
                ));
            }
            if primitive.get(&Semantic::Joints(1)).is_some() {
                out.push(format!(
                    "{who} primitive {} binds vertices to more than four joints; \
                     only the first four are imported",
                    primitive.index()
                ));
            }
        }
    }
}

fn nodes(document: &Document, out: &mut Vec<String>) {
    let parents = node_parents(document);
    let animated = animated_nodes(document);
    for node in document.nodes() {
        let who = label("node", node.name(), node.index());
        let camera = node.camera();
        let camera = camera.as_ref().map(gltf::Camera::projection);
        if matches!(camera, Some(Projection::Orthographic(_))) {
            out.push(format!(
                "{who} has an orthographic camera, which is not imported"
            ));
        }
        instancing(&node, &who, out);
        let stands = node.mesh().is_some_and(|_| node.skin().is_none())
            || node.light().is_some()
            || matches!(camera, Some(Projection::Perspective(_)));
        if stands
            && (animated.contains(&node.index())
                || ancestors(&parents, node.index()).any(|n| animated.contains(&n)))
        {
            out.push(format!(
                "{who} is moved by an animation; it is imported standing still"
            ));
        }
        let Some(mesh) = node.mesh() else {
            continue;
        };
        if node.skin().is_some() {
            if mesh
                .primitives()
                .any(|p| draws_triangles(p.mode()) && p.get(&Semantic::Joints(0)).is_none())
            {
                out.push(format!(
                    "{who} has a skin, but parts of its mesh are not bound to it; \
                     those parts are not imported"
                ));
            }
            // A node's weights replace its mesh's.
            if node
                .weights()
                .or_else(|| mesh.weights())
                .is_some_and(|w| w.iter().any(|w| *w != 0.0))
            {
                out.push(format!(
                    "{who} starts with morph weights; it is imported with them at zero"
                ));
            }
            continue;
        }
        if mesh.primitives().any(|p| p.morph_targets().len() > 0) {
            out.push(format!(
                "{who} has morph targets but no skin; its mesh is imported without them"
            ));
        }
    }
}

fn instancing(node: &gltf::Node<'_>, who: &str, out: &mut Vec<String>) {
    if !is_instanced(node) {
        return;
    }
    if node.mesh().is_none() || node.skin().is_some() {
        out.push(format!(
            "{who} has instances of no mesh, or of a skinned one; they are not imported"
        ));
        return;
    }
    let custom = custom_attributes(node);
    if !custom.is_empty() {
        out.push(format!(
            "{who} gives its instances {}, which is not imported",
            custom.join(", ")
        ));
    }
}

fn skins(document: &Document, out: &mut Vec<String>) {
    let used: HashSet<usize> = document
        .nodes()
        .filter_map(|n| n.skin().map(|s| s.index()))
        .collect();
    for skin in document.skins().filter(|s| used.contains(&s.index())) {
        let count = skeleton_nodes(document, &skin).len();
        if count > MAX_JOINTS {
            out.push(format!(
                "{} imports as {count} joints; the engine poses at most {MAX_JOINTS}, \
                 so parts of the mesh will not follow the skeleton",
                label("skin", skin.name(), skin.index())
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::glb::test_fixtures::{Fixture, parse, skinned_glb, static_triangle_glb};

    fn dropped(json: &serde_json::Value) -> Vec<String> {
        dropped_features(&parse(json.to_string().as_bytes()).doc.document)
    }

    // The report of a container holding `fixture`'s accessors.
    fn dropped_with(fixture: Fixture, json: serde_json::Value) -> Vec<String> {
        dropped_features(&parse(&fixture.build(json)).doc.document)
    }

    #[test]
    fn a_file_that_imports_whole_reports_nothing() {
        for glb in [static_triangle_glb(), skinned_glb()] {
            let report = dropped_features(&parse(&glb).doc.document);
            assert!(report.is_empty(), "{report:?}");
        }
    }

    #[test]
    fn extensions_and_material_features_are_named() {
        let report = dropped(&serde_json::json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": ["KHR_materials_clearcoat"],
            "images": [{"uri": "a.png"}],
            "textures": [{"source": 0}],
            "materials": [
                {"name": "Leaf", "alphaMode": "BLEND"},
                {
                    "occlusionTexture": {"index": 0},
                    "normalTexture": {"index": 0, "scale": 0.5, "texCoord": 1}
                }
            ]
        }));
        assert_eq!(report.len(), 5, "{report:#?}");
        assert!(report[0].contains("KHR_materials_clearcoat"));
        assert!(report[1].starts_with("material 'Leaf' is alpha blended"));
        assert!(report[2].starts_with("material 1 has an occlusion texture"));
        assert!(report[3].contains("scales its normal map"));
        assert!(report[4].contains("UV set(s) [1]"));
    }

    #[test]
    fn node_and_mesh_features_are_named() {
        let mut f = Fixture::new();
        let pos = f.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let times = f.scalars(&[0.0, 0.5, 1.0]);
        let root = serde_json::json!({
            "asset": {"version": "2.0"},
            "cameras": [{"type": "orthographic", "orthographic": {
                "xmag": 1.0, "ymag": 1.0, "znear": 0.1, "zfar": 10.0
            }}],
            "meshes": [
                {"name": "Dots", "primitives": [{"attributes": {"POSITION": pos}, "mode": 0}]},
                {"primitives": [{"attributes": {"POSITION": pos}, "targets": [{"POSITION": pos}]}]}
            ],
            "nodes": [
                {"name": "Hinge", "children": [1]},
                {"name": "Door", "mesh": 1},
                {"name": "Eye", "camera": 0}
            ],
            "animations": [{
                "samplers": [{"input": times, "output": pos}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]
            }]
        });
        let report = dropped_with(f, root);
        assert_eq!(report.len(), 4, "{report:#?}");
        assert!(report[0].starts_with("mesh 'Dots' primitive 0 draws Points"));
        // The door itself has no channel; the hinge above it does.
        assert!(report[1].starts_with("node 'Door' is moved by an animation"));
        assert!(report[2].starts_with("node 'Door' has morph targets but no skin"));
        assert!(report[3].starts_with("node 'Eye' has an orthographic camera"));
    }

    #[test]
    fn moving_lights_and_cameras_are_named() {
        let mut f = Fixture::new();
        let moves = f.vec3(&[[0.0; 3], [1.0; 3]]);
        let times = f.scalars(&[0.0, 1.0]);
        let root = serde_json::json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": ["KHR_lights_punctual"],
            "extensions": {"KHR_lights_punctual": {"lights": [{"type": "point"}]}},
            "cameras": [{"type": "perspective", "perspective": {"yfov": 1.0, "znear": 0.1}}],
            "nodes": [
                {"children": [1, 2]},
                {"name": "Lamp", "extensions": {"KHR_lights_punctual": {"light": 0}}},
                {"name": "Eye", "camera": 0}
            ],
            "animations": [{
                "samplers": [{"input": times, "output": moves}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]
            }]
        });
        let report = dropped_with(f, root);
        assert_eq!(report.len(), 2, "{report:#?}");
        assert!(report[0].starts_with("node 'Lamp' is moved by an animation"));
        assert!(report[1].starts_with("node 'Eye' is moved by an animation"));
    }

    #[test]
    fn instancing_the_import_cannot_place_is_named() {
        let mut f = Fixture::new();
        let pos = f.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let ids = f.scalars(&[0.0, 1.0, 2.0]);
        let instanced = serde_json::json!({"EXT_mesh_gpu_instancing": {"attributes": {
            "TRANSLATION": pos, "_ID": ids
        }}});
        let root = serde_json::json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": ["EXT_mesh_gpu_instancing"],
            "meshes": [{"primitives": [{"attributes": {"POSITION": pos}}]}],
            "nodes": [
                {"name": "Trees", "mesh": 0, "extensions": instanced},
                {"name": "Bare", "extensions": instanced}
            ]
        });
        let report = dropped_with(f, root);
        assert_eq!(report.len(), 2, "{report:#?}");
        assert!(report[0].starts_with("node 'Trees' gives its instances _ID"));
        assert!(report[1].starts_with("node 'Bare' has instances of no mesh"));
    }

    #[test]
    fn cutout_alpha_sources_and_edge_modes_are_named() {
        let mut f = Fixture::new();
        let pos = f.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let color = f.vec4(&[[1.0, 1.0, 1.0, 0.5]; 3]);
        let attributes = serde_json::json!({"POSITION": pos, "COLOR_0": color});
        let root = serde_json::json!({
            "asset": {"version": "2.0"},
            "images": [{"uri": "a.png"}],
            "samplers": [{"wrapT": 33071}],
            "textures": [{"source": 0, "sampler": 0}],
            "materials": [
                {"name": "Leaf", "alphaMode": "MASK", "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 0.5],
                    "baseColorTexture": {"index": 0}
                }},
                {"pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 0.5]}}
            ],
            "meshes": [{"primitives": [
                {"attributes": attributes, "material": 0},
                {"attributes": attributes, "material": 1}
            ]}]
        });
        // The opaque material ignores alpha, so nothing of it is lost.
        let report = dropped_with(f, root);
        assert_eq!(report.len(), 3, "{report:#?}");
        assert!(report[0].starts_with("material 'Leaf' scales its cutout alpha"));
        assert!(report[1].starts_with("material 'Leaf' clamps or mirrors"));
        assert!(report[2].starts_with("mesh 0 primitive 0 has vertex color alpha"));
    }

    #[test]
    fn starting_morph_weights_are_named_for_the_node_that_has_them() {
        let mut f = Fixture::new();
        let pos = f.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let joints = f.accessor(&[0; 12], 5121, 3, "VEC4");
        let weights = f.vec4(&[[1.0, 0.0, 0.0, 0.0]; 3]);
        let root = serde_json::json!({
            "asset": {"version": "2.0"},
            "meshes": [{"weights": [0.5], "primitives": [{
                "attributes": {"POSITION": pos, "JOINTS_0": joints, "WEIGHTS_0": weights},
                "targets": [{"POSITION": pos}]
            }]}],
            "skins": [{"joints": [2]}],
            "nodes": [
                {"name": "Smile", "mesh": 0, "skin": 0},
                {"name": "Rest", "mesh": 0, "skin": 0, "weights": [0.0]},
                {"name": "j"}
            ]
        });
        let report = dropped_with(f, root);
        assert_eq!(report.len(), 1, "{report:#?}");
        assert!(report[0].starts_with("node 'Smile' starts with morph weights"));
    }

    #[test]
    fn a_skeleton_past_the_joint_limit_is_reported() {
        // The file names as many joints as fit; the unevenly scaled node above
        // the first becomes one more.
        let joints: Vec<usize> = (1..=MAX_JOINTS).collect();
        let mut nodes = vec![serde_json::json!({"mesh": 0, "skin": 0})];
        nodes.extend(joints.iter().map(|_| serde_json::json!({"name": "j"})));
        nodes.push(serde_json::json!({"children": [1], "scale": [1.0, 2.0, 1.0]}));
        let mut f = Fixture::new();
        let pos = f.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let root = serde_json::json!({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": pos}}]}],
            "skins": [{"name": "Rig", "joints": joints}],
            "nodes": nodes
        });
        let report = dropped_with(f, root);
        assert_eq!(report.len(), 2, "{report:#?}");
        assert!(report[0].contains("parts of its mesh are not bound"));
        assert!(report[1].starts_with(&format!("skin 'Rig' imports as {} joints", MAX_JOINTS + 1)));
    }
}
