// A glTF document's nodes as a scene graph.

use concinnity_core::math::quat_normalize;
use concinnity_engine::transform::{Transform, euler_yxz_from_quat};
use gltf::camera::Projection;
use gltf::khr_lights_punctual::Kind;
use std::collections::HashSet;

use super::gltf_instances::instances;
use super::graph::{LightKind, SceneCamera, SceneLight, SceneNode, label, transform_of, walk};
use crate::import::glb::{ancestors, node_parents};
use crate::import::gltf_source::{GltfDoc, KHR_NODE_VISIBILITY};

// The nodes of the document's default scene, or its first when it names none.
// `SceneNode::model` is the glTF mesh index.
pub(super) fn scene_nodes(doc: &GltfDoc) -> Result<Vec<SceneNode>, String> {
    let document = &doc.doc.document;
    let Some(scene) = document
        .default_scene()
        .or_else(|| document.scenes().next())
    else {
        return Ok(Vec::new());
    };
    let hidden = hidden_nodes(document);
    let mut out: Vec<SceneNode> = Vec::new();
    // A malformed file can link its nodes in a ring.
    let mut seen: HashSet<usize> = HashSet::new();
    walk(
        scene.nodes(),
        |node| node.children().collect::<Vec<_>>(),
        |node, parent| {
            if !seen.insert(node.index()) {
                return Ok(None);
            }
            let hidden = hidden.contains(&node.index());
            out.push(scene_node(doc, node, parent, hidden)?);
            Ok::<_, String>(Some(out.len() - 1))
        },
    )?;
    Ok(out)
}

// Nodes KHR_node_visibility hides, themselves or through a node above them.
pub(super) fn hidden_nodes(document: &gltf::Document) -> HashSet<usize> {
    let off: HashSet<usize> = document
        .nodes()
        .filter(|n| {
            n.extension_value(KHR_NODE_VISIBILITY)
                .and_then(|v| v.get("visible"))
                .and_then(serde_json::Value::as_bool)
                == Some(false)
        })
        .map(|n| n.index())
        .collect();
    if off.is_empty() {
        return off;
    }
    let parents = node_parents(document);
    document
        .nodes()
        .map(|n| n.index())
        .filter(|&n| off.contains(&n) || ancestors(&parents, n).any(|a| off.contains(&a)))
        .collect()
}

fn scene_node(
    doc: &GltfDoc,
    node: &gltf::Node<'_>,
    parent: Option<usize>,
    hidden: bool,
) -> Result<SceneNode, String> {
    // A skin's joints place its mesh, so it draws as a SkinnedMesh and never here.
    let mesh = node.mesh().filter(|_| node.skin().is_none());
    let instances = match mesh {
        Some(_) => instances(doc, node)
            .map_err(|e| format!("{}: {e}", label("node", node.name(), node.index())))?,
        None => None,
    };
    Ok(SceneNode {
        name: node.name().unwrap_or_default().to_string(),
        index: node.index(),
        parent,
        local: local_transform(node),
        hidden,
        model: mesh.map(|m| m.index()),
        instances,
        light: node.light().map(|l| scene_light(&l)),
        camera: node.camera().and_then(|c| scene_camera(&c)),
    })
}

fn local_transform(node: &gltf::Node<'_>) -> Transform {
    match node.transform() {
        gltf::scene::Transform::Matrix { matrix } => transform_of(&matrix),
        gltf::scene::Transform::Decomposed {
            translation,
            rotation,
            scale,
        } => Transform {
            position: translation,
            rotation_deg: euler_yxz_from_quat(quat_normalize(rotation)),
            scale,
        },
    }
}

fn scene_light(light: &gltf::khr_lights_punctual::Light<'_>) -> SceneLight {
    SceneLight {
        kind: match light.kind() {
            Kind::Directional => LightKind::Directional,
            Kind::Point => LightKind::Point,
            Kind::Spot {
                inner_cone_angle,
                outer_cone_angle,
            } => LightKind::Spot {
                inner: inner_cone_angle.to_degrees(),
                outer: outer_cone_angle.to_degrees(),
            },
        },
        color: light.color(),
        intensity: light.intensity(),
        range: light.range().filter(|r| *r > 0.0),
    }
}

// `None` for an orthographic camera, which the engine has no equivalent of.
fn scene_camera(camera: &gltf::Camera<'_>) -> Option<SceneCamera> {
    match camera.projection() {
        Projection::Perspective(p) => Some(SceneCamera {
            fov_y_degrees: p.yfov().to_degrees(),
            near: p.znear(),
            view_distance: p.zfar(),
        }),
        Projection::Orthographic(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::glb::test_fixtures::parse;

    fn nodes(json: &serde_json::Value) -> Vec<SceneNode> {
        scene_nodes(&parse(json.to_string().as_bytes())).expect("reads")
    }

    #[test]
    fn nodes_keep_their_order_parents_and_local_transforms() {
        let out = nodes(&serde_json::json!({
            "asset": {"version": "2.0"},
            "nodes": [
                {"name": "leaf", "scale": [1.0, -1.0, 1.0]},
                {"name": "root", "children": [2, 0], "translation": [1.0, 2.0, 3.0]},
                {"children": []},
                {"name": "elsewhere"}
            ],
            "scenes": [{"nodes": [1]}]
        }));
        let shape: Vec<(&str, usize, Option<usize>)> = out
            .iter()
            .map(|n| (n.name.as_str(), n.index, n.parent))
            .collect();
        assert_eq!(
            shape,
            [("root", 1, None), ("", 2, Some(0)), ("leaf", 0, Some(0))]
        );
        assert_eq!(out[0].local.position, [1.0, 2.0, 3.0]);
        assert_eq!(out[2].local.scale, [1.0, -1.0, 1.0]);
    }

    #[test]
    fn a_ring_of_nodes_ends() {
        let out = nodes(&serde_json::json!({
            "asset": {"version": "2.0"},
            "nodes": [{"children": [1]}, {"children": [0]}],
            "scenes": [{"nodes": [0]}]
        }));
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn a_matrix_is_split_into_its_parts() {
        let out = nodes(&serde_json::json!({
            "asset": {"version": "2.0"},
            "nodes": [{"matrix": [
                -2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 1.0
            ]}],
            "scenes": [{"nodes": [0]}]
        }));
        assert_eq!(out[0].local.position, [5.0, 0.0, 0.0]);
        assert_eq!(out[0].local.scale, [-2.0, 1.0, 1.0]);
    }

    #[test]
    fn hiding_a_node_hides_what_hangs_from_it() {
        let hide = serde_json::json!({KHR_NODE_VISIBILITY: {"visible": false}});
        let show = serde_json::json!({KHR_NODE_VISIBILITY: {"visible": true}});
        let out = nodes(&serde_json::json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": [KHR_NODE_VISIBILITY],
            "nodes": [
                {"children": [1], "extensions": hide},
                {"extensions": show},
                {"extensions": show},
                {}
            ],
            "scenes": [{"nodes": [0, 2, 3]}]
        }));
        let hidden: Vec<bool> = out.iter().map(|n| n.hidden).collect();
        assert_eq!(hidden, [true, true, false, false]);
    }

    #[test]
    fn lights_keep_their_units_and_defaults() {
        let out = nodes(&serde_json::json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": ["KHR_lights_punctual"],
            "extensions": {"KHR_lights_punctual": {"lights": [
                {"type": "directional", "intensity": 3.0, "color": [1.0, 0.5, 0.25]},
                {"type": "point", "range": 8.0},
                {"type": "spot", "spot": {"innerConeAngle": 0.0}, "intensity": 40.0}
            ]}},
            "nodes": [
                {"extensions": {"KHR_lights_punctual": {"light": 0}}},
                {"extensions": {"KHR_lights_punctual": {"light": 1}}},
                {"extensions": {"KHR_lights_punctual": {"light": 2}}}
            ],
            "scenes": [{"nodes": [0, 1, 2]}]
        }));
        let lights: Vec<SceneLight> = out.iter().filter_map(|n| n.light).collect();
        assert_eq!(
            lights[0],
            SceneLight {
                kind: LightKind::Directional,
                color: [1.0, 0.5, 0.25],
                intensity: 3.0,
                range: None
            }
        );
        assert_eq!(
            lights[1],
            SceneLight {
                kind: LightKind::Point,
                color: [1.0; 3],
                intensity: 1.0,
                range: Some(8.0)
            }
        );
        assert_eq!(lights[2].intensity, 40.0);
        let LightKind::Spot { inner, outer } = lights[2].kind else {
            panic!("expected a spot, got {:?}", lights[2].kind);
        };
        assert_eq!(inner, 0.0);
        assert!((outer - 45.0).abs() < 1.0e-3);
    }

    #[test]
    fn only_a_perspective_camera_is_read() {
        let out = nodes(&serde_json::json!({
            "asset": {"version": "2.0"},
            "cameras": [
                {"type": "perspective", "perspective": {"yfov": 1.0, "znear": 0.5, "zfar": 90.0}},
                {"type": "orthographic",
                 "orthographic": {"xmag": 1.0, "ymag": 1.0, "znear": 0.1, "zfar": 10.0}}
            ],
            "nodes": [{"camera": 0}, {"camera": 1}],
            "scenes": [{"nodes": [0, 1]}]
        }));
        let camera = out[0].camera.expect("perspective");
        assert!((camera.fov_y_degrees - 1.0_f32.to_degrees()).abs() < 1.0e-4);
        assert_eq!(camera.near, 0.5);
        assert_eq!(camera.view_distance, Some(90.0));
        assert!(out[1].camera.is_none());
    }
}
