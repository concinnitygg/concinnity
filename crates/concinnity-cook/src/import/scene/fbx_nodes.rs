// An FBX scene's nodes as a scene graph.

use super::bounds::{include_box, include_point};
use super::graph::{ModelPart, SceneGraph, SceneModel, SceneNode, walk};
use crate::import::fbx::{FbxNode, FbxScene};

// The graph of `scene`, with one model per node that has geometry. `parts_of`
// gives the parts a primitive draws as, none for a skinned one.
pub(super) fn scene_graph(
    scene: &FbxScene,
    parts_of: &dyn Fn(usize) -> Vec<ModelPart>,
) -> SceneGraph {
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); scene.nodes.len()];
    let mut roots: Vec<usize> = Vec::new();
    for (i, node) in scene.nodes.iter().enumerate() {
        node.parent.map_or(&mut roots, |p| &mut children[p]).push(i);
    }

    let mut graph = SceneGraph::default();
    // Each skinned node with its model.
    let mut skinned: Vec<(usize, usize)> = Vec::new();
    let Ok(()) = walk(
        roots,
        |&i| children[i].clone(),
        |&i, parent| {
            let node = &scene.nodes[i];
            let mut place = |name, parent, local| {
                graph.nodes.push(SceneNode {
                    name,
                    index: i,
                    parent,
                    local,
                    ..SceneNode::default()
                });
                graph.nodes.len() - 1
            };
            let placed = place(node.name.clone(), parent, node.local);
            if !node.primitives.is_empty() {
                // The offset moves the geometry but not the node's children, so
                // it takes a node of its own.
                let drawn = match node.geometric {
                    Some(offset) => place(geometry_name(node, i), Some(placed), offset),
                    None => placed,
                };
                let model = graph.models.len();
                graph.models.push(node_model(scene, node, parts_of));
                if node.skin_index.is_some() {
                    skinned.push((drawn, model));
                } else {
                    graph.nodes[drawn].model = Some(model);
                }
            }
            Ok::<_, std::convert::Infallible>(Some(placed))
        },
    );

    if !skinned.is_empty() {
        let worlds = graph.world_matrices();
        for (node, model) in skinned {
            if let Some(local) = graph.models[model].bounds {
                include_box(&mut graph.skinned_bounds, local, &worlds[node]);
            }
        }
    }
    graph
}

// The name of the node drawing the geometry of `node`, which is the `index`th.
fn geometry_name(node: &FbxNode, index: usize) -> String {
    if node.name.is_empty() {
        format!("node_{index}_geometry")
    } else {
        format!("{}_geometry", node.name)
    }
}

fn node_model(
    scene: &FbxScene,
    node: &FbxNode,
    parts_of: &dyn Fn(usize) -> Vec<ModelPart>,
) -> SceneModel {
    let mut model = SceneModel::default();
    for &primitive in &node.primitives {
        model.parts.extend(parts_of(primitive));
        for vertex in &scene.primitives[primitive].vertices {
            include_point(&mut model.bounds, vertex.pos);
        }
    }
    model
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::fbx::FbxPrimitive;
    use concinnity_engine::components::VertexData;
    use concinnity_engine::transform::Transform;

    fn at(position: [f32; 3]) -> Transform {
        Transform {
            position,
            ..Transform::default()
        }
    }

    fn node(name: &str, parent: Option<usize>, position: [f32; 3]) -> FbxNode {
        FbxNode {
            name: name.to_string(),
            parent,
            local: at(position),
            geometric: None,
            primitives: Vec::new(),
            skin_index: None,
        }
    }

    // `nodes` over one primitive spanning the unit cube's diagonal.
    fn graph(nodes: Vec<FbxNode>) -> SceneGraph {
        let vertex = |pos| VertexData {
            pos,
            color: [1.0; 3],
            uv: [0.0; 2],
            normal: None,
        };
        let scene = FbxScene {
            materials: Vec::new(),
            primitives: vec![FbxPrimitive {
                vertices: vec![vertex([0.0; 3]), vertex([1.0; 3])],
                indices: vec![0, 1, 0],
                material: None,
            }],
            nodes,
        };
        scene_graph(&scene, &|i| {
            vec![ModelPart {
                mesh: format!("mesh_{i}"),
                material: "mat".to_string(),
            }]
        })
    }

    #[test]
    fn a_child_declared_first_still_follows_its_parent() {
        let g = graph(vec![
            FbxNode {
                primitives: vec![0],
                ..node("Child", Some(1), [1.0, 0.0, 0.0])
            },
            node("Parent", None, [0.0, 10.0, 0.0]),
        ]);
        assert_eq!(g.nodes[0].name, "Parent");
        assert_eq!((g.nodes[1].parent, g.nodes[1].index), (Some(0), 0));
        assert_eq!(g.nodes[1].model, Some(0));
        assert_eq!(g.models[0].parts[0].mesh, "mesh_0");
        assert_eq!(g.models[0].bounds, Some(([0.0; 3], [1.0; 3])));
        assert_eq!(g.world_matrices()[1][3][..3], [1.0, 10.0, 0.0]);
    }

    #[test]
    fn a_geometric_offset_moves_the_geometry_and_not_the_children() {
        let g = graph(vec![
            FbxNode {
                geometric: Some(at([0.0, 5.0, 0.0])),
                primitives: vec![0],
                ..node("Body", None, [1.0, 0.0, 0.0])
            },
            node("Arm", Some(0), [0.0; 3]),
        ]);
        let worlds = g.world_matrices();
        let drawn = g.nodes.iter().position(|n| n.model.is_some()).unwrap();
        assert_eq!(g.nodes[drawn].name, "Body_geometry");
        assert_eq!(worlds[drawn][3][..3], [1.0, 5.0, 0.0]);
        let arm = g.nodes.iter().position(|n| n.name == "Arm").unwrap();
        assert_eq!(worlds[arm][3][..3], [1.0, 0.0, 0.0]);
    }

    #[test]
    fn an_unnamed_nodes_geometry_is_named_by_index() {
        assert_eq!(
            geometry_name(&node("", None, [0.0; 3]), 3),
            "node_3_geometry"
        );
    }

    #[test]
    fn skinned_geometry_only_bounds_the_scene() {
        let g = graph(vec![FbxNode {
            primitives: vec![0],
            skin_index: Some(0),
            ..node("Hero", None, [2.0, 0.0, 0.0])
        }]);
        assert!(g.nodes.iter().all(|n| n.model.is_none()));
        assert_eq!(g.skinned_bounds, Some(([2.0, 0.0, 0.0], [3.0, 1.0, 1.0])));
    }

    #[test]
    fn nodes_linked_in_a_ring_are_left_out() {
        let g = graph(vec![
            node("A", Some(1), [0.0; 3]),
            node("B", Some(0), [0.0; 3]),
            node("C", None, [0.0; 3]),
        ]);
        assert_eq!(g.nodes.len(), 1);
    }
}
