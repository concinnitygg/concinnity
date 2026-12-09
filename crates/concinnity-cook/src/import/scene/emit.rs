// A scene graph's asset entries: the one place Models, Props, InstancedProps,
// lights and the camera are written, whatever format the graph was read from.

use concinnity_engine::gfx::render_types::MAX_DIRECTIONAL_LIGHTS;
use concinnity_engine::transform::{Mat4, Transform, mat4_mul};

use super::bounds::{Bounds, include_box};
use super::camera::{authored_camera, camera_name, framed_camera, is_rolled};
use super::graph::{
    LightKind, SceneGraph, SceneLight, SceneModel, SceneNode, is_skewed, transform_of,
};
use super::light::light_entry;
use super::names::UniqueNames;
use super::{ImportOptions, sanitize_name};
use crate::check::instanced_prop::MAX_INSTANCES_PER_CLUSTER;

// Append the entries of `graph` to `entries`, whose ids they stay clear of.
// Returns a line per thing in the graph the entries cannot express.
pub(super) fn emit(
    graph: &SceneGraph,
    opts: &ImportOptions,
    entries: &mut Vec<serde_json::Value>,
) -> Vec<String> {
    push_models(graph, &opts.name_prefix, entries);
    let mut names = UniqueNames::new(entries);
    names.reserve(camera_name(&opts.name_prefix));
    let mut emitter = Emitter {
        graph,
        prefix: &opts.name_prefix,
        worlds: graph.world_matrices(),
        names,
        entries,
        lost: Vec::new(),
    };
    emitter.props();
    emitter.instanced_props();
    let bounds = emitter.bounds();
    emitter.lights(bounds, opts.light_intensity_scale);
    if opts.emit_camera {
        emitter.camera(bounds);
    }
    emitter.lost
}

fn model_name(prefix: &str, index: usize) -> String {
    format!("{prefix}_model_{index}")
}

// A Model per model of the graph that has parts.
fn push_models(graph: &SceneGraph, prefix: &str, entries: &mut Vec<serde_json::Value>) {
    for (index, model) in graph.models.iter().enumerate() {
        if model.parts.is_empty() {
            continue;
        }
        let meshes: Vec<serde_json::Value> = model
            .parts
            .iter()
            .map(|p| serde_json::json!({ "mesh": p.mesh, "material": p.material }))
            .collect();
        entries.push(serde_json::json!({
            "type": "Model",
            "args": { "$id": model_name(prefix, index), "meshes": meshes }
        }));
    }
}

struct Emitter<'a> {
    graph: &'a SceneGraph,
    prefix: &'a str,
    // World matrix of each node.
    worlds: Vec<Mat4>,
    names: UniqueNames,
    entries: &'a mut Vec<serde_json::Value>,
    lost: Vec<String>,
}

impl<'a> Emitter<'a> {
    // A Prop per node that draws a model, and per node above one, so that moving
    // a node still moves what hangs from it.
    fn props(&mut self) {
        let mut needed: Vec<bool> = self
            .graph
            .nodes
            .iter()
            .map(|n| self.drawn_model(n).is_some() && n.instances.is_none())
            .collect();
        for (i, node) in self.graph.nodes.iter().enumerate().rev() {
            if let (true, Some(parent)) = (needed[i], node.parent) {
                needed[parent] = true;
            }
        }

        let mut ids: Vec<Option<String>> = vec![None; self.graph.nodes.len()];
        for (i, node) in self.graph.nodes.iter().enumerate() {
            if !needed[i] {
                continue;
            }
            let id = self.names.claim(self.base_name(node));
            let mut args = transform_args(&node.local);
            args["$id"] = id.clone().into();
            if let (Some((index, _)), None) = (self.drawn_model(node), &node.instances) {
                args["model"] = model_name(self.prefix, index).into();
            }
            if let Some(parent) = node.parent.and_then(|p| ids[p].as_ref()) {
                args["parent"] = parent.clone().into();
            }
            self.entries
                .push(serde_json::json!({ "type": "Prop", "args": args }));
            ids[i] = Some(id);
        }
    }

    // InstancedProps for each node that repeats its model: one per part, or
    // several where a part repeats more often than one can hold.
    fn instanced_props(&mut self) {
        for (node, world) in self.graph.nodes.iter().zip(&self.worlds) {
            let (Some((_, model)), Some(instances)) = (self.drawn_model(node), &node.instances)
            else {
                continue;
            };
            let placed: Vec<Mat4> = instances
                .iter()
                .map(|t| mat4_mul(*world, t.model_matrix()))
                .collect();
            if placed.iter().any(is_skewed) {
                self.lost.push(format!(
                    "{} has instances skewed by the scale above them; \
                     they are imported without the skew",
                    node.label()
                ));
            }
            let placed: Vec<serde_json::Value> = placed
                .iter()
                .map(|m| transform_args(&transform_of(m)))
                .collect();
            let name = format!("{}_instances", self.base_name(node));
            for part in &model.parts {
                for chunk in placed.chunks(MAX_INSTANCES_PER_CLUSTER) {
                    self.entries.push(serde_json::json!({
                        "type": "InstancedProp",
                        "args": {
                            "$id": self.names.claim(name.clone()),
                            "mesh": part.mesh,
                            "material": part.material,
                            "instances": chunk,
                        }
                    }));
                }
            }
        }
    }

    fn lights(&mut self, bounds: Option<Bounds>, intensity_scale: f32) {
        let mut directional = 0;
        for (node, world) in self.graph.nodes.iter().zip(&self.worlds) {
            let Some(light) = node.light.filter(|_| !node.hidden) else {
                continue;
            };
            if light.kind == LightKind::Directional {
                directional += 1;
            }
            if light.kind == LightKind::Directional && directional > MAX_DIRECTIONAL_LIGHTS {
                self.lost.push(format!(
                    "{} has a directional light past the {MAX_DIRECTIONAL_LIGHTS} \
                     a world can have; it is not imported",
                    node.label()
                ));
                continue;
            }
            let id = self.names.claim(format!("{}_light", self.base_name(node)));
            let scaled = SceneLight {
                intensity: light.intensity * intensity_scale,
                ..light
            };
            self.entries.push(light_entry(&id, &scaled, world, bounds));
        }
    }

    // The first camera of the graph, or one framed to the scene when it has none.
    fn camera(&mut self, bounds: Option<Bounds>) {
        let mut authored = self
            .graph
            .nodes
            .iter()
            .zip(&self.worlds)
            .filter_map(|(node, world)| Some((node, node.camera?, world)));
        let Some((node, camera, world)) = authored.next() else {
            self.entries.extend(framed_camera(self.prefix, bounds));
            return;
        };
        self.entries
            .push(authored_camera(self.prefix, &camera, world, bounds));
        if is_rolled(world) {
            self.lost.push(format!(
                "{} has a camera tilted to one side; it is imported level",
                node.label()
            ));
        }
        self.lost.extend(authored.map(|(extra, _, _)| {
            format!(
                "{} has a camera, but only the scene's first is imported",
                extra.label()
            )
        }));
    }

    // World-space bounds of everything the scene draws.
    fn bounds(&self) -> Option<Bounds> {
        let mut bounds = self.graph.skinned_bounds;
        for (node, world) in self.graph.nodes.iter().zip(&self.worlds) {
            let Some(local) = self.drawn_model(node).and_then(|(_, m)| m.bounds) else {
                continue;
            };
            match &node.instances {
                None => include_box(&mut bounds, local, world),
                Some(instances) => {
                    for t in instances {
                        include_box(&mut bounds, local, &mat4_mul(*world, t.model_matrix()));
                    }
                }
            }
        }
        bounds
    }

    // The model `node` shows, with its index.
    fn drawn_model(&self, node: &SceneNode) -> Option<(usize, &'a SceneModel)> {
        let index = node.model.filter(|_| !node.hidden)?;
        let model = self.graph.models.get(index)?;
        (!model.parts.is_empty()).then_some((index, model))
    }

    // What the ids of `node`'s entries start with.
    fn base_name(&self, node: &SceneNode) -> String {
        if node.name.is_empty() {
            format!("{}_node_{}", self.prefix, node.index)
        } else {
            format!("{}_{}", self.prefix, sanitize_name(&node.name))
        }
    }
}

fn transform_args(t: &Transform) -> serde_json::Value {
    serde_json::json!({
        "position": t.position,
        "rotation_deg": t.rotation_deg,
        "scale": t.scale,
    })
}

#[cfg(test)]
mod tests {
    use super::super::graph::{ModelPart, SceneCamera, SceneLight};
    use super::*;

    fn at(position: [f32; 3]) -> Transform {
        Transform {
            position,
            ..Transform::default()
        }
    }

    fn node(name: &str, parent: Option<usize>) -> SceneNode {
        SceneNode {
            name: name.to_string(),
            parent,
            ..SceneNode::default()
        }
    }

    // A graph of `nodes` over one model of `parts` unit cubes.
    fn graph(nodes: Vec<SceneNode>, parts: usize) -> SceneGraph {
        let parts = (0..parts)
            .map(|i| ModelPart {
                mesh: format!("mesh_{i}"),
                material: "mat".to_string(),
            })
            .collect();
        SceneGraph {
            nodes,
            models: vec![SceneModel {
                parts,
                bounds: Some(([0.0; 3], [1.0; 3])),
            }],
            ..SceneGraph::default()
        }
    }

    fn run(graph: &SceneGraph) -> (Vec<serde_json::Value>, Vec<String>) {
        run_scaled(graph, 1.0)
    }

    fn run_scaled(
        graph: &SceneGraph,
        light_intensity_scale: f32,
    ) -> (Vec<serde_json::Value>, Vec<String>) {
        let opts = ImportOptions {
            name_prefix: "s".to_string(),
            light_intensity_scale,
            ..ImportOptions::default()
        };
        let mut entries = Vec::new();
        let lost = emit(graph, &opts, &mut entries);
        (entries, lost)
    }

    fn of_type<'a>(entries: &'a [serde_json::Value], ty: &str) -> Vec<&'a serde_json::Value> {
        entries
            .iter()
            .filter(|e| e["type"] == ty)
            .map(|e| &e["args"])
            .collect()
    }

    fn light(kind: LightKind) -> SceneLight {
        SceneLight {
            kind,
            color: [1.0; 3],
            intensity: 1.0,
            range: None,
        }
    }

    const LENS: SceneCamera = SceneCamera {
        fov_y_degrees: 50.0,
        near: 0.1,
        view_distance: None,
    };

    #[test]
    fn a_node_above_geometry_becomes_the_prop_its_children_hang_from() {
        let (entries, lost) = run(&graph(
            vec![
                SceneNode {
                    local: at([0.0, 10.0, 0.0]),
                    ..node("Hinge", None)
                },
                SceneNode {
                    local: at([1.0, 0.0, 0.0]),
                    model: Some(0),
                    ..node("Door", Some(0))
                },
                node("Empty", Some(0)),
            ],
            1,
        ));
        let props = of_type(&entries, "Prop");
        assert_eq!(props.len(), 2, "nothing hangs from the empty node");
        assert_eq!(props[0]["$id"], "s_hinge");
        assert!(props[0].get("model").is_none());
        assert!(props[0].get("parent").is_none());
        assert_eq!(props[1]["parent"], "s_hinge");
        assert_eq!(props[1]["model"], "s_model_0");
        assert_eq!(props[1]["position"], serde_json::json!([1.0, 0.0, 0.0]));
        assert!(lost.is_empty(), "{lost:?}");
    }

    #[test]
    fn a_child_names_the_parent_that_was_renumbered() {
        let twin = |parent| SceneNode {
            model: Some(0),
            ..node("Box", parent)
        };
        let (entries, _) = run(&graph(vec![twin(None), twin(None), twin(Some(1))], 1));
        let props = of_type(&entries, "Prop");
        assert_eq!(props[2]["$id"], "s_box_3");
        assert_eq!(props[2]["parent"], "s_box_2");
    }

    #[test]
    fn a_hidden_node_shows_neither_geometry_nor_light_but_keeps_its_camera() {
        let (entries, _) = run(&graph(
            vec![SceneNode {
                hidden: true,
                model: Some(0),
                light: Some(light(LightKind::Point)),
                camera: Some(LENS),
                ..node("Ghost", None)
            }],
            1,
        ));
        assert!(of_type(&entries, "Prop").is_empty());
        assert!(of_type(&entries, "PointLight").is_empty());
        assert_eq!(of_type(&entries, "Camera3D")[0]["fov_y_degrees"], 50.0);
    }

    #[test]
    fn instances_are_placed_in_the_world_once_per_part() {
        let (entries, lost) = run(&graph(
            vec![SceneNode {
                local: at([10.0, 0.0, 0.0]),
                model: Some(0),
                instances: Some(vec![at([1.0, 0.0, 0.0]), at([2.0, 0.0, 0.0])]),
                ..node("Trees", None)
            }],
            2,
        ));
        assert!(
            of_type(&entries, "Prop").is_empty(),
            "drawn by its instances only"
        );
        let sets = of_type(&entries, "InstancedProp");
        assert_eq!(sets.len(), 2);
        assert_eq!(sets[0]["$id"], "s_trees_instances");
        assert_eq!(sets[1]["$id"], "s_trees_instances_2");
        assert_eq!(sets[1]["mesh"], "mesh_1");
        let x = |i: usize| sets[0]["instances"][i]["position"][0].as_f64().unwrap();
        assert_eq!((x(0), x(1)), (11.0, 12.0));
        assert!(lost.is_empty(), "{lost:?}");
    }

    #[test]
    fn a_set_past_the_instance_limit_is_split() {
        let count = MAX_INSTANCES_PER_CLUSTER + 1;
        let (entries, _) = run(&graph(
            vec![SceneNode {
                model: Some(0),
                instances: Some(vec![Transform::default(); count]),
                ..node("Grass", None)
            }],
            1,
        ));
        let lens: Vec<usize> = of_type(&entries, "InstancedProp")
            .iter()
            .map(|a| a["instances"].as_array().unwrap().len())
            .collect();
        assert_eq!(lens, [MAX_INSTANCES_PER_CLUSTER, 1]);
    }

    #[test]
    fn skewed_instances_are_reported() {
        let turned = Transform {
            rotation_deg: [0.0, 0.0, 45.0],
            ..Transform::default()
        };
        let (_, lost) = run(&graph(
            vec![SceneNode {
                local: Transform {
                    scale: [1.0, 3.0, 1.0],
                    ..Transform::default()
                },
                model: Some(0),
                instances: Some(vec![turned]),
                ..node("Reeds", None)
            }],
            1,
        ));
        assert_eq!(lost.len(), 1);
        assert!(lost[0].starts_with("node 'Reeds' has instances skewed"));
    }

    #[test]
    fn a_light_stands_where_the_nodes_above_put_it_without_a_prop() {
        let (entries, _) = run(&graph(
            vec![
                SceneNode {
                    local: at([0.0, 3.0, 0.0]),
                    ..node("Post", None)
                },
                SceneNode {
                    local: at([1.0, 0.0, 0.0]),
                    light: Some(light(LightKind::Point)),
                    ..node("Bulb", Some(0))
                },
            ],
            1,
        ));
        assert!(of_type(&entries, "Prop").is_empty());
        let bulb = of_type(&entries, "PointLight")[0];
        assert_eq!(bulb["$id"], "s_bulb_light");
        assert_eq!(bulb["position"], serde_json::json!([1.0, 3.0, 0.0]));
    }

    #[test]
    fn the_intensity_scale_reaches_every_kind_of_light_and_its_derived_range() {
        let spot = LightKind::Spot {
            inner: 10.0,
            outer: 30.0,
        };
        let nodes = [LightKind::Directional, LightKind::Point, spot]
            .into_iter()
            .map(|kind| SceneNode {
                light: Some(light(kind)),
                ..node("Lamp", None)
            })
            .collect();
        let (entries, _) = run_scaled(&graph(nodes, 0), 0.25);
        for ty in ["DirectionalLight", "PointLight", "SpotLight"] {
            assert_eq!(of_type(&entries, ty)[0]["intensity"], 0.25, "{ty}");
        }
        // A quarter of one candela fades to 0.01 lux at 5 m.
        for ty in ["PointLight", "SpotLight"] {
            let range = of_type(&entries, ty)[0]["range"].as_f64().unwrap();
            assert!((range - 5.0).abs() < 1.0e-4, "{ty}: {range}");
        }
    }

    #[test]
    fn directional_lights_past_the_limit_are_reported() {
        let suns = (0..=MAX_DIRECTIONAL_LIGHTS)
            .map(|index| SceneNode {
                index,
                light: Some(light(LightKind::Directional)),
                ..node("", None)
            })
            .collect();
        let (entries, lost) = run(&graph(suns, 0));
        assert_eq!(
            of_type(&entries, "DirectionalLight").len(),
            MAX_DIRECTIONAL_LIGHTS
        );
        assert_eq!(lost.len(), 1);
        assert!(lost[0].starts_with("node 4 has a directional light past"));
    }

    #[test]
    fn the_first_camera_wins_and_what_it_loses_is_reported() {
        let (entries, lost) = run(&graph(
            vec![
                SceneNode {
                    local: Transform {
                        rotation_deg: [0.0, 0.0, 30.0],
                        ..Transform::default()
                    },
                    camera: Some(LENS),
                    ..node("Main", None)
                },
                SceneNode {
                    camera: Some(LENS),
                    ..node("Spare", None)
                },
            ],
            1,
        ));
        assert_eq!(of_type(&entries, "Camera3D").len(), 1);
        assert_eq!(lost.len(), 2, "{lost:?}");
        assert!(lost[0].starts_with("node 'Main' has a camera tilted"));
        assert!(lost[1].starts_with("node 'Spare' has a camera, but only"));
    }

    #[test]
    fn the_framed_camera_covers_props_instances_and_skinned_geometry() {
        let mut g = graph(
            vec![
                SceneNode {
                    model: Some(0),
                    ..node("Box", None)
                },
                SceneNode {
                    model: Some(0),
                    instances: Some(vec![at([5.0, 0.0, 0.0])]),
                    ..node("Row", None)
                },
            ],
            1,
        );
        g.skinned_bounds = Some(([-4.0, 0.0, 0.0], [0.0; 3]));
        let (entries, _) = run(&g);
        let framed = framed_camera("s", Some(([-4.0, 0.0, 0.0], [6.0, 1.0, 1.0]))).unwrap();
        assert_eq!(of_type(&entries, "Camera3D"), [&framed["args"]]);
    }
}
