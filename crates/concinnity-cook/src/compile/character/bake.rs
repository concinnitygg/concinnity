// Baking a CharacterShape into its target: the slider weights are applied to
// the vertices and the morph targets dropped, the bind pose is rewritten
// through the proportion layer (with the vertices re-skinned to it), the
// capsule follows, and the shape asset is consumed. The mesh that comes out
// is a plain SkinnedMesh with no shape work left for the runtime.

use std::collections::HashMap;

use concinnity_core::math::vec3;
use concinnity_engine::components::{
    CharacterCapsule, CharacterShape, MorphDelta, SkeletonJoint, SkinnedMesh, cook,
};
use concinnity_engine::simulation::animation::proportions::ProportionLayer;
use concinnity_engine::simulation::animation::skeleton::{Skeleton, blend_skin_matrices};
use concinnity_engine::transform::{Mat4, mat4_transform_direction, mat4_transform_point};

use crate::authoring::registry::RegisteredType;
use crate::authoring::world::WorldJsonlAsset;

// What a bake changed, for the build log.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BakeReport {
    pub targets_applied: usize,
    pub joints_changed: usize,
    pub capsule_scale: CapsuleScale,
}

// What a bake scaled its target's capsule by. Read off the pre-bake bind pose,
// which a stored payload no longer carries, so each bake's is recorded beside
// that payload and replayed with it.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct CapsuleScale {
    // Factor applied to the authored half-height.
    pub height: f32,
    // Factor applied to the authored radius.
    pub radius: f32,
}

// The payload cache's standing on one bake target. `replayed` is the capsule
// scalings a previous build recorded, one per bake in the order they ran,
// present exactly when this build replays that build's payload; `key` is where
// this build records its own.
pub(crate) struct TargetCache {
    pub key: String,
    pub replayed: Option<Vec<CapsuleScale>>,
}

// Record a target's capsule scalings beside its cached payload.
fn store_capsule_scales(payload_key: &str, scales: &[CapsuleScale]) {
    if let Ok(bytes) = postcard::to_allocvec(scales) {
        crate::cache::store(
            crate::cache::CacheEntryKind::Payload,
            &crate::cache::bake_key(payload_key),
            &bytes,
        );
    }
}

// The capsule scalings recorded beside `payload_key`, when the entry is present
// and readable.
pub(crate) fn load_capsule_scales(payload_key: &str) -> Option<Vec<CapsuleScale>> {
    let bytes = crate::cache::load(
        crate::cache::CacheEntryKind::Payload,
        &crate::cache::bake_key(payload_key),
    )?;
    postcard::from_bytes(&bytes).ok()
}

// Fold the weighted morph deltas into the vertices. A vertex without its own
// normal gets one from the finished triangles later.
fn apply_morphs(mesh: &mut SkinnedMesh, weights: &[f32]) {
    let n = mesh.vertices.len();
    for (t, w) in weights.iter().enumerate() {
        if *w == 0.0 {
            continue;
        }
        let Some(block) = mesh.morph_deltas.get(t * n..(t + 1) * n) else {
            break;
        };
        for (v, d) in mesh.vertices.iter_mut().zip(block) {
            vec3::add_assign(&mut v.pos, vec3::scale(d.position, *w));
            if let Some(normal) = &mut v.normal {
                vec3::add_assign(normal, vec3::scale(d.normal, *w));
            }
        }
    }
}

// The proportioned bind pose: every joint's new local pose and the skin
// matrices that carry a bind-pose vertex onto it.
struct ProportionedBind {
    joints: Vec<SkeletonJoint>,
    skin: Vec<Mat4>,
    height_ratio: f32,
    root_scale: f32,
    changed: usize,
}

fn proportioned_bind(joints: &[SkeletonJoint], shape: &CharacterShape) -> ProportionedBind {
    let skeleton = Skeleton::from_joint_defs(joints);
    let layer = ProportionLayer::resolve(&skeleton, &shape.proportions);
    let mut locals: Vec<Mat4> = skeleton.bind_locals().to_vec();
    layer.apply(&mut locals);
    let mut skin = Vec::new();
    skeleton.skinning_matrices_into(&locals, &mut skin);
    let changed = locals
        .iter()
        .zip(skeleton.bind_locals())
        .filter(|(local, bind)| local != bind)
        .count();
    let new_joints = if changed == 0 {
        joints.to_vec()
    } else {
        skeleton.rebind(joints, &locals)
    };
    ProportionedBind {
        joints: new_joints,
        skin,
        height_ratio: layer.height_ratio(&skeleton),
        root_scale: layer.root_scale(&skeleton),
        changed,
    }
}

// Flatten `shape` into `mesh` (whose `skeleton` rides `joints`), in place.
pub(crate) fn bake(
    shape: &CharacterShape,
    mesh: &mut SkinnedMesh,
    joints: &mut Vec<SkeletonJoint>,
) -> BakeReport {
    let resolved = shape.resolve_sliders(&mesh.morph_target_names);
    let targets_applied = resolved.weights.iter().filter(|w| **w != 0.0).count();
    apply_morphs(mesh, &resolved.weights);
    let bind = proportioned_bind(joints, shape);
    for v in &mut mesh.vertices {
        if bind.changed > 0
            && let Some(m) =
                blend_skin_matrices(&bind.skin, v.joints.map(|j| j as usize), v.weights)
        {
            v.pos = mat4_transform_point(&m, v.pos);
            v.normal = v.normal.map(|n| mat4_transform_direction(&m, n));
        }
        v.normal = v
            .normal
            .and_then(|n| vec3::try_normalize(n, vec3::MIN_DIRECTION_LEN));
    }
    mesh.morph_target_names = Vec::new();
    mesh.morph_deltas = Vec::<MorphDelta>::new();
    let capsule_scale = CapsuleScale {
        height: bind.height_ratio,
        radius: bind.root_scale,
    };
    if let Some(c) = &mut mesh.capsule {
        scale_capsule(c, capsule_scale);
    }
    *joints = bind.joints;
    BakeReport {
        targets_applied,
        joints_changed: bind.changed,
        capsule_scale,
    }
}

fn scale_capsule(capsule: &mut CharacterCapsule, scale: CapsuleScale) {
    capsule.half_height *= scale.height;
    capsule.radius *= scale.radius;
}

fn is_baking(a: &WorldJsonlAsset) -> bool {
    a.asset_type == RegisteredType::CharacterShape
        && a.args.get("bake").and_then(serde_json::Value::as_bool) == Some(true)
}

// The args of every baking shape that targets `mesh`, in world order, which
// their bakes depend on.
pub(crate) fn baking_shape_args<'a>(
    assets: &'a [WorldJsonlAsset],
    mesh: &str,
) -> Vec<&'a serde_json::Value> {
    assets
        .iter()
        .filter(|a| is_baking(a) && a.args.get("target").and_then(|v| v.as_str()) == Some(mesh))
        .map(|a| &a.args)
        .collect()
}

// Apply every `bake: true` CharacterShape to its target and drop the shape. A
// target served from cache only has its capsule rescaled, since its bind pose
// already carries the bake.
pub(crate) fn bake_shapes(
    assets: &mut Vec<WorldJsonlAsset>,
    cache: impl Fn(&str) -> Option<TargetCache>,
) -> std::io::Result<()> {
    let invalid = |msg: String| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);
    let baked: Vec<usize> = assets
        .iter()
        .enumerate()
        .filter(|(_, a)| is_baking(a))
        .map(|(i, _)| i)
        .collect();
    // Each target's capsule scalings so far, one per shape baked into it.
    let mut scales: HashMap<String, Vec<CapsuleScale>> = HashMap::new();
    for &i in baked.iter().rev() {
        let name = assets[i].id.clone();
        let shape = CharacterShape {
            sliders: serde_json::from_value(
                assets[i].args.get("sliders").cloned().unwrap_or_default(),
            )
            .unwrap_or_default(),
            proportions: serde_json::from_value(
                assets[i]
                    .args
                    .get("proportions")
                    .cloned()
                    .unwrap_or_default(),
            )
            .unwrap_or_default(),
            ..Default::default()
        };
        let target = assets[i]
            .args
            .get("target")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let Some(t) = assets.iter().position(|a| a.id == target) else {
            return Err(invalid(format!(
                "Asset '{name}': bake target '{target}' is not in the world"
            )));
        };
        let args = assets[t]
            .args
            .as_object_mut()
            .ok_or_else(|| invalid(format!("Asset '{target}': args is not a JSON object")))?;
        let cook::SkinnedMesh {
            mut mesh,
            skeleton: mut joints,
            ..
        } = crate::compile::geometry::skinned_mesh_args(&serde_json::Value::Object(args.clone()))
            .map_err(|e| invalid(format!("Asset '{target}': {e}")))?;
        let encode = |v: serde_json::Result<serde_json::Value>| {
            v.map_err(|e| {
                invalid(format!(
                    "Asset '{target}': failed to encode baked mesh: {e}"
                ))
            })
        };
        let applied = scales.entry(target.clone()).or_default();
        if mesh.vertices.is_empty() {
            let scale = cache(&target)
                .and_then(|c| c.replayed?.get(applied.len()).copied())
                .ok_or_else(|| {
                    invalid(format!(
                        "Asset '{name}': bake target '{target}' has no geometry to bake"
                    ))
                })?;
            applied.push(scale);
            if let Some(c) = &mut mesh.capsule {
                scale_capsule(c, scale);
                args.insert("capsule".into(), encode(serde_json::to_value(c))?);
            }
            tracing::info!("Asset '{name}': '{target}' is baked in its cached payload");
            assets.remove(i);
            continue;
        }
        let report = bake(&shape, &mut mesh, &mut joints);
        applied.push(report.capsule_scale);
        if let Some(entry) = cache(&target) {
            store_capsule_scales(&entry.key, applied);
        }
        args.insert(
            "vertices".into(),
            encode(serde_json::to_value(&mesh.vertices))?,
        );
        args.insert("skeleton".into(), encode(serde_json::to_value(&joints))?);
        args.remove("morph_target_names");
        args.remove("morph_deltas");
        if let Some(c) = &mesh.capsule {
            args.insert("capsule".into(), encode(serde_json::to_value(c))?);
        }
        tracing::info!(
            "Asset '{name}': baked into '{target}' ({} target(s), {} joint(s) changed)",
            report.targets_applied,
            report.joints_changed
        );
        assets.remove(i);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::components::{
        CharacterCapsule, JointProportion, ShapeSlider, SkinnedVertexData,
    };

    fn joint(name: &str, parent: i32, y: f32) -> SkeletonJoint {
        SkeletonJoint {
            name: name.into(),
            parent,
            translation: [0.0, y, 0.0],
            ..Default::default()
        }
    }

    fn vertex(pos: [f32; 3], joints: [u32; 4], weights: [f32; 4]) -> SkinnedVertexData {
        SkinnedVertexData {
            pos,
            color: [1.0; 3],
            uv: [0.0; 2],
            normal: None,
            joints,
            weights,
        }
    }

    // root at 0, mid at 1, tip at 2; three vertices on the chain.
    fn mesh() -> (SkinnedMesh, Vec<SkeletonJoint>) {
        let joints = vec![
            joint("root", -1, 0.0),
            joint("mid", 0, 1.0),
            joint("tip", 1, 1.0),
        ];
        let mesh = SkinnedMesh {
            vertices: vec![
                vertex([0.0, 0.0, 0.0], [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
                vertex([0.0, 1.5, 0.0], [1, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
                vertex([0.0, 2.0, 0.0], [1, 2, 0, 0], [0.5, 0.5, 0.0, 0.0]),
            ],
            indices: vec![0, 1, 2],
            morph_target_names: vec!["wide".into(), "lean+".into(), "lean-".into()],
            morph_deltas: (0..9)
                .map(|i| MorphDelta {
                    position: [
                        if i < 3 {
                            1.0
                        } else if i < 6 {
                            0.0
                        } else {
                            -1.0
                        },
                        0.0,
                        0.0,
                    ],
                    normal: [0.0; 3],
                })
                .collect(),
            capsule: Some(CharacterCapsule {
                half_height: 1.0,
                radius: 0.5,
            }),
            ..Default::default()
        };
        (mesh, joints)
    }

    #[test]
    fn sliders_fold_into_the_positions_and_targets_are_dropped() {
        let (mut mesh, mut joints) = mesh();
        let shape = CharacterShape {
            sliders: vec![
                ShapeSlider {
                    name: "wide".into(),
                    value: 0.5,
                },
                ShapeSlider {
                    name: "lean".into(),
                    value: -1.0,
                },
            ],
            ..Default::default()
        };
        let report = bake(&shape, &mut mesh, &mut joints);
        assert_eq!(
            report,
            BakeReport {
                targets_applied: 2,
                joints_changed: 0,
                capsule_scale: CapsuleScale {
                    height: 1.0,
                    radius: 1.0
                },
            }
        );
        // wide at 0.5 (+0.5 x) and lean- at 1.0 (-1 x).
        assert_eq!(mesh.vertices[0].pos, [-0.5, 0.0, 0.0]);
        assert!(mesh.morph_target_names.is_empty() && mesh.morph_deltas.is_empty());
        assert_eq!(joints.len(), 3);
        assert_eq!(mesh.capsule.unwrap().half_height, 1.0);
    }

    #[test]
    fn proportions_rewrite_the_bind_pose_and_reskin_the_vertices() {
        let (mut mesh, mut joints) = mesh();
        let shape = CharacterShape {
            proportions: vec![JointProportion {
                joint: "mid".into(),
                scale: 1.0,
                length: 0.5,
            }],
            ..Default::default()
        };
        let report = bake(&shape, &mut mesh, &mut joints);
        assert_eq!(report.joints_changed, 1, "only tip's local moves");
        assert!((joints[2].translation[1] - 1.5).abs() < 1e-5);
        assert_eq!(joints[1].translation[1], 1.0);
        // A vertex bound to mid stays; one half-bound to tip moves half the
        // offset; the capsule follows the height ratio (2.5 / 2).
        assert!((mesh.vertices[1].pos[1] - 1.5).abs() < 1e-5);
        assert!(
            (mesh.vertices[2].pos[1] - 2.25).abs() < 1e-5,
            "{:?}",
            mesh.vertices[2].pos
        );
        assert!((mesh.capsule.as_ref().unwrap().half_height - 1.25).abs() < 1e-5);
        assert_eq!(mesh.capsule.unwrap().radius, 0.5);
    }

    #[test]
    fn authored_normals_follow_the_morphs_and_the_proportions() {
        let (mut mesh, mut joints) = mesh();
        for v in &mut mesh.vertices[..2] {
            v.normal = Some([0.0, 0.0, 1.0]);
        }
        for d in &mut mesh.morph_deltas[..3] {
            d.normal = [2.0, 0.0, 0.0];
        }
        let shape = CharacterShape {
            sliders: vec![ShapeSlider {
                name: "wide".into(),
                value: 0.5,
            }],
            proportions: vec![JointProportion {
                joint: "root".into(),
                scale: 2.0,
                length: 0.0,
            }],
            ..Default::default()
        };
        bake(&shape, &mut mesh, &mut joints);
        // Half of the delta tilts the normal 45 degrees; the scale keeps it
        // unit length.
        let tilted = std::f32::consts::FRAC_1_SQRT_2;
        for v in &mesh.vertices[..2] {
            let n = v.normal.expect("stays authored");
            assert!(
                vec3::length(vec3::sub(n, [tilted, 0.0, tilted])) < 1e-5,
                "{n:?}"
            );
        }
        assert_eq!(mesh.vertices[2].normal, None);
    }

    #[test]
    fn a_root_scale_scales_the_capsule_radius() {
        let (mut mesh, mut joints) = mesh();
        let shape = CharacterShape {
            proportions: vec![JointProportion {
                joint: "root".into(),
                scale: 1.2,
                length: 0.0,
            }],
            ..Default::default()
        };
        bake(&shape, &mut mesh, &mut joints);
        assert!((joints[0].scale[0] - 1.2).abs() < 1e-5);
        assert!((mesh.capsule.as_ref().unwrap().radius - 0.6).abs() < 1e-5);
        assert!(
            (mesh.vertices[1].pos[1] - 1.8).abs() < 1e-5,
            "{:?}",
            mesh.vertices[1].pos
        );
    }

    #[test]
    fn the_pass_consumes_baked_shapes_and_rewrites_the_target_args() {
        let (mesh, joints) = mesh();
        let mut args = serde_json::to_value(&mesh).unwrap();
        args["skeleton"] = serde_json::to_value(&joints).unwrap();
        let mut assets = vec![
            WorldJsonlAsset {
                id: "body".into(),
                asset_type: RegisteredType::SkinnedMesh,
                args,
            },
            WorldJsonlAsset {
                id: "shape".into(),
                asset_type: RegisteredType::CharacterShape,
                args: serde_json::json!({"target": "body", "bake": true,
                    "sliders": [{"name": "wide", "value": 1.0}]}),
            },
            WorldJsonlAsset {
                id: "live".into(),
                asset_type: RegisteredType::CharacterShape,
                args: serde_json::json!({"target": "body"}),
            },
        ];
        bake_shapes(&mut assets, |_| None).expect("bake");
        assert_eq!(assets.len(), 2);
        assert!(assets.iter().all(|a| a.id != "shape"));
        let body = &assets[0].args;
        assert!(body.get("morph_deltas").is_none());
        assert_eq!(body["vertices"][0]["pos"][0], 1.0);
        assert_eq!(body["skeleton"].as_array().unwrap().len(), 3);
        let mut missing = vec![WorldJsonlAsset {
            id: "shape".into(),
            asset_type: RegisteredType::CharacterShape,
            args: serde_json::json!({"target": "ghost", "bake": true}),
        }];
        let err = bake_shapes(&mut missing, |_| None).unwrap_err();
        assert!(
            err.to_string().contains("'ghost' is not in the world"),
            "{err}"
        );
    }

    // The replay path has to land on the capsule the compile path produced.
    // Re-deriving it from the cached payload's skeleton would not: that bind
    // pose already carries the proportion layer, so applying the layer to it
    // compounds the scaling.
    #[test]
    fn a_replayed_target_lands_on_the_capsule_its_compile_produced() {
        let proportions = vec![JointProportion {
            joint: "mid".into(),
            scale: 1.0,
            length: 0.5,
        }];
        let (mut mesh, mut joints) = mesh();
        mesh.capsule = Some(CharacterCapsule {
            half_height: 1.0,
            radius: 0.5,
        });
        let report = bake(
            &CharacterShape {
                proportions: proportions.clone(),
                ..Default::default()
            },
            &mut mesh,
            &mut joints,
        );
        let compiled = mesh
            .capsule
            .clone()
            .expect("the compile path keeps a capsule");
        assert!((compiled.half_height - 1.25).abs() < 1e-5);

        let shape_args = serde_json::json!({"target": "body", "bake": true,
            "proportions": proportions});
        let mut assets = vec![
            WorldJsonlAsset {
                id: "body".into(),
                asset_type: RegisteredType::SkinnedMesh,
                args: serde_json::json!({"source": "hero.glb",
                    "capsule": {"half_height": 1.0, "radius": 0.5}}),
            },
            WorldJsonlAsset {
                id: "shape".into(),
                asset_type: RegisteredType::CharacterShape,
                args: shape_args.clone(),
            },
        ];
        assert_eq!(baking_shape_args(&assets, "body"), [&shape_args]);
        assert_eq!(baking_shape_args(&assets, "other").len(), 0);
        bake_shapes(&mut assets, |name| {
            (name == "body").then(|| TargetCache {
                key: "body-key".into(),
                replayed: Some(vec![report.capsule_scale]),
            })
        })
        .expect("bake");
        assert_eq!(assets.len(), 1);
        let body = &assets[0].args;
        assert!(
            body.get("vertices").is_none(),
            "the cached payload is left alone"
        );
        assert_eq!(body["capsule"], serde_json::to_value(&compiled).unwrap());
    }

    // Without a recorded scaling there is nothing to replay, so a target with
    // no inline geometry is an error rather than an unscaled capsule.
    #[test]
    fn a_target_with_neither_geometry_nor_a_recorded_scaling_errors() {
        let mut assets = vec![
            WorldJsonlAsset {
                id: "body".into(),
                asset_type: RegisteredType::SkinnedMesh,
                args: serde_json::json!({"source": "hero.glb"}),
            },
            WorldJsonlAsset {
                id: "shape".into(),
                asset_type: RegisteredType::CharacterShape,
                args: serde_json::json!({"target": "body", "bake": true}),
            },
        ];
        let err = bake_shapes(&mut assets, |_| None).unwrap_err();
        assert!(err.to_string().contains("no geometry to bake"), "{err}");
        let err = bake_shapes(&mut assets, |name| {
            (name == "body").then(|| TargetCache {
                key: "body-key".into(),
                replayed: None,
            })
        })
        .unwrap_err();
        assert!(err.to_string().contains("no geometry to bake"), "{err}");
    }
}
