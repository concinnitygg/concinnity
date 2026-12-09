// The transforms EXT_mesh_gpu_instancing repeats a node's mesh at.

use concinnity_core::math::quat_normalize;
use concinnity_engine::transform::{Transform, euler_yxz_from_quat};
use gltf::Accessor;
use gltf::accessor::{DataType, Dimensions, Item, Iter};

use crate::import::gltf_source::{EXT_MESH_GPU_INSTANCING, GltfDoc};

const TRANSLATION: &str = "TRANSLATION";
const ROTATION: &str = "ROTATION";
const SCALE: &str = "SCALE";

// The instances of `node`, relative to it, or `None` when it is not instanced.
pub(super) fn instances(
    doc: &GltfDoc,
    node: &gltf::Node<'_>,
) -> Result<Option<Vec<Transform>>, String> {
    let Some(attributes) = attributes(node) else {
        return Ok(None);
    };
    let mut count = None;
    let mut accessors = Vec::with_capacity(attributes.len());
    for (name, index) in attributes {
        let accessor = index
            .as_u64()
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|i| doc.doc.document.accessors().nth(i))
            .ok_or_else(|| format!("instance attribute {name} names no accessor"))?;
        if *count.get_or_insert_with(|| accessor.count()) != accessor.count() {
            return Err("instance attributes differ in length".to_string());
        }
        accessors.push((name.as_str(), accessor));
    }

    let mut out = vec![Transform::default(); count.unwrap_or(0)];
    for (name, accessor) in accessors {
        match name {
            TRANSLATION => {
                let values = read_vec3(doc, name, accessor)?;
                out.iter_mut().zip(values).for_each(|(t, v)| t.position = v);
            }
            ROTATION => {
                let values = read_rotations(doc, accessor)?;
                out.iter_mut().zip(values).for_each(|(t, q)| {
                    t.rotation_deg = euler_yxz_from_quat(quat_normalize(q));
                });
            }
            SCALE => {
                let values = read_vec3(doc, name, accessor)?;
                out.iter_mut().zip(values).for_each(|(t, v)| t.scale = v);
            }
            _ => {}
        }
    }
    Ok(Some(out))
}

// The names of the instance attributes of `node` that place nothing.
pub(super) fn custom_attributes<'a>(node: &'a gltf::Node<'_>) -> Vec<&'a str> {
    attributes(node)
        .into_iter()
        .flat_map(|a| a.keys())
        .map(String::as_str)
        .filter(|name| ![TRANSLATION, ROTATION, SCALE].contains(name))
        .collect()
}

pub(super) fn is_instanced(node: &gltf::Node<'_>) -> bool {
    attributes(node).is_some()
}

fn attributes<'a>(
    node: &'a gltf::Node<'_>,
) -> Option<&'a serde_json::Map<String, serde_json::Value>> {
    node.extension_value(EXT_MESH_GPU_INSTANCING)?
        .get("attributes")?
        .as_object()
}

fn read_vec3(doc: &GltfDoc, name: &str, accessor: Accessor<'_>) -> Result<Vec<[f32; 3]>, String> {
    match (accessor.dimensions(), accessor.data_type()) {
        (Dimensions::Vec3, DataType::F32) => read(doc, name, accessor),
        other => Err(format!("instance attribute {name} cannot be {other:?}")),
    }
}

// Quaternions, stored as floats or as normalized signed integers.
fn read_rotations(doc: &GltfDoc, accessor: Accessor<'_>) -> Result<Vec<[f32; 4]>, String> {
    match (accessor.dimensions(), accessor.data_type()) {
        (Dimensions::Vec4, DataType::F32) => read(doc, ROTATION, accessor),
        (Dimensions::Vec4, DataType::I16) => Ok(read::<[i16; 4]>(doc, ROTATION, accessor)?
            .into_iter()
            .map(|q| q.map(|c| (f32::from(c) / f32::from(i16::MAX)).max(-1.0)))
            .collect()),
        (Dimensions::Vec4, DataType::I8) => Ok(read::<[i8; 4]>(doc, ROTATION, accessor)?
            .into_iter()
            .map(|q| q.map(|c| (f32::from(c) / f32::from(i8::MAX)).max(-1.0)))
            .collect()),
        other => Err(format!("instance attribute {ROTATION} cannot be {other:?}")),
    }
}

fn read<T: Item>(doc: &GltfDoc, name: &str, accessor: Accessor<'_>) -> Result<Vec<T>, String> {
    // The reader cannot take an empty accessor.
    if accessor.count() == 0 {
        return Ok(Vec::new());
    }
    Iter::new(accessor, |buffer| doc.buffer_bytes(&buffer))
        .map(Iterator::collect)
        .ok_or_else(|| format!("instance attribute {name} has no data in the file"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::glb::test_fixtures::{Fixture, parse};

    const I8: u32 = 5120;
    const I16: u32 = 5122;

    fn read_node(
        f: Fixture,
        attributes: &serde_json::Value,
    ) -> Result<Option<Vec<Transform>>, String> {
        let doc = parse(&f.build(serde_json::json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": [EXT_MESH_GPU_INSTANCING],
            "nodes": [{"extensions": {EXT_MESH_GPU_INSTANCING: {"attributes": attributes}}}]
        })));
        instances(&doc, &doc.doc.document.nodes().next().unwrap())
    }

    #[test]
    fn a_plain_node_is_not_instanced() {
        let doc = parse(br#"{"asset": {"version": "2.0"}, "nodes": [{}]}"#);
        let node = doc.doc.document.nodes().next().unwrap();
        assert!(instances(&doc, &node).unwrap().is_none());
        assert!(!is_instanced(&node));
    }

    #[test]
    fn each_attribute_fills_its_part_of_the_transform() {
        let mut f = Fixture::new();
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let t = f.vec3(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let r = f.vec4(&[[0.0, 0.0, 0.0, 1.0], [0.0, half, 0.0, half]]);
        let s = f.vec3(&[[1.0; 3], [1.0, -2.0, 1.0]]);
        let attributes = serde_json::json!({"TRANSLATION": t, "ROTATION": r, "SCALE": s});
        let out = read_node(f, &attributes).unwrap().unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].position, [1.0, 2.0, 3.0]);
        assert!((out[1].rotation_deg[1] - 90.0).abs() < 1.0e-2);
        assert_eq!(out[1].scale, [1.0, -2.0, 1.0]);
    }

    #[test]
    fn an_absent_attribute_leaves_the_identity() {
        let mut f = Fixture::new();
        let t = f.vec3(&[[1.0, 2.0, 3.0]]);
        let out = read_node(f, &serde_json::json!({"TRANSLATION": t})).unwrap();
        let out = out.unwrap();
        assert_eq!(out[0].rotation_deg, [0.0; 3]);
        assert_eq!(out[0].scale, [1.0; 3]);
    }

    #[test]
    fn integer_rotations_are_normalized() {
        // A quarter turn about Y.
        let bytes: Vec<u8> = [0_i8, 90, 0, 90]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let shorts: Vec<u8> = [0_i16, 23170, 0, 23170]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        for (data, component) in [(bytes, I8), (shorts, I16)] {
            let mut f = Fixture::new();
            let r = f.accessor(&data, component, 1, "VEC4");
            let out = read_node(f, &serde_json::json!({"ROTATION": r})).unwrap();
            let yaw = out.unwrap()[0].rotation_deg[1];
            assert!((yaw - 90.0).abs() < 1.0e-2, "{component}: {yaw}");
        }
    }

    #[test]
    fn malformed_attributes_are_errors() {
        let mut f = Fixture::new();
        let t = f.vec3(&[[0.0; 3]]);
        let s = f.vec3(&[[1.0; 3]; 2]);
        let err = read_node(f, &serde_json::json!({"TRANSLATION": t, "SCALE": s})).unwrap_err();
        assert!(err.contains("differ in length"), "{err}");

        let mut f = Fixture::new();
        let q = f.vec4(&[[0.0; 4]]);
        let err = read_node(f, &serde_json::json!({"TRANSLATION": q})).unwrap_err();
        assert!(err.contains("TRANSLATION cannot be"), "{err}");

        let err = read_node(Fixture::new(), &serde_json::json!({"SCALE": 9})).unwrap_err();
        assert!(err.contains("SCALE names no accessor"), "{err}");

        let mut f = Fixture::new();
        let t = f.unbacked(1, "VEC3");
        let err = read_node(f, &serde_json::json!({"TRANSLATION": t})).unwrap_err();
        assert!(err.contains("no data"), "{err}");
    }
}
