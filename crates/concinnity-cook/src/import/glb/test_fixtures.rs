//! Builders for minimal in-memory GLB containers, shared by the import tests.

// Little-endian byte helpers for building GLB binary chunks.
pub(crate) fn f32s(vals: &[f32]) -> Vec<u8> {
    concinnity_testing::fixtures::glb::f32_bytes(vals)
}

pub(crate) fn u16s(vals: &[u16]) -> Vec<u8> {
    concinnity_testing::fixtures::glb::u16_bytes(vals)
}

// Assemble a GLB container: header, JSON chunk, optional BIN chunk.
pub(crate) fn make_glb(json: &serde_json::Value, bin: Option<&[u8]>) -> Vec<u8> {
    concinnity_testing::fixtures::glb::container(&json.to_string(), bin)
}

// A single indexed triangle: positions at bin offset 0, u16 indices at 36.
pub(crate) fn static_triangle_bin() -> Vec<u8> {
    let mut bin = f32s(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    bin.extend(u16s(&[0, 1, 2]));
    bin
}

pub(crate) fn static_triangle_json() -> serde_json::Value {
    serde_json::json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 42}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 6}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0
    })
}

pub(crate) fn static_triangle_glb() -> Vec<u8> {
    make_glb(&static_triangle_json(), Some(&static_triangle_bin()))
}

// Inverse binds of the skin joints `[tip, root]` at their rest pose: the root
// one unit up, the tip half a unit above it.
pub(crate) fn rest_inverse_binds() -> [[[f32; 4]; 4]; 2] {
    let mut tip = concinnity_engine::transform::IDENTITY;
    tip[3][1] = -1.5;
    let mut root = concinnity_engine::transform::IDENTITY;
    root[3][1] = -1.0;
    [tip, root]
}

// A one-triangle skinned mesh with a two-joint skeleton authored
// child-first (skin joint 0 = node 2 "tip", skin joint 1 = node 1 "root")
// so the importer's topological remap is exercised. Every vertex binds to
// skin joint 0 with full weight. The bin also carries one animation
// sampler (times 0 and 1, translations [0,0,0] and [0,2,0]).
pub(crate) fn skinned_bin() -> Vec<u8> {
    let mut bin = f32s(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]); // 36
    bin.extend(u16s(&[0, 1, 2])); // 42
    bin.extend([0u8; 2]); // pad to 44
    bin.extend([0u8; 12]); // JOINTS_0, all skin joint 0 -> 56
    bin.extend(f32s(&[
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    ])); // WEIGHTS_0 -> 104
    bin.extend(f32s(&[0.0, 1.0])); // animation input times -> 112
    bin.extend(f32s(&[0.0, 0.0, 0.0, 0.0, 2.0, 0.0])); // translations -> 136
    for m in rest_inverse_binds() {
        bin.extend(f32s(m.as_flattened())); // -> 264
    }
    bin
}

pub(crate) fn skinned_json(
    with_joints: bool,
    with_weights: bool,
    with_anim: bool,
) -> serde_json::Value {
    let mut attributes = serde_json::json!({"POSITION": 0});
    if with_joints {
        attributes["JOINTS_0"] = 2.into();
    }
    if with_weights {
        attributes["WEIGHTS_0"] = 3.into();
    }
    let mut root = serde_json::json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 264}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 6},
            {"buffer": 0, "byteOffset": 44, "byteLength": 12},
            {"buffer": 0, "byteOffset": 56, "byteLength": 48},
            {"buffer": 0, "byteOffset": 104, "byteLength": 8},
            {"buffer": 0, "byteOffset": 112, "byteLength": 24},
            {"buffer": 0, "byteOffset": 136, "byteLength": 128}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 4, "componentType": 5126, "count": 2, "type": "SCALAR",
             "min": [0.0], "max": [1.0]},
            {"bufferView": 5, "componentType": 5126, "count": 2, "type": "VEC3"},
            {"bufferView": 6, "componentType": 5126, "count": 2, "type": "MAT4"}
        ],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": 1}]}],
        "skins": [{"joints": [2, 1], "inverseBindMatrices": 6}],
        "nodes": [
            {"mesh": 0, "skin": 0},
            {"name": "root", "children": [2], "translation": [0.0, 1.0, 0.0]},
            {"name": "tip", "translation": [0.0, 0.5, 0.0]}
        ],
        "scenes": [{"nodes": [0, 1]}],
        "scene": 0
    });
    if with_anim {
        // Channel 0 targets the "tip" joint; channel 1 targets the mesh
        // node (not a joint) and must be dropped by the importer.
        root["animations"] = serde_json::json!([{
            "name": "wave",
            "channels": [
                {"sampler": 0, "target": {"node": 2, "path": "translation"}},
                {"sampler": 1, "target": {"node": 0, "path": "translation"}}
            ],
            "samplers": [
                {"input": 4, "output": 5, "interpolation": "LINEAR"},
                {"input": 4, "output": 5, "interpolation": "LINEAR"}
            ]
        }]);
    }
    root
}

pub(crate) fn skinned_glb() -> Vec<u8> {
    make_glb(&skinned_json(true, true, true), Some(&skinned_bin()))
}

// [`skinned_bin`] plus a second triangle's positions, offset in +X so the
// two skinned meshes are distinguishable.
pub(crate) fn two_skin_bin() -> Vec<u8> {
    let mut bin = skinned_bin();
    bin.extend(f32s(&[5.0, 0.0, 0.0, 6.0, 0.0, 0.0, 5.0, 1.0, 0.0])); // -> 300
    bin
}

// Two mesh+skin nodes sharing one skin, the shape an exporter produces for
// a character split into several meshes bound to one armature. Each mesh
// carries its own material.
pub(crate) fn two_skin_json() -> serde_json::Value {
    let mut root = skinned_json(true, true, true);
    root["buffers"] = serde_json::json!([{"byteLength": 300}]);
    root["bufferViews"]
        .as_array_mut()
        .expect("bufferViews")
        .push(serde_json::json!({"buffer": 0, "byteOffset": 264, "byteLength": 36}));
    root["accessors"]
        .as_array_mut()
        .expect("accessors")
        .push(serde_json::json!({
            "bufferView": 7, "componentType": 5126, "count": 3, "type": "VEC3",
            "min": [5.0, 0.0, 0.0], "max": [6.0, 1.0, 0.0]
        }));
    root["meshes"] = serde_json::json!([
        {"primitives": [{
            "attributes": {"POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3},
            "indices": 1, "material": 0
        }]},
        {"primitives": [{
            "attributes": {"POSITION": 7, "JOINTS_0": 2, "WEIGHTS_0": 3},
            "indices": 1, "material": 1
        }]}
    ]);
    root["materials"] = serde_json::json!([
        {"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}},
        {"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.5}}
    ]);
    root["nodes"] = serde_json::json!([
        {"mesh": 0, "skin": 0, "name": "body"},
        {"name": "root", "children": [2], "translation": [0.0, 1.0, 0.0]},
        {"name": "tip", "translation": [0.0, 0.5, 0.0]},
        {"mesh": 1, "skin": 0, "name": "hair"}
    ]);
    root["scenes"] = serde_json::json!([{"nodes": [0, 1, 3]}]);
    root
}

pub(crate) fn two_skin_glb() -> Vec<u8> {
    make_glb(&two_skin_json(), Some(&two_skin_bin()))
}

pub(crate) fn parse(bytes: &[u8]) -> crate::import::gltf_source::GltfDoc {
    crate::import::gltf_source::GltfDoc::from_slice(bytes, None, "fixture")
        .expect("fixture must parse")
}

// Where a fixture's unbacked bufferViews start: far past any real data, so
// the JSON validates but the reader can resolve no bytes for them.
const UNBACKED_BASE: usize = 1 << 20;

// Fixture assembler: appends each accessor's bytes to the binary chunk and
// records the matching bufferView, so a fixture declares data instead of
// hand-computed byte offsets.
pub(crate) struct Fixture {
    bin: Vec<u8>,
    views: Vec<serde_json::Value>,
    accessors: Vec<serde_json::Value>,
    unbacked_len: usize,
}

impl Fixture {
    pub(crate) fn new() -> Self {
        Self {
            bin: Vec::new(),
            views: Vec::new(),
            accessors: Vec::new(),
            unbacked_len: 0,
        }
    }

    pub(crate) fn accessor(
        &mut self,
        bytes: &[u8],
        component_type: u32,
        count: usize,
        ty: &str,
    ) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let byte_offset = self.bin.len();
        self.bin.extend_from_slice(bytes);
        self.views.push(serde_json::json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": bytes.len(),
        }));
        self.accessors.push(serde_json::json!({
            "bufferView": self.views.len() - 1,
            "componentType": component_type,
            "count": count,
            "type": ty,
        }));
        self.accessors.len() - 1
    }

    // A float accessor whose bufferView lies past the end of the binary
    // chunk the container actually carries: the file still validates, but
    // no bytes resolve, which is how a consumer sees an unreadable sampler.
    pub(crate) fn unbacked(&mut self, count: usize, ty: &str) -> usize {
        let components = if ty == "SCALAR" { 1 } else { 3 };
        let byte_length = count * components * 4;
        let byte_offset = UNBACKED_BASE + self.unbacked_len;
        self.unbacked_len += byte_length;
        self.views.push(serde_json::json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
        }));
        self.accessors.push(serde_json::json!({
            "bufferView": self.views.len() - 1,
            "componentType": 5126,
            "count": count,
            "type": ty,
        }));
        self.accessors.len() - 1
    }

    pub(crate) fn vec2(&mut self, values: &[[f32; 2]]) -> usize {
        let flat: Vec<f32> = values.iter().flatten().copied().collect();
        self.accessor(&f32s(&flat), 5126, values.len(), "VEC2")
    }

    pub(crate) fn vec3(&mut self, values: &[[f32; 3]]) -> usize {
        let flat: Vec<f32> = values.iter().flatten().copied().collect();
        self.accessor(&f32s(&flat), 5126, values.len(), "VEC3")
    }

    // POSITION accessors must declare their bounds to pass glTF validation.
    pub(crate) fn set_bounds(&mut self, index: usize, min: [f32; 3], max: [f32; 3]) {
        self.accessors[index]["min"] = serde_json::json!(min);
        self.accessors[index]["max"] = serde_json::json!(max);
    }

    pub(crate) fn positions(&mut self, values: &[[f32; 3]]) -> usize {
        let index = self.vec3(values);
        let mut min = [f32::MAX; 3];
        let mut max = [f32::MIN; 3];
        for v in values {
            for i in 0..3 {
                min[i] = min[i].min(v[i]);
                max[i] = max[i].max(v[i]);
            }
        }
        self.set_bounds(index, min, max);
        index
    }

    pub(crate) fn vec4(&mut self, values: &[[f32; 4]]) -> usize {
        let flat: Vec<f32> = values.iter().flatten().copied().collect();
        self.accessor(&f32s(&flat), 5126, values.len(), "VEC4")
    }

    pub(crate) fn mat4(&mut self, values: &[[[f32; 4]; 4]]) -> usize {
        let flat: Vec<f32> = values.iter().flatten().flatten().copied().collect();
        self.accessor(&f32s(&flat), 5126, values.len(), "MAT4")
    }

    pub(crate) fn scalars(&mut self, values: &[f32]) -> usize {
        self.accessor(&f32s(values), 5126, values.len(), "SCALAR")
    }

    pub(crate) fn build(self, mut root: serde_json::Value) -> Vec<u8> {
        let declared = if self.unbacked_len > 0 {
            UNBACKED_BASE + self.unbacked_len
        } else {
            self.bin.len()
        };
        root["buffers"] = serde_json::json!([{"byteLength": declared}]);
        root["bufferViews"] = serde_json::Value::Array(self.views);
        root["accessors"] = serde_json::Value::Array(self.accessors);
        make_glb(&root, Some(&self.bin))
    }
}
