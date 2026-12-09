use super::primitive::*;
use super::test_fixtures::*;
use super::*;
use crate::import::NEUTRAL_COLOR;
use concinnity_core::math::vec3;
use concinnity_engine::simulation::animation::skeleton::Skeleton;
use concinnity_engine::transform::{IDENTITY, Mat4, mat4_transform_point};

// Every clip of `doc`, resolved against one skinned node.
fn import_glb_animations_from_doc(
    doc: &GltfDoc,
    source: &str,
    skin_index: u32,
) -> Result<Vec<ImportedAnimation>, String> {
    (0..u32::try_from(doc.doc.document.animations().len()).expect("clip count"))
        .map(|i| import_glb_animation_from_doc(doc, source, skin_index, i, ""))
        .collect()
}

// Container / static geometry

#[test]
fn read_primitive_geometry_reads_an_indexed_triangle() {
    let doc = parse(&static_triangle_glb());
    let (vertices, indices) = read_primitive_geometry(&doc, "t.glb", 0).expect("geometry");
    assert_eq!(vertices.len(), 3);
    assert_eq!(indices, vec![0, 1, 2]);
    assert_eq!(vertices[1].pos, [1.0, 0.0, 0.0]);
    // No TEXCOORD_0 / COLOR_0 in the fixture: fall back to defaults.
    assert_eq!(vertices[0].uv, [0.0, 0.0]);
    assert_eq!(vertices[0].color, NEUTRAL_COLOR);
}

#[test]
fn read_primitive_geometry_without_indices_draws_sequentially() {
    let mut json = static_triangle_json();
    json["meshes"][0]["primitives"][0]
        .as_object_mut()
        .unwrap()
        .remove("indices");
    let doc = parse(&make_glb(&json, Some(&static_triangle_bin())));
    let (vertices, indices) = read_primitive_geometry(&doc, "t.glb", 0).expect("geometry");
    assert_eq!(vertices.len(), 3);
    assert_eq!(indices, vec![0, 1, 2]);
}

#[test]
fn read_primitive_geometry_rejects_out_of_range_primitive_index() {
    let doc = parse(&static_triangle_glb());
    let err = read_primitive_geometry(&doc, "t.glb", 3).unwrap_err();
    assert!(err.contains("out of range"), "got: {err}");
}

#[test]
fn read_primitive_geometry_rejects_non_triangle_topology() {
    let mut json = static_triangle_json();
    // Mode 0 is POINTS.
    json["meshes"][0]["primitives"][0]["mode"] = 0.into();
    let doc = parse(&make_glb(&json, Some(&static_triangle_bin())));
    let err = read_primitive_geometry(&doc, "t.glb", 0).unwrap_err();
    assert!(err.contains("only triangles can be imported"), "got: {err}");
}

#[test]
fn read_primitive_geometry_rejects_missing_binary_chunk() {
    // A GLB with no BIN chunk cannot resolve the POSITION accessor.
    let doc = parse(&make_glb(&static_triangle_json(), None));
    let err = read_primitive_geometry(&doc, "t.glb", 0).unwrap_err();
    assert!(err.contains("no POSITION data"), "got: {err}");
}

#[test]
fn read_primitive_geometry_rejects_indices_past_the_vertex_array() {
    let mut bin = f32s(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    bin.extend(u16s(&[0, 1, 9]));
    let doc = parse(&make_glb(&static_triangle_json(), Some(&bin)));
    let err = read_primitive_geometry(&doc, "t.glb", 0).unwrap_err();
    assert!(err.contains("index 9 out of range"), "got: {err}");
}

#[test]
fn import_static_glb_primitive_narrows_indices_to_u16() {
    let doc = parse(&static_triangle_glb());
    let (vertices, indices) =
        import_static_glb_primitive_from_doc(&doc, "t.glb", 0).expect("import");
    assert_eq!(vertices.len(), 3);
    assert_eq!(indices, vec![0u16, 1, 2]);
}

// A non-indexed primitive larger than u16 can address: JSON references one
// POSITION accessor of 65538 vertices (all zero), forcing sequential u32
// indices past u16::MAX.
fn oversized_nonindexed_glb() -> Vec<u8> {
    let count = u16::MAX as usize + 3; // 65538, a multiple of 3
    let bin = vec![0u8; count * 12];
    let json = serde_json::json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": bin.len()}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": count, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]}
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0
    });
    make_glb(&json, Some(&bin))
}

#[test]
fn import_static_glb_primitive_rejects_oversized_primitives() {
    let doc = parse(&oversized_nonindexed_glb());
    let err = import_static_glb_primitive_from_doc(&doc, "t.glb", 0).unwrap_err();
    assert!(err.contains("u16 index limit"), "got: {err}");
}

// Skinned import

#[test]
fn import_skinned_reorders_joints_and_remaps_vertex_bindings() {
    let doc = parse(&skinned_glb());
    let imported =
        import_skinned_from_doc(&doc, "s.glb", SkinSelector::whole(0)).expect("skinned import");

    // Skin joints are authored child-first ([tip, root]); the importer
    // must emit the root before its child.
    assert_eq!(imported.skeleton.len(), 2);
    assert_eq!(imported.skeleton[0].name, "root");
    assert_eq!(imported.skeleton[0].parent, -1);
    assert_eq!(imported.skeleton[0].translation, [0.0, 1.0, 0.0]);
    assert_eq!(imported.skeleton[1].name, "tip");
    assert_eq!(imported.skeleton[1].parent, 0);
    assert_eq!(imported.skeleton[1].translation, [0.0, 0.5, 0.0]);

    // Vertices bind to skin joint 0 (the tip), remapped to sorted index 1.
    assert_eq!(imported.vertices.len(), 3);
    assert_eq!(imported.indices, vec![0, 1, 2]);
    assert_eq!(imported.vertices[0].joints, [1, 1, 1, 1]);
    assert_eq!(imported.vertices[0].weights, [1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn skin_index_selects_each_skinned_node_in_declaration_order() {
    let doc = parse(&two_skin_glb());
    let body = import_skinned_from_doc(&doc, "s.glb", SkinSelector::whole(0)).expect("body import");
    let hair = import_skinned_from_doc(&doc, "s.glb", SkinSelector::whole(1)).expect("hair import");

    // Both nodes reference the same skin, so the selector counts nodes,
    // not entries in the glTF `skins` array.
    assert_eq!(body.skeleton.len(), 2);
    assert_eq!(hair.skeleton.len(), body.skeleton.len());
    assert_eq!(body.vertices[0].pos, [0.0, 0.0, 0.0]);
    assert_eq!(hair.vertices[0].pos, [5.0, 0.0, 0.0]);
}

#[test]
fn skin_index_past_the_last_skinned_node_errors() {
    let doc = parse(&two_skin_glb());
    let err = import_skinned_from_doc(&doc, "s.glb", SkinSelector::whole(2))
        .err()
        .expect("only two skinned nodes");
    assert!(
        err.contains("skin_index 2 out of range") && err.contains("2 skinned meshes"),
        "got: {err}"
    );
}

#[test]
fn animations_resolve_against_the_selected_skin() {
    // Both skinned nodes share a skeleton, so the joint tracks agree; the
    // morph-weight channel target is what the selector really moves, and
    // resolving either index must succeed rather than silently fall back.
    let doc = parse(&two_skin_glb());
    for skin_index in 0..2 {
        let anims = import_glb_animations_from_doc(&doc, "s.glb", skin_index)
            .expect("animations for every skin");
        assert_eq!(anims.len(), 1);
        assert_eq!(anims[0].name, "wave");
    }
    let err = import_glb_animations_from_doc(&doc, "s.glb", 5).expect_err("out of range");
    assert!(err.contains("skin_index 5 out of range"), "got: {err}");
}

#[test]
fn import_skinned_rejects_a_file_with_no_skinned_node() {
    let doc = parse(&static_triangle_glb());
    let err = import_skinned_from_doc(&doc, "t.glb", SkinSelector::whole(0))
        .err()
        .expect("expected error");
    assert!(
        err.contains("no node with both a mesh and a skin"),
        "got: {err}"
    );
}

#[test]
fn import_skinned_rejects_missing_weights() {
    let doc = parse(&make_glb(
        &skinned_json(true, false, false),
        Some(&skinned_bin()),
    ));
    let err = import_skinned_from_doc(&doc, "s.glb", SkinSelector::whole(0))
        .err()
        .expect("expected error");
    assert!(err.contains("missing WEIGHTS_0"), "got: {err}");
}

#[test]
fn import_skinned_rejects_a_mesh_with_only_static_primitives() {
    // The node carries a skin but no primitive has JOINTS_0.
    let doc = parse(&make_glb(
        &skinned_json(false, false, false),
        Some(&skinned_bin()),
    ));
    let err = import_skinned_from_doc(&doc, "s.glb", SkinSelector::whole(0))
        .err()
        .expect("expected error");
    assert!(err.contains("no skinned primitives"), "got: {err}");
}

// Animation import

#[test]
fn import_animations_extracts_joint_tracks_and_drops_non_joint_channels() {
    let doc = parse(&skinned_glb());
    let anims = import_glb_animations_from_doc(&doc, "s.glb", 0).expect("animations");
    assert_eq!(anims.len(), 1);
    let anim = &anims[0];
    assert_eq!(anim.name, "wave");
    assert!((anim.duration - 1.0).abs() < 1e-6);

    // Only the joint-targeted channel survives; the mesh-node channel is
    // dropped. Joint 1 is the remapped "tip".
    assert_eq!(anim.tracks.len(), 1);
    let track = &anim.tracks[0];
    assert_eq!(track.joint, 1);
    assert_eq!(track.keys.len(), 2);
    assert_eq!(track.keys[0].time, 0.0);
    assert_eq!(track.keys[0].pose.translation, [0.0, 0.0, 0.0]);
    assert_eq!(track.keys[1].time, 1.0);
    assert_eq!(track.keys[1].pose.translation, [0.0, 2.0, 0.0]);
    // Untouched properties keep the bind pose.
    assert_eq!(track.keys[1].pose.scale, [1.0, 1.0, 1.0]);
}

#[test]
fn import_animation_from_doc_selects_by_name() {
    let doc = parse(&skinned_glb());
    let anim = import_glb_animation_from_doc(&doc, "s.glb", 0, 7, "wave").expect("clip");
    assert_eq!(anim.name, "wave");
}

#[test]
fn import_animation_from_doc_rejects_an_unknown_name() {
    let doc = parse(&skinned_glb());
    let err = import_glb_animation_from_doc(&doc, "s.glb", 0, 0, "sprint").unwrap_err();
    assert!(err.contains("no animation named 'sprint'"), "got: {err}");
    assert!(err.contains("1 clip"), "got: {err}");
}

#[test]
fn import_animation_from_doc_falls_back_to_index_when_name_is_empty() {
    let doc = parse(&skinned_glb());
    let anim = import_glb_animation_from_doc(&doc, "s.glb", 0, 0, "").expect("clip");
    assert_eq!(anim.name, "wave");
}

#[test]
fn import_animation_from_doc_rejects_an_out_of_range_index() {
    let doc = parse(&skinned_glb());
    let err = import_glb_animation_from_doc(&doc, "s.glb", 0, 1, "").unwrap_err();
    assert!(err.contains("animation_index 1 out of range"), "got: {err}");
}

#[test]
fn import_animation_from_doc_pluralizes_a_multi_clip_count() {
    let doc = parse(&animated_glb());
    let err = import_glb_animation_from_doc(&doc, "a.glb", 0, 99, "").unwrap_err();
    assert!(err.contains("file has 7 animations"), "got: {err}");
    let err = import_glb_animation_from_doc(&doc, "a.glb", 0, 0, "sprint").unwrap_err();
    assert!(err.contains("file has 7 clips"), "got: {err}");
}

#[test]
fn importing_animations_requires_a_skinned_node_with_joints() {
    // No node carries both a mesh and a skin.
    let doc = parse(&static_triangle_glb());
    let err = import_glb_animation_from_doc(&doc, "t.glb", 0, 0, "").unwrap_err();
    assert!(
        err.contains("no node with both a mesh and a skin"),
        "got: {err}"
    );
}

// Two skinned nodes: node 1 "root" parents node 2 "tip", authored
// child-first in the skin so the topological remap sends tip to joint 1.
fn skinned_nodes() -> serde_json::Value {
    serde_json::json!([
        {"mesh": 0, "skin": 0},
        {"name": "root", "children": [2], "translation": [0.0, 1.0, 0.0]},
        {"name": "tip", "translation": [0.0, 0.5, 0.0]}
    ])
}

// A two-primitive skinned mesh with morph targets. The first primitive is
// indexed and declares two targets (one carrying tangent deltas, which the
// importer drops); the second is non-indexed and declares only the first
// target, so the importer must pad the second with zero deltas.
fn morph_glb(extras: &serde_json::Value) -> Vec<u8> {
    let mut f = Fixture::new();
    let binds = f.mat4(&rest_inverse_binds());
    let pos = f.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let idx = f.accessor(&u16s(&[0, 1, 2]), 5123, 3, "SCALAR");
    let joints = f.accessor(&[0u8; 12], 5121, 3, "VEC4");
    let weights = f.vec4(&[[1.0, 0.0, 0.0, 0.0]; 3]);
    let dp0 = f.vec3(&[[1.0, 0.0, 0.0]; 3]);
    let dn0 = f.vec3(&[[0.0, 1.0, 0.0]; 3]);
    let dt0 = f.vec3(&[[0.0, 0.0, 1.0]; 3]);
    let dp1 = f.vec3(&[[0.0, 2.0, 0.0]; 3]);
    let dp2 = f.vec3(&[[3.0, 0.0, 0.0]; 3]);
    let uv = f.vec2(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
    let color = f.vec3(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let attributes = serde_json::json!({"POSITION": pos, "JOINTS_0": joints, "WEIGHTS_0": weights});
    // The second primitive additionally carries UVs and vertex colors.
    let textured = serde_json::json!({
        "POSITION": pos,
        "JOINTS_0": joints,
        "WEIGHTS_0": weights,
        "TEXCOORD_0": uv,
        "COLOR_0": color,
    });
    f.build(serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": skinned_nodes(),
        "skins": [{"joints": [2, 1], "inverseBindMatrices": binds}],
        "meshes": [{
            "extras": extras,
            "primitives": [
                {
                    "attributes": attributes,
                    "indices": idx,
                    "targets": [
                        {"POSITION": dp0, "NORMAL": dn0, "TANGENT": dt0},
                        {"POSITION": dp1}
                    ]
                },
                {
                    "attributes": textured,
                    "targets": [{"POSITION": dp2}]
                }
            ]
        }]
    }))
}

#[test]
fn import_skinned_concatenates_primitives_and_pads_absent_morph_targets() {
    let doc = parse(&morph_glb(
        &serde_json::json!({"targetNames": ["bulge", 7]}),
    ));
    let mesh =
        import_skinned_from_doc(&doc, "m.glb", SkinSelector::whole(0)).expect("skinned import");

    // Both primitives contribute; the non-indexed one draws sequentially
    // from its own base offset.
    assert_eq!(mesh.vertices.len(), 6);
    assert_eq!(mesh.indices, vec![0, 1, 2, 3, 4, 5]);

    // A non-string target name falls back to the positional default.
    assert_eq!(mesh.morph_target_names, vec!["bulge", "target_1"]);

    // The first primitive declares neither UVs nor colors and takes the
    // defaults; the second carries its own.
    assert_eq!(mesh.vertices[0].uv, [0.0, 0.0]);
    assert_eq!(mesh.vertices[0].color, [1.0, 1.0, 1.0]);
    assert_eq!(mesh.vertices[4].uv, [1.0, 0.0]);
    assert_eq!(mesh.vertices[4].color, [0.0, 1.0, 0.0]);

    // Deltas are dense and target-major: 2 targets x 6 vertices.
    assert_eq!(mesh.morph_deltas.len(), 12);
    assert_eq!(mesh.morph_deltas[0].position, [1.0, 0.0, 0.0]);
    assert_eq!(mesh.morph_deltas[0].normal, [0.0, 1.0, 0.0]);
    // Target 0 continues into the second primitive's own deltas.
    assert_eq!(mesh.morph_deltas[3].position, [3.0, 0.0, 0.0]);
    // Target 1 exists only on the first primitive; the rest is zero-padded.
    assert_eq!(mesh.morph_deltas[6].position, [0.0, 2.0, 0.0]);
    assert_eq!(mesh.morph_deltas[9].position, [0.0, 0.0, 0.0]);
    assert_eq!(mesh.morph_deltas[9].normal, [0.0, 0.0, 0.0]);
}

#[test]
fn morph_target_names_fall_back_when_extras_are_unusable() {
    for extras in [
        serde_json::json!({"targetNames": "not an array"}),
        serde_json::json!({"unrelated": 1}),
    ] {
        let doc = parse(&morph_glb(&extras));
        let mesh =
            import_skinned_from_doc(&doc, "m.glb", SkinSelector::whole(0)).expect("skinned import");
        assert_eq!(
            mesh.morph_target_names,
            vec!["target_0", "target_1"],
            "extras {extras}"
        );
    }
}

#[test]
fn read_primitive_geometry_reads_texcoords_and_vertex_colors() {
    let mut f = Fixture::new();
    let pos = f.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let uv = f.vec2(&[[0.0, 0.0], [1.0, 0.0], [0.25, 0.5]]);
    let color = f.vec3(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let glb = f.build(serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": pos, "TEXCOORD_0": uv, "COLOR_0": color}
        }]}]
    }));
    let doc = parse(&glb);
    let (vertices, indices) = read_primitive_geometry(&doc, "t.glb", 0).expect("geometry");

    assert_eq!(indices, vec![0, 1, 2]);
    assert_eq!(vertices[2].uv, [0.25, 0.5]);
    // Authored colors replace the neutral fallback.
    assert_eq!(vertices[0].color, [1.0, 0.0, 0.0]);
    assert_eq!(vertices[2].color, [0.0, 0.0, 1.0]);
}

#[test]
fn import_skinned_rejects_a_primitive_whose_positions_have_no_data() {
    let mut f = Fixture::new();
    let binds = f.mat4(&rest_inverse_binds());
    let joints = f.accessor(&[0u8; 12], 5121, 3, "VEC4");
    let weights = f.vec4(&[[1.0, 0.0, 0.0, 0.0]; 3]);
    // Bindings resolve but the POSITION accessor points past the binary
    // chunk, so the file parses and only the position read fails.
    let pos = f.unbacked(3, "VEC3");
    f.set_bounds(pos, [0.0; 3], [1.0, 1.0, 0.0]);
    let glb = f.build(serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": skinned_nodes(),
        "skins": [{"joints": [2, 1], "inverseBindMatrices": binds}],
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": pos, "JOINTS_0": joints, "WEIGHTS_0": weights}}
        ]}]
    }));
    let doc = parse(&glb);
    let err = import_skinned_from_doc(&doc, "m.glb", SkinSelector::whole(0))
        .err()
        .expect("expected error");
    assert!(err.contains("no POSITION data"), "got: {err}");
}

// A skinned node whose skin declares no joints at all.
fn jointless_glb() -> Vec<u8> {
    let mut f = Fixture::new();
    let pos = f.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let joints = f.accessor(&[0u8; 12], 5121, 3, "VEC4");
    let weights = f.vec4(&[[1.0, 0.0, 0.0, 0.0]; 3]);
    f.build(serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "skin": 0}],
        "skins": [{"joints": []}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": pos, "JOINTS_0": joints, "WEIGHTS_0": weights}
        }]}]
    }))
}

#[test]
fn import_skeleton_rejects_a_skin_with_no_joints() {
    let doc = parse(&jointless_glb());
    let err = import_skinned_from_doc(&doc, "m.glb", SkinSelector::whole(0))
        .err()
        .expect("expected error");
    assert_eq!(err, "glTF skin has no joints");
    // The animation importer builds the same skeleton and fails alike.
    let err = import_glb_animation_from_doc(&doc, "m.glb", 0, 0, "").unwrap_err();
    assert_eq!(err, "glTF skin has no joints");
}

// A skinned node whose clips cover every animation channel path: T/R/S on
// one joint sampled at the same times, morph weights on the mesh node in
// both interpolation modes, and the channels the importer must drop.
fn animated_glb() -> Vec<u8> {
    let mut f = Fixture::new();
    let binds = f.mat4(&rest_inverse_binds());
    let pos = f.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let joints = f.accessor(&[0u8; 12], 5121, 3, "VEC4");
    let weights = f.vec4(&[[1.0, 0.0, 0.0, 0.0]; 3]);
    let times = f.scalars(&[0.0, 1.0]);
    let translations = f.vec3(&[[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);
    let scales = f.vec3(&[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]);
    // Identity, then a quarter turn about Z.
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let rotations = f.vec4(&[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, half, half]]);
    // The same two rotations wrapped in in/out tangents, plus a channel
    // whose output count does not match its sample times.
    let tangent = [1.0, 0.0, 0.0, 0.0];
    let rotations_cubic = f.vec4(&[
        tangent,
        [0.0, 0.0, 0.0, 1.0],
        tangent,
        tangent,
        [0.0, 0.0, half, half],
        tangent,
    ]);
    let rotations_ragged = f.vec4(&[[0.0, 0.0, 0.0, 1.0]; 3]);
    let w_linear = f.scalars(&[0.0, 0.25, 1.0, 0.5]);
    let w_cubic = f.scalars(&[9.0, 9.0, 0.1, 0.2, 9.0, 9.0, 9.0, 9.0, 0.3, 0.4, 9.0, 9.0]);
    let w_ragged = f.scalars(&[0.0, 0.5, 1.0]);
    let unbacked_times = f.unbacked(2, "SCALAR");
    let unbacked_weights = f.unbacked(4, "SCALAR");

    f.build(serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": skinned_nodes(),
        "skins": [{"joints": [2, 1], "inverseBindMatrices": binds}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": pos, "JOINTS_0": joints, "WEIGHTS_0": weights}
        }]}],
        "animations": [
            {
                "name": "pose",
                "samplers": [
                    {"input": times, "output": translations, "interpolation": "LINEAR"},
                    {"input": times, "output": rotations, "interpolation": "LINEAR"},
                    {"input": times, "output": scales, "interpolation": "LINEAR"},
                    {"input": times, "output": times, "interpolation": "LINEAR"},
                    {"input": unbacked_times, "output": translations}
                ],
                "channels": [
                    {"sampler": 0, "target": {"node": 2, "path": "translation"}},
                    {"sampler": 1, "target": {"node": 2, "path": "rotation"}},
                    {"sampler": 2, "target": {"node": 2, "path": "scale"}},
                    {"sampler": 3, "target": {"node": 2, "path": "weights"}},
                    {"sampler": 4, "target": {"node": 2, "path": "translation"}}
                ]
            },
            {
                "name": "pose_cubic",
                "samplers": [
                    {"input": times, "output": rotations_cubic, "interpolation": "CUBICSPLINE"}
                ],
                "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}]
            },
            {
                "name": "pose_ragged",
                "samplers": [
                    {"input": times, "output": rotations_ragged, "interpolation": "LINEAR"}
                ],
                "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}]
            },
            {
                "name": "morph_linear",
                "samplers": [{"input": times, "output": w_linear, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "weights"}}]
            },
            {
                "name": "morph_cubic",
                "samplers": [
                    {"input": times, "output": w_cubic, "interpolation": "CUBICSPLINE"}
                ],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "weights"}}]
            },
            {
                "name": "morph_ragged",
                "samplers": [{"input": times, "output": w_ragged, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "weights"}}]
            },
            {
                "name": "morph_unreadable",
                "samplers": [
                    {"input": unbacked_times, "output": w_linear},
                    {"input": times, "output": unbacked_weights}
                ],
                "channels": [
                    {"sampler": 0, "target": {"node": 0, "path": "weights"}},
                    {"sampler": 1, "target": {"node": 0, "path": "weights"}}
                ]
            }
        ]
    }))
}

fn clip<'a>(anims: &'a [ImportedAnimation], name: &str) -> &'a ImportedAnimation {
    anims
        .iter()
        .find(|a| a.name == name)
        .unwrap_or_else(|| panic!("no clip named '{name}'"))
}

#[test]
fn import_animation_merges_translation_rotation_and_scale_at_shared_times() {
    let doc = parse(&animated_glb());
    let anims = import_glb_animations_from_doc(&doc, "a.glb", 0).expect("animations");
    let pose = clip(&anims, "pose");

    // The three T/R/S channels target one joint at identical sample times,
    // so they merge into a single track of two keys.
    assert_eq!(pose.tracks.len(), 1);
    let track = &pose.tracks[0];
    assert_eq!(track.joint, 1);
    assert_eq!(track.keys.len(), 2);

    assert_eq!(track.keys[0].time, 0.0);
    assert_eq!(track.keys[0].pose.translation, [0.0, 0.0, 0.0]);
    assert_eq!(track.keys[0].pose.scale, [1.0, 1.0, 1.0]);
    assert_eq!(track.keys[0].pose.rotation_deg, [0.0, 0.0, 0.0]);

    assert_eq!(track.keys[1].time, 1.0);
    assert_eq!(track.keys[1].pose.translation, [0.0, 2.0, 0.0]);
    assert_eq!(track.keys[1].pose.scale, [2.0, 2.0, 2.0]);
    // A quarter turn about Z comes back as roll in the YXZ euler triple.
    let roll = track.keys[1].pose.rotation_deg[2];
    assert!((roll - 90.0).abs() < 1e-3, "roll was {roll}");

    // A weights channel aimed at a joint, and a channel whose sampler input
    // has no data, contribute nothing.
    assert!(pose.morph_track.is_empty());
    assert!((pose.duration - 1.0).abs() < 1e-6);
}

#[test]
fn a_cubicspline_rotation_is_resampled_between_its_keys() {
    let doc = parse(&animated_glb());
    let anims = import_glb_animations_from_doc(&doc, "a.glb", 0).expect("animations");
    let keys = &clip(&anims, "pose_cubic").tracks[0].keys;

    assert!(keys.len() > 30, "{} keys", keys.len());
    assert_eq!(keys[0].pose.rotation_deg, [0.0, 0.0, 0.0]);
    let last = keys[keys.len() - 1];
    assert_eq!(last.time, 1.0);
    assert!((last.pose.rotation_deg[2] - 90.0).abs() < 1e-3);
    // The out tangent leans the rotation about X, which no key value has.
    assert!(keys[keys.len() / 4].pose.rotation_deg[0].abs() > 1.0);
}

#[test]
fn import_animation_drops_a_channel_whose_output_count_disagrees() {
    let doc = parse(&animated_glb());
    let anims = import_glb_animations_from_doc(&doc, "a.glb", 0).expect("animations");
    assert!(clip(&anims, "pose_ragged").tracks.is_empty());
}

#[test]
fn import_animation_reads_linear_morph_weight_keys() {
    let doc = parse(&animated_glb());
    let anims = import_glb_animations_from_doc(&doc, "a.glb", 0).expect("animations");
    let morph = clip(&anims, "morph_linear");

    assert!(morph.tracks.is_empty());
    assert_eq!(morph.morph_track.len(), 2);
    assert_eq!(morph.morph_track[0].time, 0.0);
    assert_eq!(morph.morph_track[0].weights, vec![0.0, 0.25]);
    assert_eq!(morph.morph_track[1].time, 1.0);
    assert_eq!(morph.morph_track[1].weights, vec![1.0, 0.5]);
}

#[test]
fn a_cubicspline_morph_channel_passes_through_its_key_values() {
    let doc = parse(&animated_glb());
    let anims = import_glb_animations_from_doc(&doc, "a.glb", 0).expect("animations");
    let keys = &clip(&anims, "morph_cubic").morph_track;
    assert!(keys.len() > 30, "{} keys", keys.len());
    assert_eq!(keys[0].weights, vec![0.1, 0.2]);
    assert_eq!(keys[keys.len() - 1].weights, vec![0.3, 0.4]);
}

#[test]
fn import_animation_drops_unusable_morph_channels() {
    let doc = parse(&animated_glb());
    let anims = import_glb_animations_from_doc(&doc, "a.glb", 0).expect("animations");
    // A weight count that is not a whole multiple of the sample times, and
    // samplers whose input or output carries no data, are all skipped
    // rather than producing partial keys.
    assert!(clip(&anims, "morph_ragged").morph_track.is_empty());
    assert!(clip(&anims, "morph_unreadable").morph_track.is_empty());
}

// parse_glb / resolve_source

#[test]
fn parse_glb_reads_a_file_from_disk() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tri.glb");
    std::fs::write(&path, static_triangle_glb()).expect("write glb");
    let doc = parse_glb(path.to_str().unwrap(), None).expect("parse");
    assert_eq!(doc.doc.document.meshes().count(), 1);
}

#[test]
fn parse_glb_reports_a_missing_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("missing.glb");
    let err = parse_glb(path.to_str().unwrap(), None).unwrap_err();
    assert!(err.contains("failed to read"), "got: {err}");
}

#[test]
fn parse_glb_reports_invalid_content() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("junk.glb");
    std::fs::write(&path, b"not a glb at all").expect("write junk");
    let err = parse_glb(path.to_str().unwrap(), None).unwrap_err();
    assert!(err.contains("not a valid glTF/GLB file"), "got: {err}");
}

#[test]
fn resolve_source_joins_a_relative_path_onto_the_root() {
    let root = Path::new("/p");
    assert_eq!(
        resolve_source("sub/f.glb", Some(root)),
        root.join("sub/f.glb")
    );
    assert_eq!(resolve_source("f.glb", Some(root)), root.join("f.glb"));
    assert_eq!(
        resolve_source("/abs/f.glb", Some(root)),
        Path::new("/abs/f.glb")
    );
}

// With no root there is nowhere to anchor a relative path, so it comes back
// untouched rather than joined onto a guessed directory.
#[test]
fn resolve_source_without_a_root_returns_the_path() {
    assert_eq!(
        resolve_source("cn_test_no_such_model.glb", None),
        Path::new("cn_test_no_such_model.glb")
    );
}

// Geometry attributes and topology

#[test]
fn authored_normals_survive_static_and_skinned_import() {
    let mut f = Fixture::new();
    let binds = f.mat4(&rest_inverse_binds());
    let pos = f.positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let normal = f.vec3(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let joints = f.accessor(&[0u8; 12], 5121, 3, "VEC4");
    let weights = f.vec4(&[[1.0, 0.0, 0.0, 0.0]; 3]);
    let doc = parse(&f.build(serde_json::json!({
        "asset": {"version": "2.0"},
        "nodes": skinned_nodes(),
        "skins": [{"joints": [2, 1], "inverseBindMatrices": binds}],
        "meshes": [{"primitives": [{"attributes": {
            "POSITION": pos, "NORMAL": normal, "JOINTS_0": joints, "WEIGHTS_0": weights
        }}]}]
    })));
    let (vertices, _) = read_primitive_geometry(&doc, "n.glb", 0).expect("static");
    assert_eq!(vertices[1].normal, Some([0.0, 1.0, 0.0]));
    let mesh = import_skinned_from_doc(&doc, "n.glb", SkinSelector::whole(0)).expect("skinned");
    assert_eq!(mesh.vertices[1].normal, Some([0.0, 1.0, 0.0]));
}

// A four-vertex quad drawn in `mode` through `indices`.
fn quad_indices(mode: u32, indices: &[u16]) -> Vec<u32> {
    let mut f = Fixture::new();
    let pos = f.positions(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ]);
    let idx = f.accessor(&u16s(indices), 5123, indices.len(), "SCALAR");
    let doc = parse(&f.build(serde_json::json!({
        "asset": {"version": "2.0"},
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": pos}, "indices": idx, "mode": mode}
        ]}]
    })));
    read_primitive_geometry(&doc, "q.glb", 0)
        .expect("geometry")
        .1
}

#[test]
fn strips_and_fans_become_triangle_lists_with_their_winding() {
    // Both triangles of the strip face +Z, as its first one does.
    assert_eq!(quad_indices(5, &[0, 1, 2, 3]), [0, 1, 2, 1, 3, 2]);
    // The repeated indices that stitch two strips together draw nothing.
    assert_eq!(quad_indices(5, &[0, 1, 2, 2, 1]), [0, 1, 2]);
    assert_eq!(quad_indices(6, &[0, 1, 3, 2]), [1, 3, 0, 3, 2, 0]);
}

// Skin selection

#[test]
fn a_primitive_selector_takes_one_primitive_with_every_morph_target() {
    let doc = parse(&morph_glb(&serde_json::json!({})));
    let selector = SkinSelector {
        primitive_index: Some(1),
        ..SkinSelector::default()
    };
    let mesh = import_skinned_from_doc(&doc, "m.glb", selector).expect("import");
    assert_eq!(mesh.indices, vec![0, 1, 2]);
    assert_eq!(mesh.vertices[1].uv, [1.0, 0.0]);
    assert_eq!(mesh.morph_target_names.len(), 2);
    assert_eq!(mesh.morph_deltas.len(), 6);
    assert_eq!(mesh.morph_deltas[0].position, [3.0, 0.0, 0.0]);

    let selector = SkinSelector {
        primitive_index: Some(2),
        ..SkinSelector::default()
    };
    let err = import_skinned_from_doc(&doc, "m.glb", selector)
        .err()
        .expect("error");
    assert!(err.contains("primitive_index 2 out of range"), "got: {err}");
}

#[test]
fn an_oversized_skinned_mesh_imports_by_chunk() {
    // Separate triangles, three vertices past what 16-bit indices address. The
    // last vertex alone is moved by the morph target.
    let count = u16::MAX as usize + 3;
    let mut f = Fixture::new();
    let binds = f.mat4(&rest_inverse_binds());
    let pos = f.positions(&vec![[0.0; 3]; count]);
    let joints = f.accessor(&vec![0u8; count * 4], 5121, count, "VEC4");
    let weights = f.vec4(&vec![[1.0, 0.0, 0.0, 0.0]; count]);
    let mut moved = vec![[0.0; 3]; count];
    moved[count - 1] = [7.0, 0.0, 0.0];
    let delta = f.positions(&moved);
    let doc = parse(&f.build(serde_json::json!({
        "asset": {"version": "2.0"},
        "nodes": skinned_nodes(),
        "skins": [{"joints": [2, 1], "inverseBindMatrices": binds}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": pos, "JOINTS_0": joints, "WEIGHTS_0": weights},
            "targets": [{"POSITION": delta}]
        }]}]
    })));

    let err = import_skinned_from_doc(&doc, "b.glb", SkinSelector::whole(0))
        .err()
        .expect("too large to import whole");
    assert!(err.contains("u16 index limit"), "got: {err}");

    let mesh = doc.doc.document.meshes().next().expect("mesh");
    assert_eq!(skinned_chunk_count(&doc, &mesh, 0), Ok(2));
    let chunk = |index| {
        let selector = SkinSelector {
            chunk_index: Some(index),
            ..SkinSelector::default()
        };
        import_skinned_from_doc(&doc, "b.glb", selector)
    };
    let last = chunk(1).expect("second chunk");
    assert_eq!(last.indices, vec![0, 1, 2]);
    assert_eq!(last.morph_deltas.len(), 3);
    assert_eq!(last.morph_deltas[2].position, [7.0, 0.0, 0.0]);
    let err = chunk(2).err().expect("only two chunks");
    assert!(err.contains("chunk_index 2 out of range"), "got: {err}");
}

// Bind poses

// A one-triangle mesh on the skin joints `joints` of `nodes`, node 0 being the
// mesh. Each vertex binds wholly to the skin joint of its own index, and
// `animations` can use accessors 0 (times 0 and 1), 1 (translations from the
// origin to 2 up) and 2 (STEP-friendly times 0 and 0.5).
fn posed_doc(
    nodes: &serde_json::Value,
    joints: &serde_json::Value,
    binds: Option<&[Mat4]>,
    animations: &serde_json::Value,
) -> GltfDoc {
    let mut f = Fixture::new();
    f.scalars(&[0.0, 1.0]);
    f.vec3(&[[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);
    f.scalars(&[0.0, 0.5]);
    let pos = f.positions(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let normal = f.vec3(&[[0.0, 1.0, 0.0]; 3]);
    let bound = f.accessor(&[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], 5121, 3, "VEC4");
    let weights = f.vec4(&[[1.0, 0.0, 0.0, 0.0]; 3]);
    let mut skin = serde_json::json!({"joints": joints});
    if let Some(binds) = binds {
        skin["inverseBindMatrices"] = f.mat4(binds).into();
    }
    let mut root = serde_json::json!({
        "asset": {"version": "2.0"},
        "nodes": nodes,
        "skins": [skin],
        "meshes": [{"primitives": [{"attributes": {
            "POSITION": pos, "NORMAL": normal, "JOINTS_0": bound, "WEIGHTS_0": weights
        }}]}]
    });
    if !animations.is_null() {
        root["animations"] = animations.clone();
    }
    parse(&f.build(root))
}

// Where the engine draws each vertex with the joints at rest.
fn drawn_at_rest(mesh: &ImportedSkinnedMesh) -> Vec<[f32; 3]> {
    let skin = Skeleton::from_joint_defs(&mesh.skeleton).bind_skinning_matrices();
    mesh.vertices
        .iter()
        .map(|v| mat4_transform_point(&skin[v.joints[0] as usize], v.pos))
        .collect()
}

fn assert_near(a: [f32; 3], b: [f32; 3]) {
    assert!(vec3::length(vec3::sub(a, b)) < 1e-4, "{a:?} is not {b:?}");
}

fn translation(x: f32, y: f32, z: f32) -> Mat4 {
    let mut m = IDENTITY;
    m[3] = [x, y, z, 1.0];
    m
}

#[test]
fn a_scaled_armature_folds_into_the_root_joint_and_the_vertices() {
    // Authored in centimeters under an armature that scales by a hundredth.
    let nodes = serde_json::json!([
        {"mesh": 0, "skin": 0},
        {"name": "Armature", "children": [2], "scale": [0.01, 0.01, 0.01]},
        {"name": "hips", "children": [3], "translation": [0.0, 100.0, 0.0]},
        {"name": "head", "translation": [0.0, 50.0, 0.0]}
    ]);
    let binds = [translation(0.0, -100.0, 0.0), translation(0.0, -150.0, 0.0)];
    let doc = posed_doc(
        &nodes,
        &serde_json::json!([2, 3]),
        Some(&binds),
        &serde_json::json!(null),
    );
    let mesh = import_skinned_from_doc(&doc, "a.glb", SkinSelector::whole(0)).expect("import");
    let names: Vec<&str> = mesh.skeleton.iter().map(|j| j.name.as_str()).collect();
    assert_eq!(names, ["hips", "head"]);
    assert_near(mesh.skeleton[0].translation, [0.0, 1.0, 0.0]);
    assert!(mesh.skeleton.iter().all(|j| j.inverse_bind.is_none()));
    assert_near(mesh.vertices[0].pos, [0.01, 0.0, 0.0]);
    assert_near(mesh.vertices[0].normal.expect("normal"), [0.0, 1.0, 0.0]);
    assert_near(drawn_at_rest(&mesh)[0], [0.01, 0.0, 0.0]);
}

#[test]
fn joints_resting_away_from_their_bind_pose_carry_their_own_matrix() {
    // The second joint was bound at the origin but rests three units along X.
    let nodes = serde_json::json!([
        {"mesh": 0, "skin": 0},
        {"name": "root", "children": [2]},
        {"name": "arm", "translation": [3.0, 0.0, 0.0]}
    ]);
    let doc = posed_doc(
        &nodes,
        &serde_json::json!([1, 2]),
        Some(&[IDENTITY, IDENTITY]),
        &serde_json::json!(null),
    );
    let mesh = import_skinned_from_doc(&doc, "p.glb", SkinSelector::whole(0)).expect("import");
    assert!(mesh.skeleton[0].inverse_bind.is_none());
    assert_eq!(mesh.skeleton[1].inverse_bind, Some(IDENTITY));
    assert_near(drawn_at_rest(&mesh)[0], [1.0, 0.0, 0.0]);
    assert_near(drawn_at_rest(&mesh)[1], [3.0, 1.0, 0.0]);
}

#[test]
fn a_skin_without_inverse_binds_holds_vertices_in_joint_space() {
    let nodes = serde_json::json!([
        {"mesh": 0, "skin": 0},
        {"name": "root", "children": [2], "translation": [0.0, 1.0, 0.0]},
        {"name": "tip", "translation": [0.0, 1.0, 0.0]}
    ]);
    let doc = posed_doc(
        &nodes,
        &serde_json::json!([1, 2]),
        None,
        &serde_json::json!(null),
    );
    let mesh = import_skinned_from_doc(&doc, "j.glb", SkinSelector::whole(0)).expect("import");
    let drawn = drawn_at_rest(&mesh);
    assert_near(drawn[0], [1.0, 1.0, 0.0]);
    assert_near(drawn[1], [0.0, 3.0, 0.0]);
}

#[test]
fn a_mirroring_bind_keeps_the_triangles_facing_out() {
    let mut mirror = IDENTITY;
    mirror[0][0] = -1.0;
    let nodes = serde_json::json!([
        {"mesh": 0, "skin": 0}, {"name": "root", "children": [2]}, {"name": "tip"}
    ]);
    let doc = posed_doc(
        &nodes,
        &serde_json::json!([1, 2]),
        Some(&[mirror, mirror]),
        &serde_json::json!(null),
    );
    let mesh = import_skinned_from_doc(&doc, "r.glb", SkinSelector::whole(0)).expect("import");
    assert_near(mesh.vertices[0].pos, [-1.0, 0.0, 0.0]);
    assert_eq!(mesh.indices, vec![0, 2, 1]);
}

#[test]
fn an_animated_or_unevenly_scaled_ancestor_becomes_a_joint() {
    let nodes = serde_json::json!([
        {"mesh": 0, "skin": 0},
        {"name": "mover", "children": [2]},
        {"name": "squash", "children": [3], "scale": [1.0, 2.0, 1.0]},
        {"name": "hips", "children": [4]},
        {"name": "spacer", "children": [5], "translation": [0.0, 1.0, 0.0]},
        {"name": "head", "translation": [0.0, 1.0, 0.0]}
    ]);
    let animations = serde_json::json!([{
        "samplers": [{"input": 0, "output": 1}],
        "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}]
    }]);
    let doc = posed_doc(&nodes, &serde_json::json!([3, 5]), None, &animations);
    let mesh = import_skinned_from_doc(&doc, "c.glb", SkinSelector::whole(0)).expect("import");
    let names: Vec<(&str, i32)> = mesh
        .skeleton
        .iter()
        .map(|j| (j.name.as_str(), j.parent))
        .collect();
    assert_eq!(
        names,
        [("mover", -1), ("squash", 0), ("hips", 1), ("head", 2)]
    );
    // The plain node between two joints folds into the lower one.
    assert_near(mesh.skeleton[3].translation, [0.0, 2.0, 0.0]);

    let clip = import_glb_animation_from_doc(&doc, "c.glb", 0, 0, "").expect("clip");
    assert_eq!(clip.tracks.len(), 1);
    assert_eq!(clip.tracks[0].joint, 0);
}

// Channel sampling

#[test]
fn channels_keyed_at_different_times_are_each_sampled_at_every_key() {
    // Translation runs from 0 to 1 s; the scale channel steps at half a second.
    let nodes = serde_json::json!([
        {"mesh": 0, "skin": 0},
        {"name": "rig", "children": [2], "scale": [0.5, 0.5, 0.5]},
        {"name": "root", "children": [3]},
        {"name": "tip"}
    ]);
    let animations = serde_json::json!([{
        "samplers": [
            {"input": 0, "output": 1},
            {"input": 2, "output": 1, "interpolation": "STEP"}
        ],
        "channels": [
            {"sampler": 0, "target": {"node": 2, "path": "translation"}},
            {"sampler": 1, "target": {"node": 2, "path": "scale"}}
        ]
    }]);
    let doc = posed_doc(&nodes, &serde_json::json!([2, 3]), None, &animations);
    let clip = import_glb_animation_from_doc(&doc, "t.glb", 0, 0, "").expect("clip");
    let keys = &clip.tracks[0].keys;
    assert_eq!(keys.len(), 4);
    assert_eq!((keys[2].time, keys[3].time), (0.5, 1.0));
    // Both channels pass through the half scale folded into the joint.
    assert!((keys[2].pose.translation[1] - 0.5).abs() < 1e-5);
    assert!((keys[3].pose.translation[1] - 1.0).abs() < 1e-5);
    assert_eq!(keys[1].pose.scale[1], 0.0);
    assert_eq!(keys[2].pose.scale[1], 1.0);
    assert_eq!(keys[3].pose.scale[1], 1.0);
}
