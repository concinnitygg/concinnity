//! The file-backed assets of the tour's world, in each format the app decodes
//! from disk, and the edits a reload picks up.

use std::fmt::Write as _;

use concinnity_core::math::SaturatingFrom;
use concinnity_testing::TempTree;
use concinnity_testing::fixtures::{glb, png};
use serde_json::json;

/// The world entries that name the files [`write`] puts in the project.
pub(crate) const ENTRIES: &str = r#"["Shader",{"$id":"standard","fragment":"assets/shaders/standard.hlsl"}]
["Shader",{"$id":"banded","fragment":"assets/shaders/banded.hlsl","vertex":"assets/shaders/sway.hlsl","params":["bands","reach"]}]
["Texture",{"$id":"checker","source":"assets/textures/checker.png"}]
["Material",{"$id":"checkered","albedo":"checker","roughness":0.6}]
["Material",{"$id":"swaying","shader":"banded","tint":[0.7,0.3,0.2],"params":{"bands":3.0,"reach":0.15}}]
["Mesh",{"$id":"cone","source":"assets/meshes/cone.glb"}]
["Prop",{"mesh":"cone","material":"checkered","position":[1.4,0.0,-1.2]}]
["SkinnedMesh",{"source":"assets/meshes/spire.glb","material":"checkered","position":[3.6,0.0,-1.5]}]
["Prop",{"mesh":"block","material":"swaying","position":[-3.6,0.5,-1.5]}]
["ColorLut",{"source":"assets/luts/warm.cube","strength":0.5}]
["EnvironmentMap",{"source":"assets/env/sky.hdr","prefilter_face_size":32,"irradiance_face_size":8,"prefilter_samples":16,"background":false}]
"#;

// The engine's own lighting, which every material without a shader takes.
const STANDARD: &str = "float4 shade(VertexOut v, GpuObjectData od)
{
    return shade_surface(v, od);
}
";

// The sun in a few hard bands.
const BANDED: &str = "float4 shade(VertexOut v, GpuObjectData od)
{
    float3 albedo = pool_sample(od.albedo_index, v.uv).rgb * od.tint_roughness.rgb;
    float3 lit = (float3)(0.0);
    if (LIGHTS.num_dir > 0)
    {
        float bands = max(params.bands, 1.0);
        float facing = saturate(dot(normalize(v.normal), normalize(LIGHTS.dir[0].dir_i.xyz)));
        lit = LIGHTS.dir[0].col.rgb * (ceil(facing * bands) / bands);
    }
    return float4(albedo * (lit + irradiance_sample(v.normal)), 1.0);
}
";

// A sway along the mesh's x axis that grows with height.
const SWAY: &str = "VertexOut transform(float4x4 model, float3 pos, float3 normal, float3 tangent, float3 color, float2 uv)
{
    float lean = params.reach * pos.y * sin(2.0 * VIEW.elapsed);
    return project_vertex(model, pos + float3(lean, 0.0, 0.0), normal, tangent, color, uv);
}
";

/// The version of each file a run starts from, and the edits a reload picks
/// up. The cone's and the spire's side counts change with them, so their
/// reloads rebuild the static and skinned geometry rather than overwriting it
/// in place. The shaders keep their text: a reload compiles every one again
/// whether or not it changed.
#[derive(Clone, Copy)]
pub(crate) enum Version {
    Initial,
    Edited,
}

impl Version {
    fn cone_sides(self) -> u16 {
        match self {
            Self::Initial => 6,
            Self::Edited => 9,
        }
    }

    // The checker's two colors.
    fn checker(self) -> [[u8; 4]; 2] {
        match self {
            Self::Initial => [[230, 230, 220, 255], [40, 60, 90, 255]],
            Self::Edited => [[220, 200, 90, 255], [90, 30, 30, 255]],
        }
    }

    // How far the LUT pulls toward warm.
    fn warmth(self) -> f32 {
        match self {
            Self::Initial => 0.1,
            Self::Edited => 0.25,
        }
    }

    // The sky's zenith radiance.
    fn zenith(self) -> [f32; 3] {
        match self {
            Self::Initial => [0.4, 0.6, 1.0],
            Self::Edited => [0.9, 0.6, 0.4],
        }
    }
}

/// Write every file the [`ENTRIES`] name into `project`, at `version`.
pub(crate) fn write(project: &TempTree, version: Version) {
    put(project, "shaders/standard.hlsl", STANDARD);
    put(project, "shaders/banded.hlsl", BANDED);
    put(project, "shaders/sway.hlsl", SWAY);
    put(project, "textures/checker.png", checker(version.checker()));
    put(project, "meshes/cone.glb", cone(version.cone_sides()));
    put(project, "meshes/spire.glb", spire(version.cone_sides()));
    put(project, "luts/warm.cube", lut(version.warmth()));
    put(project, "env/sky.hdr", sky(version.zenith()));
}

// Write `bytes` beside `name` in the project's assets folder, then move them
// over it, so the running app's watcher never reads a file half written.
fn put(project: &TempTree, name: &str, bytes: impl AsRef<[u8]>) {
    let staged = project.write(&format!("assets/{name}.part"), bytes);
    let file = project.join(&format!("assets/{name}"));
    std::fs::rename(staged, file).expect("move the file into place");
}

// An 8x8 checkerboard of `colors`.
fn checker(colors: [[u8; 4]; 2]) -> Vec<u8> {
    const SIDE: u32 = 8;
    let pixels: Vec<u8> = (0..SIDE * SIDE)
        .flat_map(|i| colors[((i % SIDE + i / SIDE) % 2) as usize])
        .collect();
    png::rgba(SIDE, SIDE, &pixels)
}

// A cone of `sides` faces on the ground, a unit tall: its positions, apex
// first, and its triangles.
fn cone_geometry(sides: u16) -> (Vec<f32>, Vec<u16>) {
    let mut positions = vec![0.0, 1.0, 0.0];
    for side in 0..sides {
        let angle = std::f32::consts::TAU * f32::from(side) / f32::from(sides);
        positions.extend([0.5 * angle.cos(), 0.0, -0.5 * angle.sin()]);
    }
    let indices = (0..sides)
        .flat_map(|side| [0, 1 + side, 1 + (side + 1) % sides])
        .collect();
    (positions, indices)
}

// The cone as a binary glTF.
fn cone(sides: u16) -> Vec<u8> {
    let (positions, indices) = cone_geometry(sides);
    let mut bin = glb::f32_bytes(&positions);
    let index_offset = bin.len();
    bin.extend(glb::u16_bytes(&indices));
    let vertices = positions.len() / 3;
    let document = json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": index_offset},
            {"buffer": 0, "byteOffset": index_offset, "byteLength": indices.len() * 2},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": vertices, "type": "VEC3",
             "min": [-0.5, 0.0, -0.5], "max": [0.5, 1.0, 0.5]},
            {"bufferView": 1, "componentType": 5123, "count": indices.len(), "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    });
    glb::container(&document.to_string(), Some(&bin))
}

// The cone skinned to a two-joint skeleton, its apex on the tip joint and its
// rim on the root, as a binary glTF.
fn spire(sides: u16) -> Vec<u8> {
    let (positions, indices) = cone_geometry(sides);
    let vertices = positions.len() / 3;
    let mut bin = glb::f32_bytes(&positions);
    let index_offset = bin.len();
    bin.extend(glb::u16_bytes(&indices));
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let joints_offset = bin.len();
    bin.extend((0..vertices).flat_map(|_| [0u8, 1, 0, 0]));
    let weights_offset = bin.len();
    let weights: Vec<f32> = (0..vertices)
        .flat_map(|v| {
            if v == 0 {
                [0.0, 1.0, 0.0, 0.0]
            } else {
                [1.0, 0.0, 0.0, 0.0]
            }
        })
        .collect();
    bin.extend(glb::f32_bytes(&weights));
    let document = json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": index_offset},
            {"buffer": 0, "byteOffset": index_offset, "byteLength": indices.len() * 2},
            {"buffer": 0, "byteOffset": joints_offset, "byteLength": vertices * 4},
            {"buffer": 0, "byteOffset": weights_offset, "byteLength": vertices * 16},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": vertices, "type": "VEC3",
             "min": [-0.5, 0.0, -0.5], "max": [0.5, 1.0, 0.5]},
            {"bufferView": 1, "componentType": 5123, "count": indices.len(), "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5121, "count": vertices, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5126, "count": vertices, "type": "VEC4"},
        ],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3},
            "indices": 1,
        }]}],
        "skins": [{"joints": [1, 2]}],
        "nodes": [
            {"mesh": 0, "skin": 0},
            {"name": "root", "children": [2]},
            {"name": "tip", "translation": [0.0, 1.0, 0.0]},
        ],
        "scenes": [{"nodes": [0, 1]}],
        "scene": 0,
    });
    glb::container(&document.to_string(), Some(&bin))
}

// A two-wide Adobe Cube LUT that pulls each color `warmth` toward orange.
fn lut(warmth: f32) -> String {
    let mut text = String::from("LUT_3D_SIZE 2\n");
    for b in [0.0, 1.0] {
        for g in [0.0, 1.0] {
            for r in [0.0f32, 1.0] {
                let red = (r + warmth).min(1.0);
                let blue = (b - warmth).max(0.0);
                writeln!(text, "{red} {g} {blue}").expect("write to a String");
            }
        }
    }
    text
}

// A 16x8 Radiance panorama that fades from `zenith` at the top to a dim
// ground at the bottom.
fn sky(zenith: [f32; 3]) -> Vec<u8> {
    const WIDTH: u32 = 16;
    const HEIGHT: u32 = 8;
    let mut bytes =
        format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {HEIGHT} +X {WIDTH}\n").into_bytes();
    for row in 0..HEIGHT {
        let fade = 1.0 - row as f32 / HEIGHT as f32;
        let pixel = rgbe(zenith.map(|c| 0.05 + c * fade));
        for _ in 0..WIDTH {
            bytes.extend(pixel);
        }
    }
    bytes
}

// One Radiance pixel of a color below 2.0: three 8-bit mantissas over a
// shared exponent of 1.
fn rgbe(rgb: [f32; 3]) -> [u8; 4] {
    let [r, g, b] = rgb.map(|c| u8::saturating_from(c * 128.0));
    [r, g, b, 129]
}
