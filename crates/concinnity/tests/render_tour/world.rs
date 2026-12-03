//! The world the tour drives: one of each optional render feature, written
//! into the project directory the app runs in.

use std::fmt::Write as _;

use concinnity_testing::TempTree;

use crate::files::{self, Version};

// A sphere ringed by a torus: the raymarched surface.
const ORB: &str = "static const float3 ORB_CENTER = float3(-2.5, 1.2, 0.0);
float map(float3 p, SdfParams q, float t)
{
    float3 local = p - ORB_CENTER;
    return min(sdSphere(local, 0.45), sdTorus(local, float2(0.75, 0.12)));
}
SdfSurface shade(float3 p, float3 n, SdfParams q, float t, float2 uv)
{
    SdfSurface s;
    s.albedo = float3(0.9, 0.9, 0.92);
    s.roughness = 0.15;
    s.metallic = 1.0;
    s.emissive = float3(0.0, 0.0, 0.0);
    s.transmitted = float3(0.0, 0.0, 0.0);
    return s;
}
";

// A ball of glowing haze that thins toward its edge: the raymarched volume.
const HAZE: &str = "static const float3 HAZE_CENTER = float3(2.5, 1.5, -2.0);
VolumeSample sampleVolume(float3 p, SdfParams q, float t)
{
    float falloff = saturate(1.0 - length(p - HAZE_CENTER) / 1.1);
    VolumeSample v;
    v.density = 2.0 * falloff;
    v.scattering = float3(0.9, 0.9, 1.0);
    v.emission = float3(0.08, 0.03, 0.0) * falloff;
    return v;
}
";

// A sunlit, fogged stone floor with a pool, glass, a decal, sparks, point and
// spot lights, the two distance fields, and a swaying, bulging skinned column.
const SCENE: &str = r#"["Window",{"title":"Render tour","width":1280,"height":720,"resizable":true}]
["Camera3D",{"position":[0.0,2.2,9.0],"pitch":-0.14,"fov_y_degrees":55.0,"near":0.05}]
["DirectionalLight",{"direction":[-0.4,0.7,0.5],"color":[1.0,0.95,0.86],"intensity":4.0,"cast_shadows":true}]
["Atmosphere",{}]
["VolumetricFog",{"density":0.03,"height_falloff":0.35,"max_distance":60.0}]
["PointLight",{"position":[2.5,1.2,1.5],"color":[1.0,0.6,0.3],"intensity":6.0,"range":6.0}]
["SpotLight",{"position":[-3.0,4.0,3.0],"direction":[0.4,-1.0,-0.4],"intensity":20.0,"range":12.0,"inner_angle":20.0,"outer_angle":30.0,"cast_shadows":true}]
["ProceduralMesh",{"$id":"slab","generator":"box","half_extents":[12.0,0.1,12.0]}]
["ProceduralMesh",{"$id":"block","generator":"box","half_extents":[0.5,0.5,0.5]}]
["Material",{"$id":"stone","roughness":0.85,"tint":[0.55,0.53,0.5]}]
["Material",{"$id":"painted","roughness":0.4,"tint":[0.2,0.35,0.7]}]
["Material",{"$id":"bronze","roughness":0.35,"metallic":1.0,"tint":[0.8,0.55,0.3]}]
["Prop",{"mesh":"slab","material":"stone","position":[0.0,-0.1,0.0]}]
["Prop",{"mesh":"block","material":"painted","position":[-1.2,0.5,-3.0],"rotation_deg":[0.0,30.0,0.0]}]
["WaterSurface",{"center":[5.0,0.02,3.0],"extent":[2.0,2.0],"subdivisions":32}]
["SdfVolume",{"center":[-2.5,1.2,0.0],"fragment_shader":"shaders/orb.hlsl","cast_shadows":true}]
["SdfVolume",{"center":[2.5,1.5,-2.0],"extent":[1.2,1.2,1.2],"fragment_shader":"shaders/haze.hlsl","volumetric":true}]
["GlassPanel",{"center":[0.0,1.2,2.0],"half_size":[1.2,1.0],"opacity":0.35}]
["Decal",{"position":[0.0,0.0,3.5],"size":[2.0,0.5,2.0],"tint":[0.6,0.2,0.1,0.8]}]
["ParticleEmitter",{"position":[2.5,0.2,2.0],"spawn_rate":48.0}]
"#;

// The column: its joints' spacing, the rings of vertices each segment spans,
// and its half-width.
const JOINTS: usize = 3;
const JOINT_SPACING: f32 = 0.8;
const RINGS_PER_SEGMENT: usize = 4;
const HALF_WIDTH: f32 = 0.18;
const SWAY_DEGREES: f32 = 18.0;
// How far the column's morph target pushes each vertex out, as a fraction of
// its offset from the axis.
const BULGE: f32 = 0.6;

/// The world written into a project.
pub(crate) struct Written {
    /// The world's file name, relative to the project.
    pub(crate) file: &'static str,
    /// An asset name only this run's world declares, by which the test knows
    /// the app answering is the one it started.
    pub(crate) marker: String,
}

/// Write the world and its shaders into `project`.
pub(crate) fn write(project: &TempTree) -> Written {
    let marker = format!("render_tour_{}", std::process::id());
    project.write("shaders/orb.hlsl", ORB);
    project.write("shaders/haze.hlsl", HAZE);
    files::write(project, Version::Initial);
    project.write(
        "world.jsonl",
        format!(
            "{}{SCENE}{}[\"Material\",{{\"$id\":\"{marker}\"}}]\n",
            files::ENTRIES,
            column()
        ),
    );
    Written {
        file: "world.jsonl",
        marker,
    }
}

// The skinned column, which sways and bulges, and its clip, one JSONL entry
// each.
fn column() -> String {
    let rings = JOINTS * RINGS_PER_SEGMENT + 1;
    let corners = [
        [-HALF_WIDTH, -HALF_WIDTH],
        [HALF_WIDTH, -HALF_WIDTH],
        [HALF_WIDTH, HALF_WIDTH],
        [-HALF_WIDTH, HALF_WIDTH],
    ];
    let mut vertices = Vec::new();
    let mut bulge = Vec::new();
    for ring in 0..rings {
        let along = ring as f32 / RINGS_PER_SEGMENT as f32;
        let lower = (ring / RINGS_PER_SEGMENT).min(JOINTS - 1);
        let upper = (lower + 1).min(JOINTS - 1);
        let blend = along - lower as f32;
        for [x, z] in corners {
            bulge.push(format!(
                r#"{{"position":[{},0,{}],"normal":[0,0,0]}}"#,
                x * BULGE,
                z * BULGE
            ));
            vertices.push(format!(
                r#"{{"pos":[{x},{},{z}],"joints":[{lower},{upper},0,0],"weights":[{},{blend},0,0]}}"#,
                along * JOINT_SPACING,
                1.0 - blend,
            ));
        }
    }
    let mut indices = Vec::new();
    for ring in 0..rings - 1 {
        for side in 0..4 {
            let a = ring * 4 + side;
            let b = ring * 4 + (side + 1) % 4;
            indices.extend([a, b, a + 4, b, b + 4, a + 4]);
        }
    }
    let skeleton: Vec<String> = (0..JOINTS)
        .map(|joint| {
            let rise = if joint == 0 { 0.0 } else { JOINT_SPACING };
            let parent = joint
                .checked_sub(1)
                .map_or_else(|| "-1".to_owned(), |p| p.to_string());
            format!(r#"{{"name":"joint{joint}","parent":{parent},"translation":[0,{rise},0]}}"#)
        })
        .collect();
    let tracks: Vec<String> = (1..JOINTS)
        .map(|joint| {
            let lean = if joint % 2 == 0 {
                SWAY_DEGREES
            } else {
                -SWAY_DEGREES
            };
            let key =
                |time: f32, roll: f32| format!(r#"{{"time":{time},"rotation_deg":[0,0,{roll}]}}"#);
            format!(
                r#"{{"joint":{joint},"keyframes":[{},{},{}]}}"#,
                key(0.0, lean),
                key(1.0, -lean),
                key(2.0, lean)
            )
        })
        .collect();

    let mut out = String::new();
    writeln!(
        out,
        r#"["SkinnedMesh",{{"$id":"column","material":"bronze","position":[0,0,-2],"scale":[1,1,1],"skeleton":[{}],"vertices":[{}],"indices":{indices:?},"morph_target_names":["bulge"],"morph_deltas":[{}]}}]"#,
        skeleton.join(","),
        vertices.join(","),
        bulge.join(","),
    )
    .expect("write to a String");
    writeln!(
        out,
        r#"["Animation",{{"target":"column","duration":2.0,"looping":true,"tracks":[{}],"morph_track":[{{"time":0,"weights":[0]}},{{"time":1,"weights":[1]}},{{"time":2,"weights":[0]}}]}}]"#,
        tracks.join(",")
    )
    .expect("write to a String");
    out
}
