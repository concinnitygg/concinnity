//! The verb that points the active camera at named parts of the world, from
//! as far off as it takes to see all of what they draw.

use std::collections::HashSet;
use std::path::Path;

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::{entry_handles, entry_type};
use concinnity_core::math::vec3::{add, cross, dot, scale, sub};
use concinnity_core::math::{flat_right, forward};
use concinnity_engine::components::Camera3D;
use concinnity_engine::ecs::World;
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_engine::render::drawn_bounds::{Drawn, WorldBox};
use concinnity_host::thread::asset_id;
use serde_json::{Value, json};

use super::camera::{clamp_pitch, cut_to};
use crate::api::call::Call;
use crate::api::handoff::render_handoff;
use crate::api::topic::Topic;
use crate::api::verb::{Access, Args, Kind, Reply, Verb, optional, required};

// The room left around what is framed, as a share of its size.
const MARGIN: f32 = 0.1;

// The least half size a box is framed at, so a flat or tiny one is not seen
// from inside the near plane.
const LEAST_HALF: f32 = 0.05;

// The width over the height assumed of a backend with no window.
const NO_WINDOW_ASPECT: f32 = 16.0 / 9.0;

pub(in crate::api) const VERBS: &[Verb] = &[Verb {
    name: "camera-frame",
    topic: Topic::Camera,
    description: "Point the active camera at named assets, at the distance that fits everything they and their children draw.",
    access: Access::Mutating,
    params: &[
        required(
            "names",
            Kind::TextList,
            "The assets to fit: each a `$id`, or an anonymous asset's label such as `Prop#0`. A Prop that places a prefab stands for everything it places.",
        ),
        optional(
            "yaw",
            Kind::Number,
            "The yaw to look along, in radians. Defaults to zero, which looks down -Z.",
        ),
        optional(
            "pitch",
            Kind::Number,
            "The pitch to look along, in radians; negative looks down. Defaults to zero.",
        ),
        optional(
            "margin",
            Kind::Number,
            "Room to leave around them, as a share of their size. Defaults to 0.1.",
        ),
    ],
    run: camera_frame,
}];

#[derive(Debug, Clone, serde::Deserialize)]
struct Framing {
    names: Vec<String>,
    #[serde(default)]
    yaw: f32,
    #[serde(default)]
    pitch: f32,
    #[serde(default = "default_margin")]
    margin: f32,
}

fn default_margin() -> f32 {
    MARGIN
}

// What was framed, and from where.
struct Framed {
    names: Vec<String>,
    // Those asked for that draw nothing now, or name nothing.
    not_drawn: Vec<String>,
    position: [f32; 3],
    pitch: f32,
}

fn camera_frame(call: &Call<'_>, args: Args) -> Reply {
    let framing: Framing = args.parse()?;
    if framing.names.is_empty() {
        return Err("camera-frame: `names` is empty".to_string());
    }
    let yaw = framing.yaw;
    let file = call.snapshot().world_path.clone();
    let placing = file.map_or_else(HashSet::new, |file| prefab_props(&file, &framing.names));
    let framed = call.on_world(move |world, motion| {
        let framed = frame(&framing, &placing, world)?;
        *motion = None;
        Ok(framed)
    })?;
    Ok(json!({
        "framed": framed.names,
        "not_drawn": framed.not_drawn,
        "position": framed.position,
        "yaw": yaw,
        "pitch": framed.pitch,
    }))
}

// Which of `names` are a Prop that places a prefab in the world `file`
// declares. The running world keeps no trace of one: only what it placed.
fn prefab_props(file: &Path, names: &[String]) -> HashSet<String> {
    let root = crate::project::root()
        .or_else(|| file.parent().map(concinnity_host::store::source::Root::at));
    let Ok(sourced) = crate::authoring::sourced(file, root.as_ref()) else {
        return HashSet::new();
    };
    let entries: Vec<Value> = sourced.into_iter().map(|s| s.entry).collect();
    entry_handles(&entries)
        .into_iter()
        .zip(&entries)
        .filter(|(_, entry)| entry_type(entry) == Some(RegisteredType::Prop))
        .filter(|(_, entry)| {
            entry["args"]["prefab"]
                .as_str()
                .is_some_and(|p| !p.is_empty())
        })
        .filter_map(|(name, _)| name.filter(|name| names.contains(name)))
        .collect()
}

// `placing` are the names that stand for what a prefab placed.
fn frame(
    framing: &Framing,
    placing: &HashSet<String>,
    world: &mut World,
) -> Result<Framed, String> {
    let Some(fov_y) = world.query::<Camera3D>().next().map(|c| c.fov_y_degrees) else {
        return Err("camera-frame: no Camera3D in world".to_string());
    };
    let drawn: Vec<(&String, Vec<Drawn>)> = framing
        .names
        .iter()
        .map(|name| {
            let drawn = assets(name, placing.contains(name))
                .into_iter()
                .map(|id| Drawn::of(world, id))
                .collect();
            (name, drawn)
        })
        .collect();

    let Some(backend) = render_handoff(world).backend else {
        return Err("camera-frame: nothing is rendering".to_string());
    };
    let (width, height) = backend.window().logical_size();
    let aspect = if width > 0.0 && height > 0.0 {
        width / height
    } else {
        NO_WINDOW_ASPECT
    };
    let scene = backend
        .scene()
        .ok_or("camera-frame: the renderer holds no scene")?;
    let mut bounds: Option<WorldBox> = None;
    let (mut names, mut not_drawn) = (Vec::new(), Vec::new());
    for (name, drawn) in drawn {
        let own = drawn.iter().filter_map(|d| d.world_bounds(scene));
        match own.reduce(union) {
            Some(own) => {
                bounds = Some(bounds.map_or(own, |all| union(all, own)));
                names.push(name.clone());
            }
            None => not_drawn.push(name.clone()),
        }
    }
    let bounds =
        bounds.ok_or_else(|| format!("camera-frame: nothing drawn by {}", not_drawn.join(", ")))?;

    let pitch = clamp_pitch(framing.pitch);
    let margin = framing.margin.max(0.0);
    let position = fit(bounds, (framing.yaw, pitch), (fov_y, aspect), margin);
    cut_to("camera-frame", world, (position, framing.yaw, pitch))?;
    Ok(Framed {
        names,
        not_drawn,
        position,
        pitch,
    })
}

// The assets `name` stands for: its own, or for a Prop that `places` a prefab,
// those the build named after it.
fn assets(name: &str, places: bool) -> Vec<AssetId> {
    if !places {
        return asset_id::lookup(name).into_iter().collect();
    }
    let placed = format!("{name}_");
    asset_id::name_table()
        .iter()
        .filter(|other| other.starts_with(&placed))
        .filter_map(|other| asset_id::lookup(other))
        .collect()
}

fn union(a: WorldBox, b: WorldBox) -> WorldBox {
    (
        std::array::from_fn(|axis| a.0[axis].min(b.0[axis])),
        std::array::from_fn(|axis| a.1[axis].max(b.1[axis])),
    )
}

// Where a camera looking along `yaw` and `pitch` at the middle of `bounds`
// sees all eight corners with `margin` to spare, given its vertical field of
// view in degrees and the view's width over its height.
fn fit(
    (min, max): WorldBox,
    (yaw, pitch): (f32, f32),
    (fov_y, aspect): (f32, f32),
    margin: f32,
) -> [f32; 3] {
    let ahead = forward(yaw, pitch);
    let right = flat_right(yaw);
    let up = cross(right, ahead);
    let tan_y = (fov_y.clamp(1.0, 170.0).to_radians() * 0.5).tan();
    let tan_x = tan_y * aspect;

    let center = scale(add(min, max), 0.5);
    let half = scale(sub(max, min), 0.5).map(|h| h.max(LEAST_HALF) * (1.0 + margin));
    let distance = (0..8u8)
        .map(|corner| {
            let side = |axis: u8| if corner >> axis & 1 == 0 { -1.0 } else { 1.0 };
            let at = [half[0] * side(0), half[1] * side(1), half[2] * side(2)];
            let across = (dot(at, right).abs() / tan_x).max(dot(at, up).abs() / tan_y);
            across - dot(at, ahead)
        })
        .fold(0.0, f32::max);
    sub(center, scale(ahead, distance))
}

#[cfg(test)]
mod tests {
    use concinnity_engine::components::{Hidden, InstanceTransform, InstancedProp};
    use concinnity_engine::ecs::MeshHandle;
    use concinnity_engine::render::backend::recording::recording_backend;
    use concinnity_engine::render::draw_list::LoadedMesh;
    use concinnity_engine::render::world_load::prop_draws::{PropDrawInputs, assemble_prop_draws};
    use concinnity_host::thread::ThreadBound;
    use concinnity_runtime::ActiveRenderBackend;
    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::verbs::testing::Engine;

    // A 90 degree camera in a world that draws a two-unit cube at x = 10 as
    // `crate` and another at x = -10 as `stall_roof`, InstancedProps whose
    // entities went when they were baked. `lamp` is there and draws nothing.
    #[expect(
        clippy::default_trait_access,
        reason = "the maps are hashbrown's, which this crate does not depend on"
    )]
    fn drawing() -> Engine {
        let mut world = World::new();
        world.add_component(Camera3D {
            fov_y_degrees: 90.0,
            near: 0.05,
            view_distance: None,
            view_matrix: [[0.0; 4]; 4],
            position: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            up: [0.0, 1.0, 0.0],
            controller: None,
        });
        asset_id::begin_build();
        world.push_identified(asset_id::intern("lamp"), Hidden);
        for (name, x) in [("crate", 10.0), ("stall_roof", -10.0)] {
            let cube = InstancedProp {
                mesh: Some(MeshHandle::new(0)),
                instances: vec![InstanceTransform {
                    position: [x, 0.0, 0.0],
                    rotation_deg: [0.0; 3],
                    scale: [1.0; 3],
                }],
                ..InstancedProp::default()
            };
            world.push_identified(asset_id::intern(name), cube);
        }
        let cube = LoadedMesh {
            vertices: Vec::new(),
            indices: Vec::new(),
            lod_alternates: Vec::new(),
            bounds: Some(([-1.0; 3], [1.0; 3])),
            counts: Some((8, 36)),
        };
        let inputs = PropDrawInputs {
            model_map: &Default::default(),
            mesh_geometry: &[cube],
            room_geometry: &[],
            terrains: &[],
            texture_count: 0,
            material_map: &Default::default(),
        };
        assemble_prop_draws(&mut world.context(), inputs, &mut Vec::new()).unwrap();
        let (_, backend) = recording_backend();
        world.insert_resource(ActiveRenderBackend::new(ThreadBound::new(Box::new(
            backend.with_scene(),
        ))));
        Engine::new(world)
    }

    fn camera(engine: &Engine) -> ([f32; 3], f32, f32) {
        let camera = engine.world.query::<Camera3D>().next().unwrap();
        (camera.position, camera.yaw, camera.pitch)
    }

    #[test]
    fn the_camera_backs_off_until_the_whole_draw_fits() {
        let mut engine = drawing();
        let reply = engine
            .call(
                "camera-frame",
                &json!({ "names": ["crate", "lamp", "gone"], "margin": 0.0 }),
            )
            .unwrap();
        assert_eq!(reply["framed"], json!(["crate"]));
        assert_eq!(reply["not_drawn"], json!(["lamp", "gone"]));
        // The near face is one unit up from the middle, so at 90 degrees it
        // fills the height from one unit off.
        let (position, yaw, pitch) = camera(&engine);
        assert!((position[2] - 2.0).abs() < 1e-4, "{position:?}");
        assert_eq!((position[0], yaw, pitch), (10.0, 0.0, 0.0));
    }

    #[test]
    fn several_names_are_framed_together_and_a_prefab_by_its_prop() {
        let mut engine = drawing();
        let framing = Framing {
            names: vec!["crate".into(), "stall".into()],
            yaw: 0.0,
            pitch: -9.0,
            margin: MARGIN,
        };
        let tree = TempTree::new();
        let app = tree.write(
            "app.jsonl",
            "[\"Prop\",{\"$id\":\"stall\",\"prefab\":\"booth\"}]\n[\"Prop\",{\"$id\":\"crate\"}]\n",
        );
        let placing = prefab_props(&app, &framing.names);
        assert_eq!(placing, HashSet::from(["stall".to_string()]));
        let framed = frame(&framing, &placing, &mut engine.world).unwrap();
        assert_eq!(framed.names, ["crate", "stall"]);
        let (position, _, pitch) = camera(&engine);
        assert!(position[0].abs() < 1e-3, "between the two: {position:?}");
        // Half their width and its margin, 12.1 units, fills a 16:9 view from
        // 12.1 / (16 / 9) off their top, which is 1.1 up.
        assert!((position[1] - 7.9).abs() < 0.05, "above them: {position:?}");
        assert!(pitch > -std::f32::consts::FRAC_PI_2, "never straight down");
        // A name that is no such Prop's does not stand for `stall_roof`.
        let framed = frame(&framing, &HashSet::new(), &mut engine.world).unwrap();
        assert_eq!(framed.not_drawn, ["stall"]);
    }

    #[test]
    fn nothing_drawn_is_refused_and_leaves_the_camera() {
        let mut engine = drawing();
        let before = camera(&engine);
        let refused = engine.call("camera-frame", &json!({ "names": ["lamp"] }));
        assert_eq!(refused.unwrap_err(), "camera-frame: nothing drawn by lamp");
        assert!(
            engine
                .call("camera-frame", &json!({ "names": [] }))
                .is_err()
        );
        assert_eq!(camera(&engine), before);
    }
}
