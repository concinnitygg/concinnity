//! The verbs applied against the render backend: runtime decals and particle
//! emitters, a screenshot of the last presented frame or a burst of
//! consecutive ones, a window resize, the GPU cull's status readback, and which
//! passes the last frame ran and why. Each runs once a backend is parked, so
//! one sent before the render loop starts waits for it.
//!
//! `decal-add` and `emitter-add` answer with the stable slot index the matching
//! remove takes. Their fields mirror the `Decal` and `ParticleEmitter` assets.

use std::path::Path;

use concinnity_engine::components::{ParticleEmitter, Vocabulary, WindowMode};
use concinnity_engine::gfx::render_types::NO_ALBEDO_SLOT;
use concinnity_engine::launch::{DEFAULT_SCREENSHOTS_DIR, LaunchRequest};
use concinnity_engine::protocol::{FrameCaptureRequest, UiHidden};
use concinnity_engine::render::decal::{self, DecalRecord};
use concinnity_engine::render::particles::ParticleEmitterRecord;
use concinnity_engine::render::render_graph::{Layer, PassDecisions};
use concinnity_engine::render::world_load::source_maps::TextureNameSlots;
use concinnity_host::store::links::ShotFolders;
use concinnity_host::store::paths::StateTree;
use concinnity_host::thread::asset_id;
use serde_json::{Value, json};

use crate::api::call::{Call, READBACK_TIMEOUT, REPLY_TIMEOUT};
use crate::api::topic::Topic;
use crate::api::verb::{Access, Args, Kind, Reply, Verb, optional, required};

pub(in crate::api) const VERBS: &[Verb] = &[
    Verb {
        name: "decal-add",
        topic: Topic::World,
        description: "Place a decal in the running world and return the slot id that removes it.",
        access: Access::Mutating,
        params: &[
            optional(
                "texture",
                Kind::TextOrNull,
                "Texture asset name; omit for a decal of the tint alone.",
            ),
            optional(
                "position",
                Kind::Vec3,
                "World-space position. Defaults to the origin.",
            ),
            optional(
                "rotation_deg",
                Kind::Vec3,
                "Euler rotation in degrees. Defaults to no rotation.",
            ),
            optional(
                "size",
                Kind::Vec3,
                "Projection box extents. Defaults to one unit on each axis.",
            ),
            optional(
                "tint",
                Kind::Vec4,
                "Linear RGBA tint. Defaults to opaque white.",
            ),
        ],
        run: decal_add,
    },
    Verb {
        name: "decal-remove",
        topic: Topic::World,
        description: "Remove a decal previously placed by decal-add.",
        access: Access::Mutating,
        params: &[required(
            "id",
            Kind::Count,
            "Slot id returned by decal-add.",
        )],
        run: decal_remove,
    },
    Verb {
        name: "emitter-add",
        topic: Topic::World,
        description: "Place a particle emitter in the running world and return the slot id that removes it. An omitted parameter takes the `ParticleEmitter` asset's default.",
        access: Access::Mutating,
        params: &[
            optional(
                "texture",
                Kind::TextOrNull,
                "Particle texture asset name; omit for the built-in texture.",
            ),
            optional(
                "position",
                Kind::Vec3,
                "World-space position. Defaults to the origin.",
            ),
            optional("direction", Kind::Vec3, "Emission direction."),
            optional(
                "spread_deg",
                Kind::Number,
                "Cone half-angle around the direction, in degrees.",
            ),
            optional(
                "speed_min",
                Kind::Number,
                "Lower bound of the initial particle speed.",
            ),
            optional(
                "speed_max",
                Kind::Number,
                "Upper bound of the initial particle speed.",
            ),
            optional(
                "lifetime_min",
                Kind::Number,
                "Lower bound of the particle lifetime, in seconds.",
            ),
            optional(
                "lifetime_max",
                Kind::Number,
                "Upper bound of the particle lifetime, in seconds.",
            ),
            optional(
                "gravity",
                Kind::Vec3,
                "Constant acceleration applied to every particle.",
            ),
            optional("spawn_rate", Kind::Number, "Particles emitted per second."),
            optional(
                "max_particles",
                Kind::Count,
                "Ceiling on live particles for this emitter.",
            ),
            optional("size_start", Kind::Number, "Particle size at birth."),
            optional("size_end", Kind::Number, "Particle size at death."),
            optional("color_start", Kind::Vec4, "Linear RGBA color at birth."),
            optional("color_end", Kind::Vec4, "Linear RGBA color at death."),
        ],
        run: emitter_add,
    },
    Verb {
        name: "emitter-remove",
        topic: Topic::World,
        description: "Remove a particle emitter previously placed by emitter-add.",
        access: Access::Mutating,
        params: &[required(
            "id",
            Kind::Count,
            "Slot id returned by emitter-add.",
        )],
        run: emitter_remove,
    },
    Verb {
        name: "screenshot",
        topic: Topic::Rendering,
        description: "Capture the next frame drawn to a PNG file, the same frame on every graphics API.",
        access: Access::Mutating,
        params: &[
            required(
                "path",
                Kind::Name,
                "Destination PNG path (.png); a missing directory is created.",
            ),
            optional(
                "ui",
                Kind::Flag,
                "Whether the HUD and the screens are drawn in the picture. Defaults to true.",
            ),
        ],
        run: screenshot,
    },
    Verb {
        name: "screenshot-burst",
        topic: Topic::Rendering,
        description: "Capture consecutive frames, one per frame with none skipped, to numbered PNG files and return each file with the frame index it was asked on.",
        access: Access::Mutating,
        params: &[
            required(
                "dir",
                Kind::Name,
                "Directory the PNGs are written to, created if absent.",
            ),
            optional(
                "count",
                Kind::Count,
                "Frames to capture, 1 to 64. Defaults to 16, two TAA jitter cycles.",
            ),
            optional(
                "prefix",
                Kind::Name,
                "File basename; frame i is `<prefix>_<i>.png`. Defaults to 'frame'.",
            ),
        ],
        run: screenshot_burst,
    },
    Verb {
        name: "window-size",
        topic: Topic::Rendering,
        description: "Resize the window's content area, the way dragging its edge does. A borderless or fullscreen window keeps the display's size and ignores it.",
        access: Access::Mutating,
        params: &[
            required("width", Kind::Count, "Width in logical units, 1 to 16384."),
            required(
                "height",
                Kind::Count,
                "Height in logical units, 1 to 16384.",
            ),
        ],
        run: window_size,
    },
    Verb {
        name: "window-mode",
        topic: Topic::Rendering,
        description: "Present the window as a desktop window, a borderless window filling the display, or exclusive fullscreen, the way the settings menu's window mode does, without persisting it.",
        access: Access::Mutating,
        params: &[required(
            "mode",
            Kind::Choice(WindowMode::VARIANTS),
            "Window mode.",
        )],
        run: window_mode,
    },
    Verb {
        name: "cull-status",
        topic: Topic::Performance,
        description: "Read the GPU cull's per-object status buffer back and report how many objects were drawn, frustum-culled, Hi-Z-rejected, or redrawn by the disocclusion pass.",
        access: Access::ReadOnly,
        params: &[],
        run: cull_status,
    },
    Verb {
        name: "passes",
        topic: Topic::Performance,
        description: "List every render graph pass with whether the last frame ran it, and the layer and condition that decided it.",
        access: Access::ReadOnly,
        params: &[],
        run: passes,
    },
];

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default)]
struct DecalAdd {
    texture: Option<String>,
    position: [f32; 3],
    rotation_deg: [f32; 3],
    size: [f32; 3],
    tint: [f32; 4],
}

impl Default for DecalAdd {
    fn default() -> Self {
        Self {
            texture: None,
            position: [0.0; 3],
            rotation_deg: [0.0; 3],
            size: [1.0; 3],
            tint: [1.0; 4],
        }
    }
}

// The emitter's tunables are the `ParticleEmitter` asset's own fields, defaults
// included; only the texture is named rather than cooked.
#[derive(serde::Deserialize)]
struct EmitterAdd {
    #[serde(default)]
    texture: Option<String>,
    #[serde(flatten)]
    emitter: ParticleEmitter,
}

#[derive(serde::Deserialize)]
struct Slot {
    id: usize,
}

#[derive(serde::Deserialize)]
struct Screenshot {
    path: String,
    #[serde(default = "default_ui")]
    ui: bool,
}

const fn default_ui() -> bool {
    true
}

#[derive(serde::Deserialize)]
struct WindowModeArgs {
    mode: WindowMode,
}

#[derive(serde::Deserialize)]
struct WindowSize {
    width: u32,
    height: u32,
}

const MAX_WINDOW_SIDE: u32 = 16384;

#[derive(serde::Deserialize)]
struct ScreenshotBurst {
    dir: String,
    #[serde(default = "default_burst_count")]
    count: usize,
    #[serde(default = "default_burst_prefix")]
    prefix: String,
}

const MAX_BURST: usize = 64;

// How many frames a capture without the UI draws first, so the world a screen
// covered until then has settled in it.
const BARE_SETTLE_FRAMES: usize = 32;

fn default_burst_count() -> usize {
    16
}

fn default_burst_prefix() -> String {
    "frame".to_string()
}

fn decal_add(call: &Call<'_>, args: Args) -> Reply {
    let decal: DecalAdd = args.parse()?;
    let id = call.on_backend(REPLY_TIMEOUT, move |backend, slots| {
        let slot = decal_texture_slot(decal.texture.as_deref(), slots)?;
        backend
            .add_decal(decal_record(&decal, slot)?)
            .map_err(|e| e.to_string())
    })?;
    Ok(json!({ "id": id }))
}

fn decal_remove(call: &Call<'_>, args: Args) -> Reply {
    let Slot { id } = args.parse()?;
    call.on_backend(REPLY_TIMEOUT, move |backend, _| {
        backend.remove_decal(id).map_err(|e| e.to_string())
    })?;
    Ok(json!({ "removed": true }))
}

fn emitter_add(call: &Call<'_>, args: Args) -> Reply {
    let EmitterAdd { texture, emitter } = args.parse()?;
    let id = call.on_backend(REPLY_TIMEOUT, move |backend, slots| {
        let slot = texture_slot(texture.as_deref(), slots)?;
        backend
            .add_emitter(ParticleEmitterRecord::new(&emitter, slot))
            .map_err(|e| e.to_string())
    })?;
    Ok(json!({ "id": id }))
}

fn emitter_remove(call: &Call<'_>, args: Args) -> Reply {
    let Slot { id } = args.parse()?;
    call.on_backend(REPLY_TIMEOUT, move |backend, _| {
        backend.remove_emitter(id).map_err(|e| e.to_string())
    })?;
    Ok(json!({ "removed": true }))
}

// The path is checked and written as the same trimmed value.
fn screenshot(call: &Call<'_>, args: Args) -> Reply {
    let Screenshot { path, ui } = args.parse()?;
    let path = path.trim().to_string();
    let is_png = Path::new(&path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("png"));
    if !is_png {
        return Err("screenshot: 'path' must end in .png".to_string());
    }
    if !ui {
        return capture_without_ui(call, path).map(|saved| json!({ "path": saved }));
    }
    let shot = capture_frames(call, vec![path])?;
    let saved = shot.into_iter().next().map(|(_, path)| path);
    Ok(json!({ "path": saved }))
}

// Capture a frame to `path` with no UI in it. A screen may have covered the
// world until now, which is then not drawn at all, so a few frames are drawn
// without the UI first for the passes that build over frames to settle. The
// captured frame takes the request from the world, as it takes a scheduled
// screenshot's, and the frame after it waits for the file.
fn capture_without_ui(call: &Call<'_>, path: String) -> Result<String, String> {
    clear_for_capture(call, std::slice::from_ref(&path))?;
    call.on_world(|world, _| {
        world.insert_resource(UiHidden);
        Ok(())
    })?;
    let captured = capture_bare(call, path.clone());
    call.on_world(|world, _| {
        world.remove_resource::<UiHidden>();
        Ok(())
    })?;
    captured?;
    written(path)
}

// The frames of a capture without the UI, drawn while the UI is hidden.
fn capture_bare(call: &Call<'_>, path: String) -> Result<(), String> {
    call.on_backend_frames(BARE_SETTLE_FRAMES, READBACK_TIMEOUT, |_, _| Ok(()))?;
    call.on_world(move |world, _| {
        world.insert_resource(FrameCaptureRequest { path, hud: false });
        Ok(())
    })?;
    call.on_backend_frames(2, READBACK_TIMEOUT, |backend, index| {
        if index == 1 {
            backend.finish_captures();
        }
        Ok(())
    })?;
    Ok(())
}

fn written(path: String) -> Result<String, String> {
    if Path::new(&path).is_file() {
        Ok(path)
    } else {
        Err(format!("screenshot: {path} was not written (see the log)"))
    }
}

// One capture per frame, so the files cover every jitter phase in order. The
// frame index is the counter `state` reports when the capture was asked for.
fn screenshot_burst(call: &Call<'_>, args: Args) -> Reply {
    let burst: ScreenshotBurst = args.parse()?;
    let shots = capture_frames(call, burst_paths(&burst)?)?;
    let frames: Vec<Value> = shots
        .into_iter()
        .map(|(frame, path)| json!({ "frame": frame, "path": path }))
        .collect();
    Ok(json!({ "frames": frames }))
}

// Ask one frame after another to capture to `paths` in order, each taken by
// the next frame drawn as a frame's own capture is, then wait on the frame
// after the last for every file. Each entry is the frame a capture was asked
// on and its path.
fn capture_frames(call: &Call<'_>, paths: Vec<String>) -> Result<Vec<(u64, String)>, String> {
    clear_for_capture(call, &paths)?;
    let count = paths.len();
    let mut asked =
        call.on_backend_frames(count + 1, READBACK_TIMEOUT, move |backend, index| {
            let Some(path) = paths.get(index) else {
                backend.finish_captures();
                return Ok(None);
            };
            backend
                .request_capture(path)
                .map(|()| Some(path.clone()))
                .map_err(|e| e.to_string())
        })?;
    asked.pop();
    asked
        .into_iter()
        .filter_map(|(frame, path)| path.map(|path| (frame, path)))
        .map(|(frame, path)| written(path).map(|path| (frame, path)))
        .collect()
}

/// Check that each of `paths` may be written, then remove what is there.
pub(super) fn clear_for_capture(call: &Call<'_>, paths: &[String]) -> Result<(), String> {
    // Checked before anything is removed, as each is again before it is saved.
    let folders = call.on_world(|world, _| {
        let project = world
            .resource::<StateTree>()
            .map_or_else(Default::default, |tree| tree.content_root().to_path_buf());
        let dir = world
            .resource::<LaunchRequest>()
            .map_or(DEFAULT_SCREENSHOTS_DIR, LaunchRequest::screenshots_dir);
        Ok(ShotFolders::new(project, dir))
    })?;
    for path in paths {
        folders
            .check(Path::new(path))
            .map_err(|e| format!("screenshot: {e}"))?;
    }
    // A file left by an earlier capture would pass for this one.
    for path in paths {
        if let Err(e) = std::fs::remove_file(path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            return Err(format!("screenshot: cannot replace {path}: {e}"));
        }
    }
    Ok(())
}

fn burst_paths(burst: &ScreenshotBurst) -> Result<Vec<String>, String> {
    if !(1..=MAX_BURST).contains(&burst.count) {
        return Err(format!(
            "screenshot-burst: 'count' must be 1 to {MAX_BURST}"
        ));
    }
    let prefix = burst.prefix.trim();
    if prefix.contains(['/', '\\']) {
        return Err("screenshot-burst: 'prefix' must be a file name".to_string());
    }
    let dir = Path::new(burst.dir.trim());
    Ok((0..burst.count)
        .map(|i| {
            dir.join(format!("{prefix}_{i:02}.png"))
                .display()
                .to_string()
        })
        .collect())
}

/// Refuse a window size no display has, for the tool named `tool`.
pub(in crate::api) fn check_window_size(tool: &str, width: u32, height: u32) -> Result<(), String> {
    let side = 1..=MAX_WINDOW_SIDE;
    if side.contains(&width) && side.contains(&height) {
        Ok(())
    } else {
        Err(format!(
            "{tool}: 'width' and 'height' must be 1 to {MAX_WINDOW_SIDE}"
        ))
    }
}

fn window_size(call: &Call<'_>, args: Args) -> Reply {
    let WindowSize { width, height } = args.parse()?;
    check_window_size("window-size", width, height)?;
    call.on_backend(REPLY_TIMEOUT, move |backend, _| {
        backend.window_mut().set_window_size(width, height);
        Ok(())
    })?;
    Ok(json!({ "width": width, "height": height }))
}

fn window_mode(call: &Call<'_>, args: Args) -> Reply {
    let WindowModeArgs { mode } = args.parse()?;
    call.on_backend(REPLY_TIMEOUT, move |backend, _| {
        backend.window_mut().set_window_mode(mode);
        Ok(())
    })?;
    Ok(json!({ "mode": mode.as_str() }))
}

fn cull_status(call: &Call<'_>, _: Args) -> Reply {
    let raw = call.on_backend(READBACK_TIMEOUT, |backend, _| {
        backend.read_cull_status().map_err(|e| e.to_string())
    })?;
    Ok(cull_status_reply(&raw))
}

// The outcome histogram of one cull-status readback, plus the two derived
// numbers a Hi-Z A/B compares: everything the cull let through, and everything
// the Hi-Z test rejected across both phases.
fn cull_status_reply(raw: &[u32]) -> Value {
    let c = concinnity_engine::gfx::cull_status::tally(raw);
    json!({
        "objects": c.total(),
        "drawn": c.drawn,
        "frustum_culled": c.frustum_culled,
        "hiz_candidate": c.hiz_candidate,
        "hiz_culled": c.hiz_culled,
        "redrawn": c.redrawn,
        "unknown": c.unknown,
        "visible": c.visible(),
        "hiz_rejected": c.hiz_rejected(),
    })
}

fn passes(call: &Call<'_>, _: Args) -> Reply {
    let decisions = call.on_backend(REPLY_TIMEOUT, |backend, _| {
        let scene = backend
            .scene()
            .ok_or_else(|| "passes: the backend plans no frames".to_string())?;
        scene
            .planner
            .passes()
            .copied()
            .ok_or_else(|| "passes: no frame has finished yet".to_string())
    })?;
    Ok(passes_reply(&decisions))
}

// One row per pass. A pass that runs has no layer; one that does not names the
// layer that turned it off and the condition it failed.
fn passes_reply(decisions: &PassDecisions) -> Value {
    let rows: Vec<Value> = decisions
        .iter()
        .map(|(pass, decision)| {
            json!({
                "pass": pass.name(),
                "runs": decision.runs,
                "layer": decision.reason.layer().map(Layer::name),
                "reason": decision.reason.to_string(),
            })
        })
        .collect();
    json!({ "passes": rows })
}

fn decal_record(decal: &DecalAdd, texture_slot: usize) -> Result<DecalRecord, String> {
    let model = decal::decal_model_matrix(decal.position, decal.rotation_deg, decal.size);
    let inv_model =
        decal::invert_decal_model(model).ok_or_else(|| "decal-add: degenerate size".to_string())?;
    Ok(DecalRecord {
        model,
        inv_model,
        texture_slot,
        tint: decal.tint,
    })
}

// The slot a decal's texture name reads. No name reads the pool's white
// fallback, so the tint alone shows.
fn decal_texture_slot(
    texture: Option<&str>,
    slots: Option<&TextureNameSlots>,
) -> Result<usize, String> {
    match texture {
        None => Ok(NO_ALBEDO_SLOT),
        named => texture_slot(named, slots),
    }
}

// A texture asset name's slot in the live pool. No name is slot 0; a name
// that does not resolve is an error rather than a silent fallback. Names
// resolve through the table graphics init parks under `cn run -f`.
fn texture_slot(texture: Option<&str>, slots: Option<&TextureNameSlots>) -> Result<usize, String> {
    let Some(name) = texture else {
        return Ok(0);
    };
    let id =
        asset_id::lookup(name).ok_or_else(|| format!("texture '{name}' not found in interner"))?;
    let slots = slots.ok_or_else(|| {
        "texture-name resolution requires cn run -f (texture-name slots not captured)".to_string()
    })?;
    slots
        .0
        .get(&id)
        .copied()
        .ok_or_else(|| format!("texture '{name}' is not in the live texture pool"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::verbs::testing::Engine;
    use crate::test_support;
    use concinnity_engine::ecs::World;
    use concinnity_engine::ecs::asset_id::AssetId;

    #[test]
    fn decal_record_inverts_the_projection_box() {
        let decal = DecalAdd {
            position: [1.0, 2.0, 3.0],
            tint: [1.0, 0.0, 0.0, 1.0],
            ..DecalAdd::default()
        };
        let record = decal_record(&decal, 5).expect("a unit box inverts");
        assert_eq!(record.texture_slot, 5);
        assert_eq!(record.tint, [1.0, 0.0, 0.0, 1.0]);
        assert_ne!(record.model, record.inv_model);
    }

    #[test]
    fn a_zero_size_decal_is_refused_before_the_backend() {
        let decal = DecalAdd {
            size: [0.0; 3],
            ..DecalAdd::default()
        };
        assert_eq!(
            decal_record(&decal, 0).err().as_deref(),
            Some("decal-add: degenerate size")
        );
    }

    // A backend without the feature reports it rather than handing out an id.
    #[test]
    fn each_backend_verb_surfaces_the_backends_refusal() {
        let mut engine = Engine::new(World::new());
        let cases = [
            ("decal-add", json!({}), "add_decal"),
            ("decal-remove", json!({ "id": 3 }), "remove_decal"),
            ("emitter-add", json!({}), "add_emitter"),
            ("emitter-remove", json!({ "id": 5 }), "remove_emitter"),
            (
                "screenshot",
                json!({ "path": "shot.png" }),
                "request_capture: not supported",
            ),
            (
                "screenshot-burst",
                json!({ "dir": "shots", "count": 2 }),
                "request_capture: not supported",
            ),
            ("cull-status", json!({}), "read_cull_status: not supported"),
            ("passes", json!({}), "passes: the backend plans no frames"),
        ];
        for (verb, args, needle) in cases {
            let error = engine.call(verb, &args).expect_err(verb);
            assert!(error.contains(needle), "{verb}: {error}");
        }
    }

    #[test]
    fn window_size_refuses_an_empty_or_oversized_side() {
        let mut engine = Engine::new(World::new());
        for (width, height) in [(0, 720), (1280, 0), (MAX_WINDOW_SIDE + 1, 720)] {
            let error = engine
                .call("window-size", &json!({ "width": width, "height": height }))
                .expect_err("out of range");
            assert!(error.contains("must be 1 to"), "{width}x{height}: {error}");
        }
    }

    #[test]
    fn window_mode_reaches_the_backend_and_echoes_the_mode() {
        let mut engine = Engine::new(World::new());
        for mode in WindowMode::VARIANTS {
            assert_eq!(
                engine.call("window-mode", &json!({ "mode": mode })),
                Ok(json!({ "mode": mode }))
            );
        }
    }

    #[test]
    fn window_size_reaches_the_backend_and_echoes_the_size() {
        let mut engine = Engine::new(World::new());
        assert_eq!(
            engine.call("window-size", &json!({ "width": 800, "height": 600 })),
            Ok(json!({ "width": 800, "height": 600 }))
        );
    }

    #[test]
    fn a_refused_burst_makes_no_directory() {
        let tree = concinnity_testing::TempTree::new();
        let dir = tree.join("shots");
        let mut engine = Engine::new(World::new());
        let args = json!({ "dir": dir.to_str().unwrap(), "count": 2 });
        assert!(engine.call("screenshot-burst", &args).is_err());
        assert!(!dir.exists());
    }

    // A capture clears the old file first, so the check must come before that.
    #[cfg(unix)]
    #[test]
    fn a_shot_a_link_leads_out_removes_nothing() {
        use concinnity_engine::launch::LaunchArgs;

        let tree = concinnity_testing::TempTree::new();
        let kept = [
            tree.write("outside/a.png", "mine"),
            tree.write("outside/b_00.png", "mine"),
        ];
        let dir = tree.join("shots");
        std::fs::create_dir(&dir).unwrap();
        std::os::unix::fs::symlink("../outside", dir.join("out")).unwrap();
        let project = tree.join("arena");
        std::fs::create_dir(&project).unwrap();
        std::os::unix::fs::symlink("../outside", project.join("pictures")).unwrap();
        let mut world = World::new();
        world.insert_resource(StateTree::at(&project));
        world.insert_resource(LaunchRequest {
            args: LaunchArgs {
                screenshots_dir: Some(dir.to_str().unwrap().to_string()),
                ..LaunchArgs::NONE
            },
            ..LaunchRequest::default()
        });
        let mut engine = Engine::new(world);
        let out = dir.join("out");
        for (verb, args) in [
            ("screenshot", json!({ "path": out.join("a.png") })),
            (
                "screenshot",
                json!({ "path": project.join("pictures/a.png") }),
            ),
            (
                "screenshot-burst",
                json!({ "dir": out, "prefix": "b", "count": 1 }),
            ),
        ] {
            let error = engine.call(verb, &args).expect_err(verb);
            assert!(error.contains("leads out of"), "{verb}: {error}");
        }
        assert!(kept.iter().all(|file| file.is_file()));
    }

    // The emitter's defaults are the asset's, so a bare call spawns the same
    // emitter an authored one with no fields would.
    #[test]
    fn a_bare_emitter_add_takes_the_asset_defaults() {
        let Value::Object(fields) = json!({ "texture": "sparks", "speed_max": 4 }) else {
            unreachable!()
        };
        let verb = crate::api::catalog::find("emitter-add").expect("emitter-add");
        let EmitterAdd { texture, emitter } = verb.arguments(fields).unwrap().parse().unwrap();
        let defaults = ParticleEmitter::default();
        assert_eq!(texture.as_deref(), Some("sparks"));
        assert_eq!(emitter.speed_max, 4.0);
        assert_eq!(emitter.direction, defaults.direction);
        assert_eq!(emitter.max_particles, defaults.max_particles);
        assert!(emitter.visible && emitter.texture.is_none());
    }

    // No backend draws here, so the file never comes; the frame's request is
    // what the world is left holding.
    #[test]
    fn a_screenshot_without_the_ui_asks_the_next_frame_to_hide_it() {
        let mut engine = Engine::new(World::new());
        let reply = engine.call("screenshot", &json!({ "path": "bare.png", "ui": false }));
        assert_eq!(
            reply,
            Err("screenshot: bare.png was not written (see the log)".to_string())
        );
        assert_eq!(
            engine.world.resource::<FrameCaptureRequest>(),
            Some(&FrameCaptureRequest {
                path: "bare.png".to_string(),
                hud: false,
            })
        );
        assert!(engine.world.resource::<UiHidden>().is_none());
    }

    #[test]
    fn screenshot_requires_a_png_path() {
        let mut engine = Engine::new(World::new());
        for path in ["/tmp/out.rs", "/tmp/out", " shot.jpg "] {
            assert_eq!(
                engine.call("screenshot", &json!({ "path": path })),
                Err("screenshot: 'path' must end in .png".to_string()),
                "{path}"
            );
        }
    }

    #[test]
    fn a_burst_names_one_numbered_png_per_frame() {
        let burst = ScreenshotBurst {
            dir: " out/burst ".to_string(),
            count: 3,
            prefix: "orbit".to_string(),
        };
        let expected: Vec<String> = ["orbit_00.png", "orbit_01.png", "orbit_02.png"]
            .iter()
            .map(|name| Path::new("out/burst").join(name).display().to_string())
            .collect();
        assert_eq!(burst_paths(&burst), Ok(expected));
    }

    #[test]
    fn a_burst_refuses_a_bad_count_or_prefix() {
        let mut engine = Engine::new(World::new());
        for count in [0, MAX_BURST + 1] {
            let error = engine
                .call("screenshot-burst", &json!({ "dir": "out", "count": count }))
                .unwrap_err();
            assert!(error.contains("'count' must be"), "{count}: {error}");
        }
        let error = engine
            .call(
                "screenshot-burst",
                &json!({ "dir": "out", "prefix": "a/b" }),
            )
            .unwrap_err();
        assert!(error.contains("'prefix' must be a file name"), "{error}");
    }

    // An empty readback is a clean all-zero histogram, so a probe can tell "no
    // objects" from "the command failed".
    #[test]
    fn cull_status_reply_reports_every_outcome() {
        use concinnity_engine::gfx::cull_status::CullStatus;
        let raw = [
            CullStatus::DRAWN,
            CullStatus::DRAWN,
            CullStatus::CULLED,
            CullStatus::HIZ_CANDIDATE,
            CullStatus::REDRAW,
            CullStatus::HIZ_CULLED,
        ];
        assert_eq!(
            cull_status_reply(&raw),
            json!({
                "objects": 6,
                "drawn": 2,
                "frustum_culled": 1,
                "hiz_candidate": 1,
                "hiz_culled": 1,
                "redrawn": 1,
                "unknown": 0,
                "visible": 3,
                "hiz_rejected": 2,
            })
        );
        let empty = cull_status_reply(&[]);
        assert_eq!(
            (empty["objects"].clone(), empty["visible"].clone()),
            (json!(0), json!(0))
        );
    }

    #[test]
    fn passes_reply_names_each_pass_and_what_decided_it() {
        use concinnity_engine::render::render_graph::{PassId, PassInputs};
        let decisions = PassDecisions::select(&PassInputs::default());
        let reply = passes_reply(&decisions);
        let rows = reply["passes"].as_array().expect("a row per pass");
        assert_eq!(rows.len(), PassId::ALL.len());
        let row = |name: &str| {
            rows.iter()
                .find(|r| r["pass"] == name)
                .unwrap_or_else(|| panic!("{name} listed"))
        };
        assert_eq!(
            row("main"),
            &json!({ "pass": "main", "runs": true, "layer": null, "reason": "runs" })
        );
        assert_eq!(
            row("taa_resolve"),
            &json!({
                "pass": "taa_resolve",
                "runs": false,
                "layer": "setting",
                "reason": "needs taa",
            })
        );
    }

    #[test]
    fn texture_slot_covers_every_case() {
        test_support::own_process();
        asset_id::begin_build();

        assert_eq!(texture_slot(None, None), Ok(0));
        assert_eq!(decal_texture_slot(None, None), Ok(NO_ALBEDO_SLOT));

        let err = texture_slot(Some("ghost"), None).unwrap_err();
        assert!(err.contains("not found in interner"), "got: {err}");

        asset_id::intern_all(&["grid"]);
        let err = texture_slot(Some("grid"), None).unwrap_err();
        assert!(err.contains("slots not captured"), "got: {err}");

        let empty = TextureNameSlots::default();
        let err = texture_slot(Some("grid"), Some(&empty)).unwrap_err();
        assert!(err.contains("not in the live texture pool"), "got: {err}");

        let slots = TextureNameSlots([(AssetId(0), 5usize)].into());
        assert_eq!(texture_slot(Some("grid"), Some(&slots)), Ok(5));
    }
}
