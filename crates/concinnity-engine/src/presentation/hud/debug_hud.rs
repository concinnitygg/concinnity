//! Developer debug-HUD overlay behavior. An internal system (not a declarable
//! asset): `World::start` constructs one from the world's `DebugHud` component
//! and it writes diagnostic readouts into that component's `TextLabel` chips.
//!
//! The chips are toggled together with F1 (hidden by default) and anchored to
//! the top-right of the window by the renderer (it owns the font metrics and
//! live window size needed to right-align and stack them).

use crate::ecs::SystemClock;
use crate::ecs::{Access, PipelineContext, Ref, StepResult, System, World};

use crate::protocol::FrameTime;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use crate::budget::{MemoryBudget, ResidentMemory, ThreadBudget};
use crate::components::{Camera3D, FrameInput, TextLabel};
use crate::ecs::asset_id::AssetId;
use crate::profile::PassTiming;

use super::content_text::content_text;

// How often the process resident-set size is resampled while the HUD
// is open, matching the stat HUD's own sampling cadence.
const RSS_INTERVAL_SECS: f32 = 0.5;

// How many per-pass entries the passes chip lists. Picked to fit comfortably
// in the top-right debug column; passes past this count are dropped from the
// chip (still visible via the `profile` verb's `passes` reply).
const PASSES_CHIP_TOP_N: usize = 6;

// The pass timing chip: the top `PASSES_CHIP_TOP_N` passes by GPU time, empty
// without timestamp support. The values do not sum to a frame total, since the
// queues overlap.
fn passes_text(slots: &[PassTiming]) -> String {
    let mut entries: Vec<(&'static str, u32)> = slots
        .iter()
        .copied()
        .filter(|(name, micros)| !name.is_empty() && *micros > 0)
        .collect();
    if entries.is_empty() {
        return String::new();
    }
    // Sort descending by µs; stable so equal-time passes keep their
    // PassId-order (alphabetical-ish across a typical frame).
    entries.sort_by_key(|e| core::cmp::Reverse(e.1));
    entries.truncate(PASSES_CHIP_TOP_N);
    fmt::from_fn(|out| {
        out.write_str("PASSES")?;
        for &(name, micros) in &entries {
            write!(out, "\n{name} ")?;
            // Format compactly. < 1 ms reads as raw µs (e.g. "120 us"); ≥ 1 ms
            // reads as a single-decimal millisecond figure ("1.2 ms"). Keeps
            // the column width steady across the typical 50 µs to 5 ms band.
            if micros < 1000 {
                write!(out, "{micros} us")?;
            } else {
                write!(out, "{:.1} ms", micros as f32 / 1000.0)?;
            }
        }
        Ok(())
    })
    .to_string()
}

// The cursor-position chip, in whole window pixels.
fn mouse_text(x: f32, y: f32) -> String {
    format!("MOUSE {x:.0}, {y:.0}")
}

// Build the camera-pose chip text from the live `Camera3D` pose, or blank when
// the world has no camera. The values are exactly what the debug `camera-set`
// command consumes, so a screenshot of this chip carries the arguments to
// reproduce the shot.
fn camera_text(pose: Option<([f32; 3], f32, f32)>) -> String {
    match pose {
        Some((p, yaw, pitch)) => {
            format!(
                "CAM {:.2} {:.2} {:.2}\nyaw {yaw:.3} pitch {pitch:.3}",
                p[0], p[1], p[2]
            )
        }
        None => String::new(),
    }
}

// The system budget chip: workers against cores and RSS against the memory
// budget, each `--` when unavailable.
fn sys_text(
    threads: Option<(usize, usize)>,
    rss: Option<u64>,
    budget_mib: Option<u64>,
    frame_allocs: Option<u32>,
) -> String {
    let threads_part = match threads {
        Some((job, cores)) => format!("threads {job}/{cores}"),
        None => "threads --".to_string(),
    };
    let mem_part = match (rss, budget_mib) {
        (Some(rss), Some(budget)) => format!("mem {}/{} MB", rss / (1024 * 1024), budget),
        (Some(rss), None) => format!("mem {} MB", rss / (1024 * 1024)),
        (None, _) => "mem -- MB".to_string(),
    };
    // Sampled only in dev builds; the segment vanishes rather than showing a
    // meaningless zero elsewhere.
    match frame_allocs {
        Some(allocs) => format!("{threads_part} | {mem_part} | alloc {allocs}/f"),
        None => format!("{threads_part} | {mem_part}"),
    }
}

/// Draws the developer debug HUD: a multi-line `PASSES` chip listing the top
/// render-graph passes of the last frame, a `CONTENT` chip with the frame's
/// draws and triangles per kind of content, a `MOUSE` chip with the cursor
/// position, and a `CAM` chip with the live camera pose. The chips are anchored
/// to the top-right of the window (stacked cursor, passes, camera) and toggled
/// together with **F1**; the HUD starts hidden.
///
/// `PASSES` lists the top six passes in descending GPU-microsecond order
/// (e.g. `main 1.4 ms`, `shadow 380 us`). Filled on Metal when the device
/// exposes `MTLCommonCounterSetTimestamp` and can sample at a stage boundary,
/// and on DirectX / Vulkan from their timestamp query pools. Each value is one
/// pass's own GPU occupancy; they do not sum to `gpu_frame_us`, because the
/// async-compute queue overlaps the graphics one and the gaps between render
/// passes belong to no pass.
#[derive(Debug)]
pub(crate) struct DebugHudSystem {
    passes_label: Option<AssetId>,
    content_label: Option<AssetId>,
    mouse_label: Option<AssetId>,
    camera_label: Option<AssetId>,
    sys_label: Option<AssetId>,
    // Whether the HUD is currently shown. Toggled by F1; hidden by default.
    visible: bool,
    // Most recent per-pass GPU microseconds (a snapshot of
    // `RenderStats.pass_times_us`); empty when the active backend has
    // no per-pass timing wired and the chip therefore stays blank.
    pass_times: Vec<PassTiming>,
    // Most recent cursor position (window pixels) from `FrameInput`.
    mouse_pos: (f32, f32),
    // Most recent live camera pose (position, yaw, pitch); `None` until a
    // `Camera3D` is seen (a world with no camera leaves the chip blank).
    camera_pose: Option<([f32; 3], f32, f32)>,
    // Most recent process resident-set size, resampled at RSS_INTERVAL_SECS.
    rss: Option<u64>,
    // Seconds of frame time since the last RSS sample; `None` resamples now.
    rss_age: Option<f32>,
}

impl DebugHudSystem {
    /// The system for a world that declares a `DebugHud`.
    pub(crate) fn for_world(world: &World) -> Option<Self> {
        world.query::<DebugHud>().next().map(Self::new)
    }

    /// Build the debug HUD from a world's `DebugHud` request component.
    pub(crate) fn new(config: &DebugHud) -> Self {
        Self {
            passes_label: config.passes_label.map(Ref::id),
            content_label: config.content_label.map(Ref::id),
            mouse_label: config.mouse_label.map(Ref::id),
            camera_label: config.camera_label.map(Ref::id),
            sys_label: config.sys_label.map(Ref::id),
            visible: false,
            pass_times: Vec::new(),
            mouse_pos: (0.0, 0.0),
            camera_pose: None,
            rss: None,
            rss_age: None,
        }
    }

    // Write `text` into the TextLabel with the given id, if it exists.
    fn write_chip(ctx: &mut PipelineContext<'_>, id: Option<AssetId>, text: String) {
        crate::ecs::by_asset_id::update::<TextLabel>(ctx, id, |l| l.content = text);
    }
}

impl System for DebugHudSystem {
    fn access(&self) -> Access {
        Access::new()
            .on_clock(SystemClock::Frame)
            .reads_components(crate::component_mask![Camera3D])
            .writes_components(crate::component_mask![TextLabel])
            .reads_resources(crate::resource_mask![
                crate::ecs::EntityById,
                FrameInput,
                FrameTime,
                ThreadBudget,
                MemoryBudget,
                ResidentMemory,
            ])
    }

    fn step(&mut self, ctx: &mut PipelineContext<'_>) -> StepResult {
        // F1 toggles the debug HUD. The per-frame input snapshot is read from
        // the FrameInput resource the renderer publishes earlier in the frame;
        // it also carries the cursor position for the mouse chip.
        let frame_input = ctx.resource::<FrameInput>();
        let toggled = frame_input.is_some_and(|input| input.hud_toggle);
        if let Some(input) = frame_input {
            self.mouse_pos = (input.mouse_x, input.mouse_y);
        }
        if toggled {
            self.visible = !self.visible;
        }

        if !self.visible {
            // Blank chips read as empty content -> the renderer draws neither
            // text nor the background box, so the HUD fully disappears.
            Self::write_chip(ctx, self.passes_label, String::new());
            Self::write_chip(ctx, self.content_label, String::new());
            Self::write_chip(ctx, self.mouse_label, String::new());
            Self::write_chip(ctx, self.camera_label, String::new());
            Self::write_chip(ctx, self.sys_label, String::new());
            self.rss_age = None;
            return StepResult::Continue;
        }

        // Snapshot the per-pass slots once per frame so the chip refresh works
        // off a single stable sample instead of racing the latest readback.
        self.pass_times.clear();
        self.pass_times
            .extend_from_slice(&ctx.profile.render.pass_times_us);
        // Live camera pose for the camera chip. Read here (before
        // Camera3DSystem steps) so a screenshot carries a settled reference
        // pose; one component read, cheap to refresh every frame.
        self.camera_pose = ctx
            .query::<Camera3D>()
            .next()
            .map(|c| (c.position, c.yaw, c.pitch));

        // The thread and memory budgets and the process RSS, resampled on an
        // interval.
        let threads = ctx
            .resource::<ThreadBudget>()
            .map(|t| (t.job_threads, t.total_cores));
        let budget_mib = ctx.resource::<MemoryBudget>().map(MemoryBudget::budget_mib);
        let dt = ctx.resource::<FrameTime>().copied().unwrap_or_default().dt;
        if rss_due(&mut self.rss_age, dt) {
            self.rss = ctx
                .resource::<ResidentMemory>()
                .and_then(ResidentMemory::read);
        }
        let rss = self.rss;
        // Whole-frame allocation count from the frame loop's dev-build
        // sampling; `None` (and no HUD segment) in release builds.
        let frame_allocs = ctx.profile.frame_allocs();

        Self::write_chip(ctx, self.passes_label, passes_text(&self.pass_times));
        let content = content_text(ctx.profile.render.content.as_ref());
        Self::write_chip(ctx, self.content_label, content);
        Self::write_chip(
            ctx,
            self.mouse_label,
            mouse_text(self.mouse_pos.0, self.mouse_pos.1),
        );
        Self::write_chip(ctx, self.camera_label, camera_text(self.camera_pose));
        Self::write_chip(
            ctx,
            self.sys_label,
            sys_text(threads, rss, budget_mib, frame_allocs),
        );
        StepResult::Continue
    }
}

// Advance the RSS sample age by `dt`, returning whether a sample is due (and
// restarting the age when it is). A `None` age is always due.
fn rss_due(age: &mut Option<f32>, dt: f32) -> bool {
    let next = age.map_or(RSS_INTERVAL_SECS, |a| a + dt.max(0.0));
    let due = next >= RSS_INTERVAL_SECS;
    *age = Some(if due { 0.0 } else { next });
    due
}

/// Requests the developer debug HUD: a set of [`TextLabel`](#textlabel) chips
/// with diagnostic readouts, anchored to the top-right of the window and
/// toggled with F1 (hidden by default).
///
/// Each label field, when set, receives one chip: `passes_label` a multi-line
/// list of the heaviest rendering steps of the last frame, `content_label` the
/// frame's draws and triangles per kind of content (below), `mouse_label` the
/// cursor position in window pixels, `camera_label` the live camera pose
/// (position, yaw, pitch) in the exact form a fixed viewpoint is reproduced
/// with, and `sys_label` the worker-thread and host-memory budgets (the job
/// pool's thread count, and the process resident set against the memory
/// budget). A chip whose stat is unavailable stays blank, except the content
/// chip, which says when the frame's content was not counted. The chips stack
/// vertically from the top-right corner in the order cursor, then camera, then
/// system, then passes, then content (the last two because their height varies
/// with the frame), so their on-screen position is fixed by the engine rather
/// than the authored coordinates.
///
/// The content chip lists one row per kind of content that has draws, as
/// `kind draws/triangles | draws/triangles`: the camera's view, then the
/// shadow maps drawn that frame, summed over them. The header says how many
/// maps that was (`shadow x3`), and `-` stands for a view that drew none of
/// the kind. The kinds are `static` (meshes), `planet_tile`, `instanced`, `skinned`,
/// `grass`, `water`, `transparent` (glass) and `particles`. Each row ends with
/// where its numbers were counted, and the two are never mixed:
///
/// - `pre-cull`: what was handed to the GPU's visibility cull, which then
///   leaves out whatever is off screen or hidden. The row is what the scene
///   holds at its current levels of detail, an upper bound on what was drawn;
///   how much the cull kept is not counted. Every shadow map culls the whole
///   scene again, so its rows are one map's share times the maps drawn.
/// - `drawn`: draws the engine issued itself. Grass shows `--` for triangles
///   because the GPU picks how many blades each draw holds, and a particle
///   emitter counts two triangles for every particle its pool can hold.
///
/// Decals, SDF volumes, lines, the sky and clouds have no row. Planar
/// reflections, glass reflection layers, probe captures and the grass pre-pass
/// draw content again without adding to its counts. On WebGPU the chip reads
/// `CONTENT not counted`.
///
/// The always-on frame-rate and GPU-memory readouts live on the separate
/// [`StatHud`](#stathud).
///
/// Every rendering world receives a `DebugHud` at start when it declares none,
/// and any label field left unset receives a chip, so the example below is
/// only needed to restyle them. The HUD only activates in developer contexts:
/// a debug build of the host binary, or a world launched through `cn run -f`;
/// release builds leave it inert even when declared. Declare an
/// [`EngineDefaults`](#enginedefaults) with `"debug_hud": false` to leave the
/// world without one.
#[derive(
    Debug,
    Clone,
    Default,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct DebugHud {
    /// [`TextLabel`](#textlabel) that receives the per-step GPU-timing chip text.
    pub passes_label: Option<Ref<TextLabel>>,
    /// [`TextLabel`](#textlabel) that receives the per-kind draw and triangle
    /// chip text.
    pub content_label: Option<Ref<TextLabel>>,
    /// [`TextLabel`](#textlabel) that receives the cursor-position chip text.
    pub mouse_label: Option<Ref<TextLabel>>,
    /// [`TextLabel`](#textlabel) that receives the live camera-pose chip text.
    pub camera_label: Option<Ref<TextLabel>>,
    /// [`TextLabel`](#textlabel) that receives the thread / memory budget chip text.
    pub sys_label: Option<Ref<TextLabel>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::{Phase, World};
    use crate::test_support::start_with;
    use alloc::vec;

    fn start(world: &mut World) {
        let config = world.query::<DebugHud>().next().cloned().unwrap();
        start_with(
            world,
            Phase::Late,
            "DebugHudSystem",
            DebugHudSystem::new(&config),
        );
    }

    // The first read samples, frames short of the interval wait, and the frame
    // that reaches it samples again.
    #[test]
    fn rss_resamples_on_its_frame_time_interval() {
        let mut age = None;
        assert!(rss_due(&mut age, 0.0));
        assert!(!rss_due(&mut age, RSS_INTERVAL_SECS * 0.5));
        assert!(!rss_due(&mut age, RSS_INTERVAL_SECS * 0.25));
        assert!(rss_due(&mut age, RSS_INTERVAL_SECS * 0.25));
        assert_eq!(age, Some(0.0));
    }

    #[test]
    fn passes_text_blanks_on_all_zero_slots() {
        // Every slot at the default ("", 0) → DX/Vulkan baseline → chip
        // stays empty so the HUD doesn't render an orphan "PASSES" header.
        let slots = vec![("", 0u32); 8];
        assert_eq!(passes_text(&slots), "");
    }

    #[test]
    fn passes_text_lists_top_entries_descending() {
        // Five recorded passes, three of them above the truncation cutoff
        // for a Top-N=6 chip. Order is by µs descending, regardless of the
        // input slot order.
        let slots = vec![
            ("shadow", 380),
            ("", 0),
            ("main", 1400),
            ("ssao_kernel", 120),
            ("composite", 60),
            ("ssr_resolve", 800),
            ("", 0),
        ];
        let out = passes_text(&slots);
        // Header first, then six lines for the recorded entries (well
        // under PASSES_CHIP_TOP_N so no truncation).
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], "PASSES");
        assert_eq!(lines[1], "main 1.4 ms");
        assert_eq!(lines[2], "ssr_resolve 800 us");
        assert_eq!(lines[3], "shadow 380 us");
        assert_eq!(lines[4], "ssao_kernel 120 us");
        assert_eq!(lines[5], "composite 60 us");
        assert_eq!(lines.len(), 6);
    }

    #[test]
    fn passes_text_truncates_to_top_n() {
        // Eight non-empty slots, all distinct microsecond values → the
        // chip keeps only the top PASSES_CHIP_TOP_N (= 6) and drops the
        // smallest two.
        let slots: Vec<PassTiming> = vec![
            ("a", 80),
            ("b", 70),
            ("c", 60),
            ("d", 50),
            ("e", 40),
            ("f", 30),
            ("g", 20),
            ("h", 10),
        ];
        let out = passes_text(&slots);
        // Header line + exactly PASSES_CHIP_TOP_N entries.

        assert_eq!(out.lines().count(), 1 + PASSES_CHIP_TOP_N);
        // The two smallest passes are dropped: never appear in the chip.
        assert!(!out.contains("g "));
        assert!(!out.contains("h "));
    }

    #[test]
    fn passes_text_formats_microseconds_below_one_ms() {
        // < 1000 µs reads as a bare integer; ≥ 1000 µs reads as a
        // single-decimal millisecond figure.
        let slots = vec![
            ("a", 999u32),
            ("b", 1000u32),
            ("c", 1499u32),
            ("d", 1500u32),
        ];
        let out = passes_text(&slots);
        assert!(out.contains("a 999 us"));
        assert!(out.contains("b 1.0 ms"));
        assert!(out.contains("c 1.5 ms"));
        assert!(out.contains("d 1.5 ms"));
    }

    #[test]
    fn mouse_text_rounds_to_whole_pixels() {
        assert_eq!(mouse_text(0.0, 0.0), "MOUSE 0, 0");
        // Sub-pixel coordinates round to the nearest whole pixel.
        assert_eq!(mouse_text(640.4, 360.6), "MOUSE 640, 361");
    }

    #[test]
    fn camera_text_formats_pose_in_camera_set_form() {
        // Position to two decimals, yaw/pitch to three, on two lines so the
        // chip reads back as the camera-set arguments.
        let out = camera_text(Some(([3.0, 1.6, 20.0], 1.2, -0.1)));
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], "CAM 3.00 1.60 20.00");
        assert_eq!(lines[1], "yaw 1.200 pitch -0.100");
    }

    #[test]
    fn camera_text_blanks_without_camera() {
        // No Camera3D in the world: the chip stays empty rather than showing a
        // stale or zeroed pose.
        assert_eq!(camera_text(None), "");
    }

    #[test]
    fn sys_text_reports_threads_and_memory_when_known() {
        // Both budgets and the RSS present: the full "threads j/c | mem u/b MB"
        // line, memory truncated to whole MiB.
        assert_eq!(
            sys_text(Some((11, 12)), Some(512 * 1024 * 1024), Some(16384), None),
            "threads 11/12 | mem 512/16384 MB"
        );
    }

    #[test]
    fn sys_text_degrades_each_half_independently() {
        // No ThreadBudget: the thread half reads `--`; the memory half still
        // renders from the RSS + budget.
        assert_eq!(
            sys_text(None, Some(256 * 1024 * 1024), Some(8192), None),
            "threads -- | mem 256/8192 MB"
        );
        // No budget resource: the memory half drops the "/ budget" tail.
        assert_eq!(
            sys_text(Some((3, 4)), Some(256 * 1024 * 1024), None, None),
            "threads 3/4 | mem 256 MB"
        );
        // No RSS query: the memory half reads `--`.
        assert_eq!(
            sys_text(Some((3, 4)), None, Some(8192), None),
            "threads 3/4 | mem -- MB"
        );
        // Nothing available (the editor's in-memory preview on an unsupported
        // target): a fully placeholdered line, never a panic.
        assert_eq!(sys_text(None, None, None, None), "threads -- | mem -- MB");
    }

    #[test]
    fn sys_text_appends_frame_allocs_only_when_sampled() {
        // A dev-build frame loop supplies the count; the segment appends.
        assert_eq!(
            sys_text(Some((3, 4)), Some(256 * 1024 * 1024), Some(8192), Some(29)),
            "threads 3/4 | mem 256/8192 MB | alloc 29/f"
        );
    }

    // Build a world with a DebugHud wired to four chips, a camera (no
    // controller, so no camera system), and pre-filled chip labels.
    fn hud_world() -> World {
        let mut world = World::new();
        world.add_component(DebugHud {
            passes_label: Some(Ref::new(AssetId(1))),
            content_label: Some(Ref::new(AssetId(5))),
            mouse_label: Some(Ref::new(AssetId(2))),
            camera_label: Some(Ref::new(AssetId(3))),
            sys_label: Some(Ref::new(AssetId(4))),
        });
        for id in [1u32, 2, 3, 4, 5] {
            world.push_identified(
                AssetId(id),
                TextLabel {
                    content: "stale".to_string(),
                    ..Default::default()
                },
            );
        }
        world.add_component(Camera3D {
            fov_y_degrees: 75.0,
            near: 0.05,
            view_distance: None,
            view_matrix: [[0.0; 4]; 4],
            position: [1.0, 2.0, 3.0],
            yaw: 0.5,
            pitch: -0.2,
            up: [0.0, 1.0, 0.0],
            controller: None,
        });
        world
    }

    fn chip(world: &World, id: u32) -> String {
        world
            .get_by_id::<TextLabel>(AssetId(id))
            .map_or_default(|l| l.content.clone())
    }

    // Hidden by default: a step with no FrameInput blanks every chip (the
    // hidden branch), clearing the pre-filled content.
    #[test]
    fn hidden_hud_blanks_all_chips() {
        let mut world = hud_world();
        start(&mut world);
        world.step();
        assert_eq!(chip(&world, 1), "");
        assert_eq!(chip(&world, 2), "");
        assert_eq!(chip(&world, 3), "");
        assert_eq!(chip(&world, 4), "");
        assert_eq!(chip(&world, 5), "");
    }

    // Revealed, the content chip lists what the last frame's stats counted.
    #[test]
    fn toggle_reveals_the_content_chip_from_the_render_stats() {
        use crate::profile::{ContentCount, ContentCounts, ContentKind};
        let mut world = hud_world();
        start(&mut world);
        let mut counts = ContentCounts::default();
        counts.main[ContentKind::Skinned as usize] = ContentCount::new(2, 9_000);
        world.context().profile.render.content = Some(counts);
        world.insert_resource(FrameInput {
            hud_toggle: true,
            ..Default::default()
        });
        world.step();
        assert_eq!(
            chip(&world, 5),
            "CONTENT draws/tris main | shadow x0\nskinned 2/9.0K | - pre-cull"
        );
    }

    // The F1 toggle (a FrameInput with hud_toggle) reveals the HUD, so the same
    // step fills the mouse and camera chips from the live state.
    #[test]
    fn toggle_reveals_mouse_and_camera_chips() {
        let mut world = hud_world();
        start(&mut world);
        world.insert_resource(FrameInput {
            hud_toggle: true,
            mouse_x: 640.4,
            mouse_y: 360.6,
            ..Default::default()
        });
        world.step();
        assert_eq!(chip(&world, 2), "MOUSE 640, 361");
        assert_eq!(
            chip(&world, 3),
            "CAM 1.00 2.00 3.00\nyaw 0.500 pitch -0.200"
        );
    }

    // With the HUD revealed and both budget resources published, the sys chip
    // renders the thread + memory line off the live budgets and process RSS.
    #[test]
    fn toggle_reveals_sys_chip_from_budgets() {
        #[expect(
            clippy::unnecessary_wraps,
            reason = "a `ResidentMemory` probe, which returns `None` where unsupported"
        )]
        fn resident() -> Option<u64> {
            Some(300 * 1024 * 1024)
        }

        let mut world = hud_world();
        start(&mut world);
        world.insert_resource(ResidentMemory(resident));
        world.insert_resource(ThreadBudget {
            total_cores: 12,
            job_threads: 11,
            frame_priority: crate::components::FramePriority::default(),
            limited: false,
        });
        let budget = MemoryBudget::compute(Some(16 * 1024 * 1024 * 1024), 0);
        world.insert_resource(budget);
        world.insert_resource(FrameInput {
            hud_toggle: true,
            ..Default::default()
        });
        world.step();
        assert_eq!(
            chip(&world, 4),
            format!("threads 11/12 | mem 300/{} MB", budget.budget_mib())
        );
    }
}
