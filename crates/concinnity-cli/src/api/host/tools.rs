//! The tools the host itself answers: opening, stepping, reading, closing,
//! killing and restarting a session. They are listed ahead of the verbs a session answers, whether or not
//! one is open, so a client sees one stable surface.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use concinnity_core::platform::Platform;
use concinnity_engine::launch::{
    LaunchArgs, LaunchCommand, QUALITY_PRESET_VALUES, WINDOW_MODE_VALUES,
};
use concinnity_engine::protocol::SimTiming;
use serde_json::{Value, json};

use crate::api::catalog;
use crate::api::console::settings::LiveSettings;
use crate::api::topic::Topic;
use crate::api::transport::tools::descriptor;
use crate::api::verb::{Access, Args, Kind, Tool, optional};
use crate::api::verbs::render::check_window_size;
use crate::authoring::slashed;
use crate::command::DATA_EXTENSION;
use crate::demo;
use crate::project::previews_of;
use crate::session::{SessionSpec, Source};
use crate::settings::{self, ToolSettings};
use crate::status::Reporter;
use crate::vendor::{MissingTool, Vendoring};

use super::Caller;
use super::projects::Projects;
use super::vendor::VENDOR_TOOLS;

/// Which session tool a call is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SessionCall {
    Open,
    Step,
    Status,
    Close,
    Restart,
}

/// A tool the host answers.
pub(crate) type SessionTool = Tool<SessionCall>;

pub(crate) const SESSION_TOOLS: &[SessionTool] = &[
    Tool {
        name: "session-open",
        topic: Topic::Session,
        description: "Open a session in a process of its own and draw its first frame: a .jsonl file compiled in memory, each save applied to the running world or restarting it, or the project's application cooked and played. One session is open at a time on this machine, and none beside a benchmark. It draws only while a call is in flight or when `session-step` asks, each frame a sixtieth of a second to the world however long it took, unless `play` or `bench` is set.",
        access: Access::Mutating,
        params: &[
            optional(
                "file",
                Kind::Name,
                "A .jsonl file to open, relative to the project folder, such as `assets/arena.jsonl`. Defaults to the project's application.",
            ),
            optional(
                "app",
                Kind::Name,
                "The application to open, by its `AppConfig` name. Defaults to the project's only one.",
            ),
            optional(
                "project",
                Kind::Name,
                "The project's folder, one the server knows: the folder it was started in, one listed in the tool's settings, or the one an MCP client was started in. Defaults to the folder the server was started in.",
            ),
            optional(
                "demo",
                Kind::Flag,
                "Open the demo in place of a project, downloaded first when this machine does not have it. Defaults to false.",
            ),
            optional(
                "width",
                Kind::Count,
                "The window's width, given with `height`. Defaults to the world's own.",
            ),
            optional(
                "height",
                Kind::Count,
                "The window's height, given with `width`. Defaults to the world's own.",
            ),
            optional(
                "window_mode",
                Kind::Choice(WINDOW_MODE_VALUES),
                "How the window is presented. Defaults to the saved choice, else the world's own.",
            ),
            optional(
                "graphics_quality",
                Kind::Choice(QUALITY_PRESET_VALUES),
                "The graphics quality preset, unsaved. Defaults to the saved choice.",
            ),
            optional(
                "vsync",
                Kind::Flag,
                "Wait for the display between frames, unsaved. Defaults to the saved choice.",
            ),
            optional(
                "hud",
                Kind::Flag,
                "Show the stats HUD. Defaults to the world's own.",
            ),
            optional(
                "play",
                Kind::Flag,
                "Draw frames freely, as `cn run` does, for a person to play. Defaults to false.",
            ),
            optional(
                "bench",
                Kind::Flag,
                "Benchmark the world, as `cn bench` does: draw frames freely through its benchmark, print what they cost where the server runs, and end. Defaults to false.",
            ),
        ],
        run: SessionCall::Open,
    },
    Tool {
        name: "session-step",
        topic: Topic::Session,
        description: "Draw frames in the open session and wait until they have finished.",
        access: Access::Mutating,
        params: &[optional(
            "frames",
            Kind::Count,
            "How many frames to draw. Defaults to 1.",
        )],
        run: SessionCall::Step,
    },
    Tool {
        name: "session-status",
        topic: Topic::Session,
        description: "Report whether a session is open, with its state (starting, running, not_responding, stopping), the process it runs in, its world, graphics API, frames drawn and the errors it has logged, and the limits of the tool's settings that hold it under what it asks for as `capped`; or how the last one ended, when it ended by itself or crashed, with the process's exit and the end of its stderr. With none open, `opening` says one is waiting to open.",
        access: Access::ReadOnly,
        params: &[],
        run: SessionCall::Status,
    },
    Tool {
        name: "session-close",
        topic: Topic::Session,
        description: "Shut the open session down, wait until it is torn down, and report how it ended, every error it logged, and how far the stop went as `stop`: `close`, `input` (its process ended once its input closed) or `kill` (its process was killed). A stop always ends the session. A session that ended by itself is reported the same way.",
        access: Access::Mutating,
        params: &[],
        run: SessionCall::Close,
    },
    Tool {
        name: "session-restart",
        topic: Topic::Session,
        description: "Stop the open session as `session-close` does, or take the last one that ended, then open it again as it was asked for, answering as `session-open` does.",
        access: Access::Mutating,
        params: &[],
        run: SessionCall::Restart,
    },
];

/// The tools a session's child answers: the verbs, and stepping, reading and
/// closing its session.
pub(super) fn child() -> Vec<Value> {
    SESSION_TOOLS
        .iter()
        .filter(|tool| {
            matches!(
                tool.run,
                SessionCall::Step | SessionCall::Status | SessionCall::Close
            )
        })
        .map(descriptor)
        .chain(catalog::all().map(descriptor))
        .collect()
}

/// Every tool the host serves `caller`, as `tools/list` entries.
pub(in crate::api) fn list(caller: Caller) -> Vec<Value> {
    let session = SESSION_TOOLS.iter().map(descriptor);
    let vendor = VENDOR_TOOLS
        .iter()
        .filter(|tool| super::vendor::serves(tool, caller))
        .map(descriptor);
    session
        .chain(vendor)
        .chain(catalog::all().map(descriptor))
        .collect()
}

/// The session tool named `name`.
pub(super) fn find(name: &str) -> Option<&'static SessionTool> {
    SESSION_TOOLS.iter().find(|tool| tool.name == name)
}

/// Makes sure the shader tools a session needs resolve in `vendoring`, Tint
/// as well when it renders with WebGPU, installing a missing one when allowed
/// and reporting that to the reporter.
pub(in crate::api) type EnsureTools =
    fn(&Vendoring, webgpu: bool, install: bool, &Reporter) -> Result<(), MissingTool>;

/// The graphics API a session would render with, choosing nothing.
pub(in crate::api) type GraphicsApi = fn(&SessionSpec) -> Platform;

/// What every session starts from: the folder the server was started in, the
/// launch fixed for the process, the folders a session may open, how the
/// demo is reached, the settings, the graphics API a session would render with,
/// and where and how the shader tools are found.
#[derive(Debug, Clone)]
pub(in crate::api) struct Defaults {
    pub(in crate::api) project: PathBuf,
    pub(in crate::api) launch: LaunchArgs,
    pub(in crate::api) projects: Projects,
    pub(in crate::api) demo: demo::Fetch,
    pub(in crate::api) settings: Arc<LiveSettings>,
    pub(in crate::api) graphics_api: GraphicsApi,
    pub(in crate::api) vendoring: Vendoring,
    pub(in crate::api) tools: EnsureTools,
}

/// The session a `session-open` call asks for.
#[derive(Debug, Clone)]
pub(super) struct Asked {
    pub(super) spec: SessionSpec,
    /// Whether it is the demo's.
    pub(super) demo: bool,
    /// Whether a worker opened it to look at its own work.
    pub(super) look: bool,
}

impl Asked {
    /// Add what the session was asked to run to `report`: its project, and the
    /// application or file named in it, null where the open named none.
    pub(super) fn tell(&self, report: &mut Value) {
        let (app, file) = match &self.spec.source {
            Source::App(app) => (json!(app), Value::Null),
            Source::File(file) => (Value::Null, json!(slashed(file))),
        };
        report["project"] = json!(self.spec.project.to_string_lossy());
        report["app"] = app;
        report["file"] = file;
        report["demo"] = json!(self.demo);
        report["look"] = json!(self.look);
    }
}

#[derive(Default, serde::Deserialize)]
#[serde(default)]
struct OpenArgs {
    file: Option<PathBuf>,
    app: Option<String>,
    project: Option<PathBuf>,
    demo: Option<bool>,
    width: Option<u32>,
    height: Option<u32>,
    window_mode: Option<String>,
    graphics_quality: Option<String>,
    vsync: Option<bool>,
    hud: Option<bool>,
    play: Option<bool>,
    bench: Option<bool>,
}

/// The session a `session-open` call asks for, with the demo fetched when it
/// is the demo's, reporting the download to `status`.
pub(super) fn asked(args: Args, defaults: &Defaults, status: &Reporter) -> Result<Asked, String> {
    let args: OpenArgs = args.parse()?;
    let demo = args.demo.unwrap_or(false);
    // A project is known before anything else of the call is refused.
    let known = match (demo, args.project.as_deref()) {
        (true, Some(_)) => {
            return Err("session-open: takes 'demo' or 'project', not both".to_string());
        }
        (true, None) => None,
        (false, asked) => Some(project(asked, defaults)?),
    };
    if args.file.is_some() && args.app.is_some() {
        return Err("session-open: takes 'file' or 'app', not both".to_string());
    }
    let window_size = match (args.width, args.height) {
        (None, None) => None,
        (Some(width), Some(height)) => {
            check_window_size("session-open", width, height)?;
            Some([width, height])
        }
        _ => return Err("session-open: 'width' and 'height' go together".to_string()),
    };
    let bench = args.bench.unwrap_or(false);
    // A benchmark runs at its own pace.
    let play = bench || args.play.unwrap_or(false);
    // A full path is only ever a known project's own preview; the demo has
    // none.
    if let Some(file) = &args.file
        && !relative(file)
        && !known
            .as_deref()
            .is_some_and(|project| staged(project, file))
    {
        return Err(leaves(file));
    }
    let mut launch = defaults.launch.clone();
    if bench {
        launch.command = LaunchCommand::Bench;
    }
    launch.vsync = args.vsync.or(launch.vsync);
    launch.hud = args.hud.or(launch.hud);
    // Between calls the wall clock runs on while no frame draws.
    if !play && launch.fixed_frame_rate.is_none() {
        launch.fixed_frame_rate = Some(SimTiming::TICK_RATE);
    }
    for (flag, value) in [
        ("window-mode", &args.window_mode),
        ("graphics-quality", &args.graphics_quality),
    ] {
        if let Some(value) = value {
            launch
                .set(flag, Some(value))
                .map_err(|e| format!("session-open: {e}"))?;
        }
    }
    // The demo is fetched only once the arguments alone refuse nothing.
    let project = match known {
        Some(project) => project,
        None => (defaults.demo)(status)
            .map_err(|e| format!("session-open: the demo could not be fetched: {e}"))?,
    };
    let source = match args.file {
        Some(file) => Source::File(in_project(&project, file)?),
        None => Source::App(args.app),
    };
    let settings = settings_in(&project, demo, defaults)?;
    let spec = SessionSpec {
        launch: settings
            .launch_under(&launch, &project)
            .map_err(|e| format!("session-open: {e}"))?,
        preferences: settings.preferences(),
        project,
        source,
        window_size,
        play,
        loading: false,
        fresh: false,
    };
    Ok(Asked {
        spec,
        demo,
        look: false,
    })
}

/// The settings a session in `project` runs under: the person's, under the
/// project's own unless it is the demo, which is nobody's project.
pub(super) fn settings_in(
    project: &Path,
    demo: bool,
    defaults: &Defaults,
) -> Result<ToolSettings, String> {
    if demo {
        return Ok(defaults.settings.current());
    }
    defaults
        .settings
        .in_project(project)
        .map_err(|e| format!("session-open: {e}"))
}

// The project folder asked for, one the server knows.
fn project(asked: Option<&Path>, defaults: &Defaults) -> Result<PathBuf, String> {
    let project = asked.map_or_else(
        || defaults.project.clone(),
        |path| defaults.project.join(path),
    );
    if !project.is_dir() {
        return Err(format!(
            "session-open: no project folder at {}",
            project.display()
        ));
    }
    // Where a server started there opens a session that names no project.
    if crate::per_user::is_home(&project) {
        return Err(format!(
            "session-open: {} is your home directory, which is not a project; name the \
             project folder to open as 'project'",
            project.display()
        ));
    }
    if !defaults.projects.admits(&project) {
        return Err(format!(
            "session-open: {} is not a project this server knows; start `cn mcp` \
             in it, or list it under `projects` in the tool's {}",
            project.display(),
            settings::FILE
        ));
    }
    Ok(project)
}

// Whether `file` is, by its full path, one of the worlds the tools keep to
// preview an agent's work in `project`: a `.jsonl` file directly in the
// project's own preview folder, which no link leads out of it.
fn staged(project: &Path, file: &Path) -> bool {
    let previews = previews_of(project);
    file.is_absolute()
        && file.parent() == Some(&previews)
        && file.extension().is_some_and(|ext| ext == DATA_EXTENSION)
        && crate::project::previews_stay(project, &previews).is_ok()
        && matches!(
            (previews.canonicalize(), file.canonicalize()),
            (Ok(kept), Ok(real)) if real.is_file() && real.starts_with(&kept)
        )
}

// A file named relative to `project`, which neither its path nor a link on it
// leaves, or one of the worlds [`staged`] for it, by its full path.
fn in_project(project: &Path, file: PathBuf) -> Result<PathBuf, String> {
    if staged(project, &file) {
        return Ok(file);
    }
    if !project.join(&file).is_file() {
        return Err(format!(
            "session-open: no file {} in {}",
            file.display(),
            project.display()
        ));
    }
    let linked_out = match (project.canonicalize(), project.join(&file).canonicalize()) {
        (Ok(root), Ok(real)) => !real.starts_with(root),
        _ => false,
    };
    if relative(&file) && !linked_out {
        Ok(file)
    } else {
        Err(leaves(&file))
    }
}

// Whether `file`'s path alone stays in the project it is named in.
fn relative(file: &Path) -> bool {
    file.components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
}

fn leaves(file: &Path) -> String {
    format!(
        "session-open: 'file' names a file in the project, and {} leaves it",
        file.display()
    )
}

/// The frames a `session-step` call asks for.
pub(super) fn frames(args: Args) -> Result<u64, String> {
    #[derive(serde::Deserialize)]
    struct StepArgs {
        #[serde(default = "one")]
        frames: u64,
    }
    fn one() -> u64 {
        1
    }
    match args.parse::<StepArgs>()?.frames {
        0 => Err("session-step: 'frames' must be at least 1".to_string()),
        frames => Ok(frames),
    }
}

#[cfg(test)]
mod tests {
    use concinnity_engine::settings::QualityPreset;
    use concinnity_engine::window::WindowMode;
    use concinnity_testing::TempTree;
    use serde_json::json;

    use super::*;

    fn arguments(name: &str, value: Value) -> Args {
        let Value::Object(map) = value else {
            panic!("arguments are an object");
        };
        find(name).expect(name).arguments(map).expect("they fit")
    }

    fn open(value: Value) -> Result<SessionSpec, String> {
        open_in(&TempTree::new(), value)
    }

    fn open_in(project: &TempTree, value: Value) -> Result<SessionSpec, String> {
        ask(project, value, THE_DEMO).map(|asked| asked.spec)
    }

    // Where the demo is, for a server that has it. Nothing reads it.
    const DEMO: &str = "kept/demo";

    const THE_DEMO: demo::Fetch = |_| Ok(PathBuf::from(DEMO));
    const NO_DEMO: demo::Fetch = |_| Err(std::io::Error::other("offline"));

    fn ask(project: &TempTree, value: Value, demo: demo::Fetch) -> Result<Asked, String> {
        project.write("known/app.jsonl", b"");
        project.write("unknown/app.jsonl", b"");
        let defaults = Defaults {
            project: project.path().to_path_buf(),
            launch: LaunchArgs {
                graphics_validation: Some(true),
                ..LaunchArgs::NONE
            },
            projects: Projects::new([project.path().to_path_buf(), project.join("known")]),
            demo,
            settings: Arc::new(LiveSettings::new(ToolSettings::default(), None)),
            graphics_api: |_| Platform::Vulkan,
            vendoring: Vendoring {
                root: None,
                host: None,
            },
            tools: |_, _, _, _| Ok(()),
        };
        asked(
            arguments("session-open", value),
            &defaults,
            &Reporter::none(),
        )
    }

    #[test]
    fn mcp_clients_are_not_offered_vendor_fetch() {
        let named = |caller| -> Vec<String> {
            list(caller)
                .iter()
                .map(|tool| tool["name"].as_str().unwrap().to_string())
                .collect()
        };
        assert!(named(Caller::Console).contains(&"vendor-fetch".to_string()));
        let mcp = named(Caller::Mcp);
        assert!(!mcp.contains(&"vendor-fetch".to_string()));
        assert!(mcp.contains(&"vendor-list".to_string()));
    }

    #[test]
    fn the_session_tools_lead_and_no_verb_repeats_one() {
        let listed = list(Caller::Console);
        assert_eq!(
            listed.len(),
            SESSION_TOOLS.len() + VENDOR_TOOLS.len() + catalog::all().count()
        );
        assert_eq!(listed[0]["name"], "session-open");
        let host = SESSION_TOOLS.iter().map(|t| t.name);
        for name in host.chain(VENDOR_TOOLS.iter().map(|t| t.name)) {
            assert!(catalog::find(name).is_none(), "{name}");
        }
    }

    #[test]
    fn a_bare_open_is_the_projects_application_under_the_process_launch() {
        let spec = open(json!({})).expect("a session");
        assert_eq!(spec.source, Source::App(None));
        assert_eq!(spec.window_size, None);
        assert!(!spec.play);
        assert_eq!(spec.launch.graphics_validation, Some(true));
    }

    // A session left waiting between calls would else see the wait as one long
    // frame.
    #[test]
    fn only_a_gated_session_steps_the_same_time_every_frame() {
        let rate = |value| open(value).unwrap().launch.fixed_frame_rate;
        assert_eq!(rate(json!({})), Some(SimTiming::TICK_RATE));
        assert_eq!(rate(json!({ "play": true })), None);
        assert_eq!(rate(json!({ "bench": true })), None);
    }

    #[test]
    fn a_benchmark_draws_freely_under_the_bench_command() {
        let spec = open(json!({ "bench": true })).expect("a session");
        assert!(spec.launch.benchmarks());
        assert!(spec.play);
        assert!(!open(json!({ "play": true })).unwrap().launch.benchmarks());
    }

    #[test]
    fn the_demo_is_opened_where_it_was_fetched() {
        let tree = TempTree::new();
        let asked = ask(&tree, json!({ "demo": true }), THE_DEMO).expect("a session");
        assert!(asked.demo);
        assert_eq!(asked.spec.project, PathBuf::from(DEMO));
        assert_eq!(asked.spec.source, Source::App(None));
        assert!(!ask(&tree, json!({}), NO_DEMO).expect("a session").demo);

        let refused = ask(&tree, json!({ "demo": true }), NO_DEMO).expect_err("no demo");
        assert_eq!(
            refused,
            "session-open: the demo could not be fetched: offline"
        );
    }

    #[test]
    fn arguments_that_refuse_by_themselves_do_so_before_the_demo_is_fetched() {
        let tree = TempTree::new();
        for (arguments, refusal) in [
            (
                json!({ "file": "a.jsonl", "app": "a" }),
                "takes 'file' or 'app', not both",
            ),
            (json!({ "width": 640 }), "'width' and 'height' go together"),
            (json!({ "file": "../a.jsonl" }), "../a.jsonl leaves it"),
        ] {
            let mut arguments = arguments;
            arguments["demo"] = json!(true);
            let refused = ask(&tree, arguments, NO_DEMO).expect_err("refused");
            assert!(refused.contains(refusal), "{refused}");
        }
    }

    #[test]
    fn every_argument_reaches_the_session() {
        let tree = TempTree::new();
        tree.write("arena.jsonl", b"");
        let spec = open_in(
            &tree,
            json!({
                "file": "arena.jsonl",
                "width": 640,
                "height": 360,
                "window_mode": "borderless",
                "graphics_quality": "low",
                "vsync": false,
                "hud": false,
                "play": true,
            }),
        )
        .expect("a session");
        assert_eq!(spec.source, Source::File("arena.jsonl".into()));
        assert_eq!(spec.window_size, Some([640, 360]));
        assert_eq!(spec.launch.window_mode, Some(WindowMode::Borderless));
        assert_eq!(spec.launch.graphics_quality, Some(QualityPreset::Low));
        assert_eq!(spec.launch.vsync, Some(false));
        assert_eq!(spec.launch.hud, Some(false));
        assert!(spec.play);
    }

    #[test]
    fn arguments_that_do_not_go_together_are_refused() {
        for (arguments, needle) in [
            (json!({ "file": "a.jsonl", "app": "A" }), "not both"),
            (json!({ "demo": true, "project": "known" }), "not both"),
            (json!({ "width": 640 }), "go together"),
            (json!({ "width": 0, "height": 360 }), "must be 1 to"),
            (json!({ "project": "no/such/folder" }), "no project folder"),
            (
                json!({ "project": "unknown" }),
                "not a project this server knows",
            ),
            (json!({ "file": "../a.jsonl" }), "leaves it"),
            (json!({ "file": "/etc/a.jsonl" }), "leaves it"),
        ] {
            let refused = open(arguments).expect_err(needle);
            assert!(refused.starts_with("session-open: "), "{refused}");
            assert!(refused.contains(needle), "{refused}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_out_of_the_project_is_refused() {
        let tree = TempTree::new();
        tree.write("outside.jsonl", b"");
        tree.write("known/app.jsonl", b"");
        std::os::unix::fs::symlink(tree.join("outside.jsonl"), tree.join("known/linked.jsonl"))
            .unwrap();
        std::os::unix::fs::symlink(tree.join("known/app.jsonl"), tree.join("known/near.jsonl"))
            .unwrap();
        let refused = open_in(&tree, json!({ "project": "known", "file": "linked.jsonl" }))
            .expect_err("a link out");
        assert!(refused.contains("leaves it"), "{refused}");
        assert!(open_in(&tree, json!({ "project": "known", "file": "near.jsonl" })).is_ok());
    }

    // A world the tools keep to preview a project's work is opened by its
    // full path, asked for as a session is; no other absolute path is, another
    // project's preview included, and the demo has none.
    #[test]
    fn only_the_projects_own_preview_is_opened_by_its_full_path() {
        let tree = TempTree::new();
        let (project, other) = (tree.join("known"), tree.join("unknown"));
        // There before its previews are, which are kept by where it really is.
        for folder in [&project, &other] {
            std::fs::create_dir_all(folder).unwrap();
        }
        let stage = |project: &Path, name: &str| {
            let folder = previews_of(project);
            std::fs::create_dir_all(&folder).unwrap();
            let file = folder.join(name);
            std::fs::write(&file, b"").unwrap();
            file
        };
        let own = stage(&project, "lamps.jsonl");
        let open = |file: &Path, more: Value| {
            let mut arguments = json!({ "project": "known", "file": file });
            arguments
                .as_object_mut()
                .unwrap()
                .extend(more.as_object().unwrap().clone());
            open_in(&tree, arguments)
        };

        let spec = open(&own, json!({})).expect("the project's own preview");
        assert_eq!(spec.source, Source::File(own.clone()));
        let refused = |file: &Path| {
            let why = open(file, json!({})).expect_err("not this project's preview");
            assert!(why.contains("leaves it"), "{}: {why}", file.display());
        };
        refused(&stage(&other, "lamps.jsonl"));
        refused(&stage(&project, "notes.txt"));
        refused(&tree.write("outside.jsonl", b""));
        #[cfg(unix)]
        {
            let linked = previews_of(&project).join("linked.jsonl");
            std::os::unix::fs::symlink(tree.join("outside.jsonl"), &linked).unwrap();
            refused(&linked);
        }
        let demo = open_in(&tree, json!({ "demo": true, "file": own }));
        assert!(demo.expect_err("the demo's").contains("leaves it"));
    }

    #[test]
    fn a_file_that_is_not_there_is_refused() {
        let refused = open(json!({ "file": "missing.jsonl" })).expect_err("no such file");
        assert!(
            refused.starts_with("session-open: no file missing.jsonl in "),
            "{refused}"
        );
    }

    #[test]
    fn a_project_the_server_knows_is_opened() {
        let spec = open(json!({ "project": "known", "file": "./app.jsonl" })).expect("a session");
        assert!(
            spec.project.ends_with("known"),
            "{}",
            spec.project.display()
        );
        assert_eq!(spec.source, Source::File("./app.jsonl".into()));
    }

    #[test]
    fn a_step_is_one_frame_unless_it_says_and_never_none() {
        let frames_of = |value| frames(arguments("session-step", value));
        assert_eq!(frames_of(json!({})), Ok(1));
        assert_eq!(frames_of(json!({ "frames": 30 })), Ok(30));
        assert!(frames_of(json!({ "frames": 0 })).is_err());
    }
}
