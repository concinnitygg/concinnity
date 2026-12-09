//! The tools the host itself answers: opening, stepping, reading and closing a
//! session. They are listed ahead of the verbs a session answers, whether or not
//! one is open, so a client sees one stable surface.

use std::path::{Path, PathBuf};

use concinnity_engine::launch::{LaunchArgs, QUALITY_PRESET_VALUES, WINDOW_MODE_VALUES};
use serde_json::Value;

use crate::api::catalog;
use crate::api::topic::Topic;
use crate::api::transport::tools::descriptor;
use crate::api::verb::{Access, Args, Kind, Tool, optional};
use crate::api::verbs::render::check_window_size;
use crate::session::{SessionSpec, Source, Ui};

/// Which session tool a call is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SessionCall {
    Open,
    Step,
    Status,
    Close,
}

/// A tool the host answers.
pub(crate) type SessionTool = Tool<SessionCall>;

pub(crate) const SESSION_TOOLS: &[SessionTool] = &[
    Tool {
        name: "session-open",
        topic: Topic::Session,
        description: "Open a session and draw its first frame: a .jsonl file compiled in memory and reloaded as its files change, or the project's application cooked and played. One session is open at a time on this machine, and none beside a benchmark. It draws only while a call is in flight or when `session-step` asks.",
        access: Access::Mutating,
        params: &[
            optional(
                "file",
                Kind::Name,
                "A .jsonl file to open, relative to the project. Defaults to the project's application.",
            ),
            optional(
                "app",
                Kind::Name,
                "The application to open, by its `AppConfig` name. Defaults to the project's only one.",
            ),
            optional(
                "project",
                Kind::Name,
                "The project's folder. Defaults to the folder the server was started in.",
            ),
            optional(
                "editor",
                Kind::Flag,
                "Open the editor over the world. Defaults to false.",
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
        description: "Report whether a session is open, with its world, graphics API, frames drawn and the errors it has logged; or how the last one ended, when it ended by itself.",
        access: Access::ReadOnly,
        params: &[],
        run: SessionCall::Status,
    },
    Tool {
        name: "session-close",
        topic: Topic::Session,
        description: "Shut the open session down, wait until it is torn down, and report how it ended and every error it logged. A session that ended by itself is reported the same way.",
        access: Access::Mutating,
        params: &[],
        run: SessionCall::Close,
    },
];

/// Every tool the host serves, as `tools/list` entries.
pub(in crate::api) fn list() -> Vec<Value> {
    let session = SESSION_TOOLS.iter().map(descriptor);
    session.chain(catalog::all().map(descriptor)).collect()
}

/// The session tool named `name`.
pub(super) fn find(name: &str) -> Option<&'static SessionTool> {
    SESSION_TOOLS.iter().find(|tool| tool.name == name)
}

/// What every session starts from: the folder the server was started in, and
/// the launch fixed for the process.
#[derive(Debug, Clone)]
pub(in crate::api) struct Defaults {
    pub(in crate::api) project: PathBuf,
    pub(in crate::api) launch: LaunchArgs,
}

#[derive(Default, serde::Deserialize)]
#[serde(default)]
struct OpenArgs {
    file: Option<PathBuf>,
    app: Option<String>,
    project: Option<PathBuf>,
    editor: bool,
    width: Option<u32>,
    height: Option<u32>,
    window_mode: Option<String>,
    graphics_quality: Option<String>,
    vsync: Option<bool>,
    hud: Option<bool>,
}

/// The session a `session-open` call asks for.
pub(super) fn spec(args: Args, defaults: &Defaults) -> Result<SessionSpec, String> {
    let args: OpenArgs = args.parse()?;
    let source = match (args.file, args.app) {
        (Some(_), Some(_)) => {
            return Err("session-open: takes 'file' or 'app', not both".to_string());
        }
        (Some(file), None) => Source::File(file),
        (None, app) => Source::App(app),
    };
    let window_size = match (args.width, args.height) {
        (None, None) => None,
        (Some(width), Some(height)) => {
            check_window_size("session-open", width, height)?;
            Some([width, height])
        }
        _ => return Err("session-open: 'width' and 'height' go together".to_string()),
    };
    let mut launch = defaults.launch.clone();
    launch.vsync = args.vsync.or(launch.vsync);
    launch.hud = args.hud.or(launch.hud);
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
    Ok(SessionSpec {
        project: project(args.project.as_deref(), &defaults.project)?,
        source,
        ui: if args.editor { Ui::Editor } else { Ui::Bare },
        window_size,
        launch,
    })
}

fn project(asked: Option<&Path>, default: &Path) -> Result<PathBuf, String> {
    let project = asked.map_or_else(|| default.to_path_buf(), |path| default.join(path));
    if project.is_dir() {
        Ok(project)
    } else {
        Err(format!(
            "session-open: no project folder at {}",
            project.display()
        ))
    }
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
        let project = TempTree::new();
        let defaults = Defaults {
            project: project.path().to_path_buf(),
            launch: LaunchArgs {
                graphics_validation: Some(true),
                ..LaunchArgs::NONE
            },
        };
        spec(arguments("session-open", value), &defaults)
    }

    #[test]
    fn the_session_tools_lead_and_no_verb_repeats_one() {
        let listed = list();
        assert_eq!(listed.len(), SESSION_TOOLS.len() + catalog::all().count());
        assert_eq!(listed[0]["name"], "session-open");
        for tool in SESSION_TOOLS {
            assert!(catalog::find(tool.name).is_none(), "{}", tool.name);
        }
    }

    #[test]
    fn a_bare_open_is_the_projects_application_under_the_process_launch() {
        let spec = open(json!({})).expect("a session");
        assert_eq!(spec.source, Source::App(None));
        assert_eq!(spec.ui, Ui::Bare);
        assert_eq!(spec.window_size, None);
        assert_eq!(spec.launch.graphics_validation, Some(true));
    }

    #[test]
    fn every_argument_reaches_the_session() {
        let spec = open(json!({
            "file": "arena.jsonl",
            "editor": true,
            "width": 640,
            "height": 360,
            "window_mode": "borderless",
            "graphics_quality": "low",
            "vsync": false,
            "hud": false,
        }))
        .expect("a session");
        assert_eq!(spec.source, Source::File("arena.jsonl".into()));
        assert_eq!(spec.ui, Ui::Editor);
        assert_eq!(spec.window_size, Some([640, 360]));
        assert_eq!(spec.launch.window_mode, Some(WindowMode::Borderless));
        assert_eq!(spec.launch.graphics_quality, Some(QualityPreset::Low));
        assert_eq!(spec.launch.vsync, Some(false));
        assert_eq!(spec.launch.hud, Some(false));
    }

    #[test]
    fn arguments_that_do_not_go_together_are_refused() {
        for (arguments, needle) in [
            (json!({ "file": "a.jsonl", "app": "A" }), "not both"),
            (json!({ "width": 640 }), "go together"),
            (json!({ "width": 0, "height": 360 }), "must be 1 to"),
            (json!({ "project": "no/such/folder" }), "no project folder"),
        ] {
            let refused = open(arguments).expect_err(needle);
            assert!(refused.starts_with("session-open: "), "{refused}");
            assert!(refused.contains(needle), "{refused}");
        }
    }

    #[test]
    fn a_step_is_one_frame_unless_it_says_and_never_none() {
        let frames_of = |value| frames(arguments("session-step", value));
        assert_eq!(frames_of(json!({})), Ok(1));
        assert_eq!(frames_of(json!({ "frames": 30 })), Ok(30));
        assert!(frames_of(json!({ "frames": 0 })).is_err());
    }
}
