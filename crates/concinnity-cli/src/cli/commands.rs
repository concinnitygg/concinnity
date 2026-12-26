// The command tree itself: every subcommand `cn` accepts and the
// arguments it takes. Parsing only -- what each command does lives behind
// `dispatch`.
use std::path::Path;

use concinnity_engine::launch::{LaunchArgs, Preferences};

use super::launch_args::{BenchScope, HostScope, LaunchArgsArg, RunScope};
use super::value_enums::{BundleFormatArg, ControlArg, RunPlatformArg, SkillTargetArg};
use crate::command::Target;

/// Where `cn export` writes when no `--out` is given.
pub(crate) const DEFAULT_EXPORT_DIR: &str = "dist";

// Each command's rustdoc is its `--help` text and its section of the command
// line reference: the first line is the summary, and the ```sh block lists
// examples, each a whole command line.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum Commands {
    /// Cook assets into binary blobs
    ///
    /// Compiles the application, or the file `-f` names, into the blobs a run
    /// loads and writes `cook-lock.json`, showing each step as it runs and the
    /// warnings the build raises.
    ///
    /// ```sh
    /// cn cook
    /// cn cook --app Arena
    /// cn cook -f arena.jsonl --verbose
    /// ```
    #[command(name = "cook", verbatim_doc_comment)]
    Cook(CookArgs),

    /// Validate assets without cooking them
    ///
    /// Without `-f`, checks the project's applications and every `.jsonl` file
    /// in its `assets/` folder, skipping hidden files and directories. A file
    /// another one includes is checked within it, so it may use what its
    /// includer declares. Each problem names the file and line it is written at.
    ///
    /// ```sh
    /// cn check
    /// cn check -f arena.jsonl
    /// ```
    #[command(name = "check", verbatim_doc_comment)]
    Check(CheckArgs),

    /// Run an application
    ///
    /// Without `-f`, cooks the application and runs the blobs it writes, or
    /// runs the cooked blobs already in place when there is no application. A
    /// project with several applications picks one with `--app`. With `-f`,
    /// cooks the named file in memory. A save applies its changes to the
    /// running world where it can, else restarts the world in the same window
    /// with the camera where it was, unless the save edits the camera.
    ///
    /// `--platform web` exports the application's web build into a temporary
    /// folder and serves it to a browser on this machine until stopped.
    ///
    /// ```sh
    /// cn run
    /// cn run --app Arena
    /// cn run -f arena.jsonl
    /// cn run --graphics-api vulkan --graphics-quality high --no-vsync
    /// cn run --platform web
    /// cn run --platform web --from dist/Arena-web
    /// ```
    #[command(name = "run", verbatim_doc_comment)]
    Run(RunArgs),

    /// Benchmark an application and print what its frames cost
    ///
    /// Finds its application the way `run` does, and prints the frame costs
    /// when the run ends. It is refused while a session is open or another
    /// benchmark holds the GPU.
    ///
    /// The run follows your settings and the choices made in the app's own
    /// menus, as `run` does. With `--state-dir` it uses neither and changes
    /// neither, so two runs differ only by what you changed between them.
    ///
    /// ```sh
    /// cn bench
    /// cn bench --start-at 10 --stop-at 40 --screenshot-at 20:mid.png
    /// cn bench --state-dir target/bench --report target/bench.json
    /// ```
    #[command(name = "bench", verbatim_doc_comment)]
    Bench(BenchArgs),

    /// Add assets to a file
    ///
    /// Adds to the file `-f` names, else to the application. With no
    /// application, starts one named after the project's directory, as in
    /// `pong.jsonl`, and writes a `.gitignore` for the folders the tools write
    /// to, unless the settings say not to.
    ///
    /// Each TARGET is one of:
    ///
    /// - A file path, such as `assets/shaders/pbr.hlsl` or
    ///   `assets/models/scene.glb`, relative to the working directory as any
    ///   command's is. The line added names it from the project's directory. A
    ///   file outside the project's assets folder is refused, and nothing is
    ///   copied. The type comes from the file extension or the JSON `type` field. A `.jsonl` file
    ///   joins with an `Include` line, once its lines parse and it declares no
    ///   `AppConfig`.
    /// - A directory, such as `assets/props/`, in the assets folder and named the
    ///   same way. Each `.jsonl` file under it joins as a file does, unless the
    ///   file added to or another file there already includes it. Run it again
    ///   to add the files that are new since.
    /// - A type name, such as `PointLight`. The asset takes the type's
    ///   registered default args.
    /// - A whole entry, such as `'["Window", {}]'`.
    ///
    /// Only the file changes; `run` and `cook` compile it. Every target
    /// resolves before the file is written, so one bad target adds nothing.
    ///
    /// ```sh
    /// cn add assets/models/scene.glb assets/sky.hdr
    /// cn add assets/props/outdoor.jsonl
    /// cn add assets/props/
    /// cn add assets/models/scene.glb --template minimal-3d-world
    /// cn add PointLight --id lamp
    /// cn add '["Window", {}]'
    /// cn add PointLight --id lamp -f assets/props/lights.jsonl
    /// ```
    #[command(name = "add", verbatim_doc_comment)]
    Add(AddArgs),

    /// Remove an asset from a file by its id
    ///
    /// Removes from the file `-f` names, else from the application. ID is the
    /// `$id` an entry declares in its args, or the `<Type>#<ordinal>` handle of
    /// an anonymous one. Only the file changes; `run` and `cook` compile it.
    ///
    /// ```sh
    /// cn rm lamp
    /// cn rm 'Prop#3' -f assets/props/outdoor.jsonl
    /// ```
    #[command(name = "rm", verbatim_doc_comment)]
    Rm(RmArgs),

    /// List all declared assets
    ///
    /// ```sh
    /// cn list
    /// cn list --expanded --systems
    /// ```
    #[command(name = "list", verbatim_doc_comment)]
    List(ListArgs),

    /// Print an asset's effective entry from the expanded assets
    ///
    /// Prints the whole line for ID as the cook sees it, including assets that
    /// only exist through cook-time expansion or injection. The line can be
    /// pasted into the file as it stands to override a default.
    ///
    /// ```sh
    /// cn explain lamp
    /// cn explain 'Window#0' -f arena.jsonl
    /// ```
    #[command(name = "explain", verbatim_doc_comment)]
    Explain(ExplainArgs),

    /// Print the reference: the topic list, one page, or a search
    ///
    /// The asset, command line and API references come from what is compiled
    /// into this build, so they need no source tree and match it exactly.
    /// Without a TOPIC, lists every topic with a one-line summary. With one,
    /// prints that page. `--search` lists the pages that mention a word.
    ///
    /// ```sh
    /// cn docs
    /// cn docs PointLight
    /// cn docs assets
    /// cn docs cli
    /// cn docs --search collider
    /// ```
    #[command(name = "docs", verbatim_doc_comment)]
    Docs(DocsArgs),

    /// Install a skill that teaches a coding agent how to use Concinnity
    ///
    /// Run it again after upgrading to refresh the skill.
    ///
    /// ```sh
    /// cn install-skill claude
    /// cn install-skill codex
    /// ```
    #[command(name = "install-skill", verbatim_doc_comment)]
    InstallSkill(InstallSkillArgs),

    /// Package an application for distribution
    ///
    /// Cooks the application and bundles it with the player. A project with
    /// several applications exports one at a time, picked with `--app`. A web
    /// export is a folder for any static web server: the page, its player and
    /// the application's data.
    ///
    /// ```sh
    /// cn export
    /// cn export --app Arena --version 1.2.0 --format dir --out build
    /// cn export --platform web --format dir
    /// ```
    #[command(name = "export", verbatim_doc_comment)]
    Export(ExportArgs),

    /// Run the Concinnity server for this folder
    ///
    /// Starts the server that hosts sessions on this machine and prints its
    /// page's address. When one is already running, this folder joins it
    /// instead. A bare `cn` on a terminal does the same and has the
    /// server open its page in a browser. MCP clients reach the same server
    /// through `cn mcp`. Only this machine reaches the server, and
    /// only the page it opens or the address it prints reaches the page's
    /// calls. The graphics
    /// flags hold for every session of a server this starts; one already
    /// running keeps its own until it is restarted.
    ///
    /// ```sh
    /// cn serve
    /// cn serve --port 9100
    /// cn serve --graphics-api vulkan --no-graphics-validation
    /// ```
    #[command(name = "serve", verbatim_doc_comment)]
    Serve(ServeArgs),

    /// Serve the Concinnity API to an MCP client
    ///
    /// An MCP client spawns it and speaks JSON-RPC to it over stdin and
    /// stdout; it ends when the client closes stdin. It drives the server
    /// `cn` runs, or hosts sessions itself when none is running. A
    /// session opens the folder it was started in unless it names another the
    /// server knows. Its tools open, inspect, edit and drive an application,
    /// one session at a time, and `cn docs api` lists them. The graphics
    /// flags hold for the sessions it hosts itself.
    ///
    /// ```sh
    /// cn mcp
    /// cn mcp --standalone
    /// cn mcp --graphics-api vulkan --no-graphics-validation
    /// ```
    #[command(name = "mcp", verbatim_doc_comment)]
    Mcp(McpArgs),

    /// Fetch the pinned third-party binaries the engine uses
    ///
    /// Downloads them into the workspace's `vendor/` directory, or a per-user
    /// one outside a workspace.
    ///
    /// ```sh
    /// cn vendor
    /// cn vendor dxc tint
    /// cn vendor streamline xess
    /// cn vendor --status
    /// ```
    #[command(name = "vendor", verbatim_doc_comment)]
    Vendor(VendorArgs),

    /// Update cn and the player to the latest release
    ///
    /// When a newer stable release is out, installs it beside the current one
    /// and switches `cn` to it. A `cn` that is running keeps the release it
    /// started from until it is restarted. In a folder unpacked from a release
    /// zip, replaces the release in place.
    ///
    /// ```sh
    /// cn update
    /// ```
    #[command(name = "update", verbatim_doc_comment)]
    Update,

    /// Print the version
    ///
    /// ```sh
    /// cn version
    /// ```
    #[command(name = "version", verbatim_doc_comment)]
    Version,
}

impl Commands {
    // The launch a running command asks for, `quiet` from the root command.
    // `None` for a command that runs nothing.
    pub(crate) fn launch_args(&self, quiet: bool) -> Option<LaunchArgs> {
        let args = match self {
            Self::Run(a) => &a.launch.args,
            Self::Bench(a) => &a.launch.args,
            Self::Serve(a) => &a.host.launch.args,
            Self::Mcp(a) => &a.host.launch.args,
            _ => return None,
        };
        Some(LaunchArgs {
            quiet,
            ..args.clone()
        })
    }
}

impl Commands {
    // The launch of a command that runs an app here itself, which the tool's
    // settings fill in: not in a browser, and not as a server's session.
    pub(crate) fn app_launch_mut(&mut self) -> Option<&mut LaunchArgs> {
        match self {
            Self::Run(a) if a.platform.is_none() && a.control.control.is_none() => {
                Some(&mut a.launch.args)
            }
            Self::Bench(a) if a.control.control.is_none() => Some(&mut a.launch.args),
            _ => None,
        }
    }

    // The folder a run keeps its settings, saves and caches in instead of the
    // person's.
    pub(crate) fn state_dir(&self) -> Option<&Path> {
        match self {
            Self::Bench(a) => a.state_dir.as_deref(),
            _ => None,
        }
    }

    // Whether the command builds what an agent wrote, and so reads only what an
    // agent sees of the project.
    pub(crate) fn builds_for_an_agent(&self) -> bool {
        matches!(self, Self::Cook(a) if a.seen)
    }

    // Whether a server started the command to export an app.
    pub(crate) fn exports_for_a_server(&self) -> bool {
        matches!(self, Self::Export(a) if a.control.is_some())
    }

    // Whether the command works on the project in the folder it runs in, as
    // every command does but the ones about the tool itself and the ones that
    // host sessions, which start with no project where there is none.
    pub(crate) fn opens_project(&self) -> bool {
        !matches!(
            self,
            Self::Docs(_)
                | Self::InstallSkill(_)
                | Self::Serve(_)
                | Self::Mcp(_)
                | Self::Vendor(_)
                | Self::Update
                | Self::Version
        )
    }

    // The flags of a command that hosts sessions.
    pub(crate) fn host(&self) -> Option<&HostArgs> {
        match self {
            Self::Serve(a) => Some(&a.host),
            Self::Mcp(a) => Some(&a.host),
            _ => None,
        }
    }
}

// The file a command operates on. Flattened into every command that reads one
// from disk: `-f` names it, else the application `--app` names, else the only
// application. A named file that does not exist is an error.
#[derive(Debug, clap::Args)]
pub(crate) struct TargetArg {
    /// Path to a .jsonl file
    ///
    /// Defaults to the application: the .jsonl file directly in the project's
    /// directory that declares an `AppConfig`.
    #[arg(short = 'f', long, conflicts_with = "app")]
    file: Option<String>,

    /// The application to use when there are several, by its `AppConfig` name
    #[arg(long, value_name = "NAME")]
    app: Option<String>,
}

impl TargetArg {
    pub(crate) fn target(&self) -> Target<'_> {
        Target {
            file: self.file.as_deref(),
            app: self.app.as_deref(),
        }
    }
}

#[derive(Debug, clap::Args)]
pub(crate) struct RunArgs {
    #[command(flatten)]
    pub(crate) target: TargetArg,

    /// Run in a web browser instead of here
    #[arg(long, value_enum, conflicts_with = "control")]
    pub(crate) platform: Option<RunPlatformArg>,

    /// Serve the web export already in this folder
    #[arg(long, value_name = "DIR", requires = "platform", conflicts_with_all = ["file", "app"])]
    pub(crate) from: Option<std::path::PathBuf>,

    #[command(flatten)]
    pub(crate) launch: LaunchArgsArg<RunScope>,

    #[command(flatten)]
    pub(crate) control: ControlArgs,
}

#[derive(Debug, clap::Args)]
pub(crate) struct BenchArgs {
    #[command(flatten)]
    pub(crate) target: TargetArg,

    #[command(flatten)]
    pub(crate) launch: LaunchArgsArg<BenchScope>,

    /// Keep the settings, saves and caches of this run in DIR, a new folder or
    /// one an earlier run was given, and use none of your own or the project's
    #[arg(long, value_name = "DIR", conflicts_with = "control")]
    pub(crate) state_dir: Option<std::path::PathBuf>,

    #[command(flatten)]
    pub(crate) control: ControlArgs,
}

// How the server that started a run as one of its sessions drives it. Hidden:
// only the server passes them.
#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
pub(crate) struct ControlArgs {
    /// Take calls on stdin and answer them on stdout
    #[arg(long, value_enum, hide = true)]
    pub(crate) control: Option<ControlArg>,

    /// The window's width and height when it opens, over the world's own
    #[arg(long, value_name = "WxH", value_parser = window_size, hide = true, requires = "control")]
    pub(crate) window_size: Option<[u32; 2]>,

    /// What the person prefers for the app, as JSON
    #[arg(long, value_name = "JSON", value_parser = preferences, hide = true, requires = "control")]
    pub(crate) preferences: Option<Preferences>,

    /// Draw frames only when asked for
    #[arg(long, hide = true, requires = "control")]
    pub(crate) gated: bool,

    /// Show the application's cook in a loading window
    #[arg(long, hide = true, requires = "control")]
    pub(crate) loading: bool,

    /// Start without the player's saves and settings, and store neither
    #[arg(long, hide = true, requires = "control")]
    pub(crate) fresh: bool,
}

fn preferences(value: &str) -> Result<Preferences, String> {
    serde_json::from_str(value).map_err(|e| e.to_string())
}

// `WxH`, each side at least 1.
fn window_size(value: &str) -> Result<[u32; 2], String> {
    let bad = || format!("'{value}' is not WIDTHxHEIGHT");
    let (width, height) = value.split_once('x').ok_or_else(bad)?;
    let side = |side: &str| side.parse::<u32>().ok().filter(|&n| n > 0).ok_or_else(bad);
    Ok([side(width)?, side(height)?])
}

#[derive(Debug, clap::Args)]
pub(crate) struct AddArgs {
    #[command(flatten)]
    pub(crate) target: TargetArg,

    /// Paths to asset files or directories, type names, or entries like '["Window", {}]'
    #[arg(value_name = "TARGET", required = true)]
    pub(crate) targets: Vec<String>,

    /// The `$id` written into the file, for a single TARGET
    ///
    /// Without one, a file target's id comes from its file name, and a type
    /// name or an entry without one is added anonymous.
    #[arg(short, long)]
    pub(crate) id: Option<String>,

    /// Named scaffold preset used when a scene starts a new file
    ///
    /// `minimal-3d-world` adds a camera, sun, room and sky to the base
    /// scaffold. Ignored when the file already renders.
    #[arg(short = 't', long)]
    pub(crate) template: Option<String>,
}

#[derive(Debug, clap::Args)]
pub(crate) struct RmArgs {
    #[command(flatten)]
    pub(crate) target: TargetArg,

    /// The asset's `$id`, or the `<Type>#<ordinal>` of an anonymous one
    pub(crate) id: String,
}

#[derive(Debug, clap::Args)]
pub(crate) struct CheckArgs {
    /// Path to a .jsonl file
    ///
    /// Defaults to the project's applications and every `.jsonl` file in its
    /// `assets/` folder.
    #[arg(short = 'f', long)]
    pub(crate) file: Option<String>,
}

#[derive(Debug, clap::Args)]
pub(crate) struct ListArgs {
    #[command(flatten)]
    pub(crate) target: TargetArg,

    /// List the expanded assets the cook produces
    ///
    /// Cook-time macros are expanded and injected defaults included, each row
    /// tagged with where it came from: authored, injected or expanded.
    #[arg(long)]
    pub(crate) expanded: bool,

    /// List the systems these assets run, in order, each with the condition
    /// that includes it
    // Builds the world and reports `World::system_manifest()`, the same gates
    // the runtime runs at start, so it cannot drift.
    #[arg(long)]
    pub(crate) systems: bool,
}

#[derive(Debug, clap::Args)]
pub(crate) struct ExplainArgs {
    /// The asset's `$id`, or the `<Type>#<ordinal>` of an anonymous one
    pub(crate) id: String,

    #[command(flatten)]
    pub(crate) target: TargetArg,
}

#[derive(Debug, clap::Args)]
pub(crate) struct DocsArgs {
    /// The page to print: an asset type such as `PointLight`, `assets` for
    /// the index of every type, `cli` or `api`
    ///
    /// Case is ignored, and a link read off a page, such as `AppConfig.md`,
    /// names its target.
    #[arg(conflicts_with = "search")]
    pub(crate) topic: Option<String>,

    /// List the pages that mention WORD, ignoring case
    #[arg(long, value_name = "WORD")]
    pub(crate) search: Option<String>,
}

#[derive(Debug, clap::Args)]
pub(crate) struct InstallSkillArgs {
    /// The coding agent to write the skill for
    #[arg(value_enum)]
    pub(crate) target: SkillTargetArg,
}

#[derive(Debug, clap::Args)]
pub(crate) struct CookArgs {
    #[command(flatten)]
    pub(crate) target: TargetArg,

    /// Also show the cook's informational messages, such as each imported mesh
    #[arg(short, long)]
    pub(crate) verbose: bool,

    /// Read only the applications' own files and the visible files in the
    /// assets folder, as a cook of an agent's work does
    #[arg(long, hide = true)]
    pub(crate) seen: bool,
}

#[derive(Debug, clap::Args)]
pub(crate) struct VendorArgs {
    /// The components to fetch, every one when none is named
    #[arg(value_parser = clap::builder::PossibleValuesParser::new(crate::vendor::NAMES))]
    pub(crate) components: Vec<String>,

    /// Download again over an existing copy
    #[arg(long, conflicts_with = "status")]
    pub(crate) force: bool,

    /// Accept the components' terms without asking
    #[arg(long, conflicts_with = "status")]
    pub(crate) accept_licenses: bool,

    /// Report what is vendored and staged instead of fetching
    #[arg(long)]
    pub(crate) status: bool,
}

#[derive(Debug, clap::Args)]
pub(crate) struct ServeArgs {
    /// Listen on this port alone
    ///
    /// Without it, the port in the tool's settings or 8777, else the next free
    /// one after it.
    #[arg(long)]
    pub(crate) port: Option<u16>,

    /// Also answer the page Vite's dev server serves, on port 8777, where it
    /// sends the page's calls
    #[arg(long)]
    pub(crate) dev: bool,

    #[command(flatten)]
    pub(crate) host: HostArgs,
}

/// The flags of every command that hosts sessions.
#[derive(Debug, clap::Args)]
pub(crate) struct HostArgs {
    /// Read the tool's settings from this file instead of the per-user one
    #[arg(long, value_name = "FILE", alias = "config")]
    pub(crate) settings: Option<std::path::PathBuf>,

    #[command(flatten)]
    pub(crate) launch: LaunchArgsArg<HostScope>,
}

#[derive(Debug, clap::Args)]
pub(crate) struct McpArgs {
    /// Host sessions here over stdio alone, apart from any running server
    #[arg(long)]
    pub(crate) standalone: bool,

    /// Listen on this port alone when no server is running
    #[arg(long, conflicts_with = "standalone")]
    pub(crate) port: Option<u16>,

    #[command(flatten)]
    pub(crate) host: HostArgs,
}

#[derive(Debug, clap::Args)]
pub(crate) struct ExportArgs {
    #[command(flatten)]
    pub(crate) target: TargetArg,

    /// Override the application name
    #[arg(short = 'n', long)]
    pub(crate) name: Option<String>,

    /// Override the application version
    #[arg(long)]
    pub(crate) version: Option<String>,

    /// Target platform: this machine's (`macos`, `windows` or `linux`), or
    /// `web` for web browsers
    #[arg(long)]
    pub(crate) platform: Option<String>,

    /// Output directory for the exported app
    ///
    /// Defaults to `export_dir` in the tool's settings, or `dist`.
    #[arg(long)]
    pub(crate) out: Option<String>,

    /// Output format
    ///
    /// Defaults to `export_format` in the tool's settings, or `zip`.
    #[arg(long, value_enum)]
    pub(crate) format: Option<BundleFormatArg>,

    /// Also produce a .dmg wrapping the .app (macOS-only)
    #[arg(long)]
    pub(crate) dmg: bool,

    /// Ship no precompiled shaders, leaving a native player to compile them
    #[arg(long, hide = true)]
    pub(crate) no_shaders: bool,

    /// Take the server's word to start on stdin and tell it each step on stdout
    #[arg(long, value_enum, hide = true)]
    pub(crate) control: Option<ControlArg>,
}

// Argument-parsing tests. The engine-launching dispatch and the Metal re-exec
// are exercised by the `concinnity` package's `tests/cli.rs` integration
// tests, which run the built binary; these cover the clap surface -- the
// command tree, the per-subcommand defaults, and the value parsing -- without
// a process.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Cli;
    use clap::Parser;
    use concinnity_engine::gfx::view_modes::ShowFlags;
    use concinnity_engine::launch::LaunchCommand;
    use concinnity_engine::render::output::dlss::DlssPreset;
    use concinnity_engine::render::rt_accel::geom::RtDynamicMode;
    use concinnity_engine::settings::QualityPreset;
    use core::num::NonZeroU32;

    fn launch(argv: &[&str]) -> LaunchArgs {
        let cli = Cli::try_parse_from(argv).unwrap();
        cli.command
            .launch_args(cli.quiet)
            .expect("a launch command")
    }

    // Every launching command defaults every flag to absent, which the
    // engine resolves to today's behavior, and names its own launch command.
    #[test]
    fn the_launch_flags_default_to_absent_on_every_launch_command() {
        for (command, expected) in [("run", LaunchCommand::Run), ("bench", LaunchCommand::Bench)] {
            assert_eq!(
                launch(&["cn", command]),
                LaunchArgs {
                    command: expected,
                    ..LaunchArgs::NONE
                },
                "{command}"
            );
        }
        let cli = Cli::try_parse_from(["cn", "cook"]).unwrap();
        assert_eq!(cli.command.launch_args(false), None);
    }

    #[test]
    fn the_launch_flags_parse_on_every_launch_command() {
        for command in ["run", "bench"] {
            let args = launch(&[
                "cn",
                command,
                "--graphics-api",
                "vulkan",
                "--graphics-quality",
                "ultra",
                "--rt-dynamic",
                "rebuild",
                "--no-rt-skinned-geometry",
                "--dlss-preset",
                "m",
                "--fixed-frame-rate",
                "60",
                "--hide-pass",
                "reactive",
                "--hide-pass",
                "fog",
                "--hide-pass",
                "reactive",
            ]);
            assert_eq!(
                args.graphics_api,
                Some(concinnity_core::platform::Platform::Vulkan),
                "{command}"
            );
            assert_eq!(args.graphics_quality, Some(QualityPreset::Ultra));
            assert_eq!(args.rt_dynamic, Some(RtDynamicMode::Rebuild));
            assert_eq!(args.rt_skinned_geometry, Some(false));
            assert_eq!(args.dlss_preset, Some(DlssPreset::M));
            assert_eq!(args.fixed_frame_rate, NonZeroU32::new(60));
            assert_eq!(
                args.show,
                ShowFlags::all()
                    .with(ShowFlags::REACTIVE, false)
                    .with(ShowFlags::FOG, false),
            );
        }
    }

    #[test]
    fn only_bench_takes_the_bench_flags() {
        let args = launch(&[
            "cn",
            "bench",
            "--start-at",
            "2",
            "--stop-at",
            "30",
            "--screenshot-at",
            "4:start",
        ]);
        assert_eq!(args.start_at(), Some(2.0));
        assert_eq!(args.stop_at(), Some(30.0));
        assert_eq!(args.screenshot_at.len(), 1);
        for flag in ["--start-at", "--stop-at", "--screenshot-at"] {
            assert!(
                Cli::try_parse_from(["cn", "run", flag, "1"]).is_err(),
                "run {flag}"
            );
        }
    }

    // The flags the reworked command line dropped or renamed are refused.
    #[test]
    fn the_retired_flags_are_refused() {
        for argv in [
            &["cn", "run", "--benchmark"][..],
            &["cn", "run", "--serial"],
            &["cn", "run", "--serial-schedule"],
            &["cn", "run", "--screenshot", "a.png"],
            &["cn", "run", "--screenshots"],
            &["cn", "run", "--validation", "true"],
            &["cn", "run", "--fps-cap", "60"],
            &["cn", "run", "--frames", "60"],
            &["cn", "run", "--quality-preset", "ultra"],
            &["cn", "run", "--hide", "fog"],
            &["cn", "run", "--upscaling", "on"],
            &["cn", "run", "--debug-port"],
            &["cn", "bench", "--debug-port", "9100"],
            &["cn", "serve", "--http"],
            &["cn", "mcp", "--standalone", "--port", "9000"],
        ] {
            assert!(Cli::try_parse_from(argv).is_err(), "{argv:?}");
        }
    }

    #[test]
    fn the_retired_commands_are_unknown() {
        for command in ["build", "test", "debug", "editor", "edit", "ui"] {
            assert!(Cli::try_parse_from(["cn", command]).is_err(), "{command}");
        }
    }

    #[test]
    fn quiet_is_taken_before_or_after_the_command() {
        assert!(launch(&["cn", "-q", "run"]).quiet);
        assert!(launch(&["cn", "bench", "--quiet"]).quiet);
        assert!(!launch(&["cn", "run"]).quiet);
        assert!(Cli::try_parse_from(["cn", "cook", "-q"]).unwrap().quiet);
    }

    // A rate of 0 would stop the clock, so it is refused at the flag.
    #[test]
    fn a_zero_fixed_frame_rate_is_refused() {
        let parsed = Cli::try_parse_from(["cn", "run", "--fixed-frame-rate", "0"]);
        assert!(parsed.is_err());
    }

    #[test]
    fn run_takes_a_file() {
        let cli = Cli::try_parse_from(["cn", "run", "-f", "app.jsonl"]).unwrap();
        let Commands::Run(a) = &cli.command else {
            panic!("expected run");
        };
        assert_eq!(a.target.target(), Target::file("app.jsonl"));
        assert_eq!((a.platform, a.from.as_deref()), (None, None));
        assert_eq!(
            launch(&["cn", "run", "--no-graphics-validation"]).graphics_validation,
            Some(false)
        );
    }

    // A folder to serve only means something to a web run, which then has no
    // application to pick.
    #[test]
    fn run_takes_the_web_platform_and_a_folder_to_serve() {
        let run = |argv: &[&str]| Cli::try_parse_from([&["cn", "run"], argv].concat());
        let cli = run(&["--platform", "web", "--from", "dist/a"]).unwrap();
        let Commands::Run(a) = &cli.command else {
            panic!("expected run");
        };
        assert_eq!(a.platform, Some(RunPlatformArg::Web));
        assert_eq!(a.from.as_deref(), Some(Path::new("dist/a")));
        assert!(run(&["--platform", "web", "--app", "Arena"]).is_ok());
        assert!(run(&["--from", "dist/a"]).is_err());
        assert!(run(&["--platform", "web", "--from", "d", "--app", "Arena"]).is_err());
        assert!(run(&["--platform", "toaster"]).is_err());
    }

    #[test]
    fn run_takes_no_subcommand() {
        for argv in [["cn", "run", "send"], ["cn", "run", "screenshot"]] {
            assert!(Cli::try_parse_from(argv).is_err(), "{argv:?}");
        }
    }

    #[test]
    fn serve_takes_a_port_settings_and_the_process_wide_graphics_flags() {
        let cli = Cli::try_parse_from(["cn", "serve"]).unwrap();
        let Commands::Serve(a) = cli.command else {
            panic!("expected serve");
        };
        assert_eq!((a.port, a.dev, a.host.settings), (None, false, None));
        let cli = Cli::try_parse_from([
            "cn",
            "serve",
            "--port",
            "9100",
            "--dev",
            "--settings",
            "tool.json",
        ])
        .unwrap();
        let Commands::Serve(a) = cli.command else {
            panic!("expected serve");
        };
        assert_eq!(
            (a.port, a.dev, a.host.settings),
            (
                Some(9100),
                true,
                Some(std::path::PathBuf::from("tool.json"))
            )
        );

        let args = launch(&[
            "cn",
            "serve",
            "--graphics-api",
            "vulkan",
            "--no-graphics-validation",
        ]);
        assert_eq!(
            args.graphics_api,
            Some(concinnity_core::platform::Platform::Vulkan)
        );
        assert_eq!(args.graphics_validation, Some(false));
        assert!(Cli::try_parse_from(["cn", "serve", "--vsync"]).is_err());
    }

    #[test]
    fn mcp_stands_alone_or_takes_a_port() {
        let cli = Cli::try_parse_from(["cn", "mcp", "--standalone"]).unwrap();
        let Commands::Mcp(a) = cli.command else {
            panic!("expected mcp");
        };
        assert!(a.standalone);
        assert!(Cli::try_parse_from(["cn", "mcp", "--port", "9100"]).is_ok());
        assert!(
            launch(&["cn", "mcp", "--graphics-validation"])
                .graphics_validation
                .is_some()
        );
    }

    #[test]
    fn export_defaults() {
        let cli = Cli::try_parse_from(["cn", "export"]).unwrap();
        let Commands::Export(e) = &cli.command else {
            panic!("expected export");
        };
        assert!(e.out.is_none() && e.format.is_none());
        assert!(!e.dmg);
        assert!(!e.no_shaders);
    }

    #[test]
    fn export_rejects_an_unknown_format() {
        let err = Cli::try_parse_from(["cn", "export", "--format", "tarball"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::InvalidValue);
    }

    #[test]
    fn add_requires_a_target() {
        assert!(Cli::try_parse_from(["cn", "add"]).is_err());
        let cli = Cli::try_parse_from(["cn", "add", "Logger", "--id", "log"]).unwrap();
        let Commands::Add(a) = &cli.command else {
            panic!("expected add");
        };
        assert_eq!(a.targets, ["Logger"]);
        assert_eq!(a.id.as_deref(), Some("log"));
    }

    // Every command that reads one file takes the same optional `--file` or
    // `--app`, but not both, defaulting to the only application.
    #[test]
    fn the_file_commands_take_an_optional_file_or_app() {
        let target = |argv: &[&str]| -> (Option<String>, Option<String>) {
            let cli = Cli::try_parse_from(argv).unwrap();
            let arg = match &cli.command {
                Commands::Cook(a) => &a.target,
                Commands::Run(a) => &a.target,
                Commands::Bench(a) => &a.target,
                Commands::List(a) => &a.target,
                Commands::Export(a) => &a.target,
                Commands::Add(a) => &a.target,
                Commands::Rm(a) => &a.target,
                Commands::Explain(a) => &a.target,
                _ => panic!("expected a file command for {argv:?}"),
            };
            let t = arg.target();
            (t.file.map(str::to_string), t.app.map(str::to_string))
        };
        let file = |f: &str| (Some(f.to_string()), None);
        for command in [
            &["cook"][..],
            &["run"],
            &["bench"],
            &["list"],
            &["export"],
            &["add", "Logger"],
            &["rm", "log"],
            &["explain", "log"],
        ] {
            let argv = |extra: &[&'static str]| {
                let mut argv = vec!["cn"];
                argv.extend_from_slice(command);
                argv.extend_from_slice(extra);
                argv
            };
            assert_eq!(target(&argv(&[])), (None, None), "{command:?}");
            assert_eq!(target(&argv(&["-f", "w.jsonl"])), file("w.jsonl"));
            assert_eq!(target(&argv(&["--file", "w.jsonl"])), file("w.jsonl"));
            assert_eq!(
                target(&argv(&["--app", "Arena"])),
                (None, Some("Arena".to_string()))
            );
            assert!(
                Cli::try_parse_from(argv(&["-f", "w.jsonl", "--app", "Arena"])).is_err(),
                "{command:?} takes a file or an app, not both"
            );
        }
    }

    #[test]
    fn check_takes_an_optional_file() {
        let file = |argv: &[&str]| -> Option<String> {
            let cli = Cli::try_parse_from(argv).unwrap();
            let Commands::Check(a) = cli.command else {
                panic!("expected check");
            };
            a.file
        };
        assert_eq!(file(&["cn", "check"]), None);
        assert_eq!(
            file(&["cn", "check", "-f", "w.jsonl"]).as_deref(),
            Some("w.jsonl")
        );
    }

    #[test]
    fn cook_shows_its_messages_when_verbose() {
        let cli = Cli::try_parse_from(["cn", "cook", "-v"]).unwrap();
        let Commands::Cook(a) = &cli.command else {
            panic!("expected cook");
        };
        assert!(a.verbose);
    }

    #[test]
    fn list_flags_are_independent() {
        let cli = Cli::try_parse_from(["cn", "list"]).unwrap();
        let Commands::List(a) = &cli.command else {
            panic!("expected list");
        };
        assert!(!a.expanded);
        assert!(!a.systems);

        let cli = Cli::try_parse_from(["cn", "list", "--expanded", "--systems"]).unwrap();
        let Commands::List(a) = &cli.command else {
            panic!("expected list");
        };
        assert!(a.expanded);
        assert!(a.systems);
    }

    #[test]
    fn explain_requires_an_id() {
        assert!(Cli::try_parse_from(["cn", "explain"]).is_err());
        let cli = Cli::try_parse_from(["cn", "explain", "gfx", "-f", "w.jsonl"]).unwrap();
        let Commands::Explain(a) = &cli.command else {
            panic!("expected explain");
        };
        assert_eq!(a.id, "gfx");
        assert_eq!(a.target.target(), Target::file("w.jsonl"));
    }

    #[test]
    fn rm_requires_an_id() {
        assert!(Cli::try_parse_from(["cn", "rm"]).is_err());
        let cli = Cli::try_parse_from(["cn", "rm", "Prop#3"]).unwrap();
        let Commands::Rm(a) = &cli.command else {
            panic!("expected rm");
        };
        assert_eq!(a.id, "Prop#3");
    }

    #[test]
    fn add_takes_a_scaffold_template() {
        let cli =
            Cli::try_parse_from(["cn", "add", "scene.glb", "-t", "minimal-3d-world"]).unwrap();
        let Commands::Add(a) = &cli.command else {
            panic!("expected add");
        };
        assert_eq!(a.targets, ["scene.glb"]);
        assert_eq!(a.template.as_deref(), Some("minimal-3d-world"));
    }

    #[test]
    fn add_takes_several_targets() {
        let cli = Cli::try_parse_from(["cn", "add", "scene.fbx", "sky.hdr"]).unwrap();
        let Commands::Add(a) = &cli.command else {
            panic!("expected add");
        };
        assert_eq!(a.targets, ["scene.fbx", "sky.hdr"]);
    }

    #[test]
    fn docs_takes_no_arguments_or_a_search() {
        let cli = Cli::try_parse_from(["cn", "docs"]).unwrap();
        let Commands::Docs(a) = &cli.command else {
            panic!("expected docs");
        };
        assert_eq!((a.topic.as_deref(), a.search.as_deref()), (None, None));

        let cli = Cli::try_parse_from(["cn", "docs", "--search", "collider"]).unwrap();
        let Commands::Docs(a) = &cli.command else {
            panic!("expected docs");
        };
        assert_eq!(a.search.as_deref(), Some("collider"));
        assert!(Cli::try_parse_from(["cn", "docs", "--root", "."]).is_err());
    }

    #[test]
    fn install_skill_requires_a_known_target() {
        let cli = Cli::try_parse_from(["cn", "install-skill", "claude"]).unwrap();
        let Commands::InstallSkill(a) = &cli.command else {
            panic!("expected install-skill");
        };
        assert_eq!(a.target, SkillTargetArg::Claude);
        let cli = Cli::try_parse_from(["cn", "install-skill", "codex"]).unwrap();
        let Commands::InstallSkill(a) = &cli.command else {
            panic!("expected install-skill");
        };
        assert_eq!(a.target, SkillTargetArg::Codex);
        assert!(Cli::try_parse_from(["cn", "install-skill"]).is_err());
        assert!(Cli::try_parse_from(["cn", "install-skill", "copilot"]).is_err());
    }

    #[test]
    fn docs_takes_a_topic_but_not_with_a_search() {
        let cli = Cli::try_parse_from(["cn", "docs", "PointLight"]).unwrap();
        let Commands::Docs(a) = &cli.command else {
            panic!("expected docs");
        };
        assert_eq!(a.topic.as_deref(), Some("PointLight"));
        assert!(Cli::try_parse_from(["cn", "docs", "cli", "--search", "x"]).is_err());
    }

    #[test]
    fn export_flags_override_every_default() {
        let cli = Cli::try_parse_from([
            "cn",
            "export",
            "-f",
            "w.jsonl",
            "-n",
            "My Game",
            "--version",
            "2.0.0",
            "--platform",
            "macos",
            "--out",
            "build",
            "--format",
            "dir",
            "--dmg",
            "--no-shaders",
        ])
        .unwrap();
        let Commands::Export(e) = &cli.command else {
            panic!("expected export");
        };
        assert_eq!(e.target.target(), Target::file("w.jsonl"));
        assert_eq!(e.name.as_deref(), Some("My Game"));
        assert_eq!(e.version.as_deref(), Some("2.0.0"));
        assert_eq!(e.platform.as_deref(), Some("macos"));
        assert_eq!(e.out.as_deref(), Some("build"));
        assert_eq!(e.format, Some(BundleFormatArg::Dir));
        assert!(e.dmg);
        assert!(e.no_shaders);
    }
}
