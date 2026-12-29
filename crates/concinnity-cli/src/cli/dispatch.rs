// The one file that joins argv to behavior: match the parsed command and call
// the matching entry point. Everything here is a call; any logic worth testing
// belongs on the other side of it, where the `concinnity` package's
// `tests/cli.rs` and this crate's own tests can reach it.

use super::value_enums::RunPlatformArg;
use super::{Cli, Commands};
use crate::api::Hosting;
use crate::build_status::Verbosity;
use crate::bundle::ExportOptions;
use crate::command;
use crate::settings::ToolSettings;
use crate::status::Reporter;
use concinnity_engine::launch::LaunchArgs;
use concinnity_host::store::paths::StateTree;
use std::path::Path;

// The page a browser runs takes its launch from the browser, not from here.
fn refuse_launch_flags(args: &LaunchArgs) -> std::io::Result<()> {
    if *args == LaunchArgs::NONE {
        return Ok(());
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        "--platform web takes no graphics or run flags: the browser runs the application",
    ))
}

// Run the command `cli` names. `open` asks `serve` to open its page in a
// browser.
pub(super) fn dispatch(
    cli: &Cli,
    settings: &ToolSettings,
    open: bool,
    tree: &StateTree,
) -> std::io::Result<()> {
    let folder = tree.content_root();
    // A command that launches an application installs its own logging as it starts.
    if cli.quiet && cli.command.launch_args(cli.quiet).is_none() {
        concinnity_runtime::install_logging(true);
    }
    let launch = |args: &LaunchArgs| LaunchArgs {
        quiet: cli.quiet,
        ..args.clone()
    };
    let hosting = |port: Option<u16>, args: &LaunchArgs| Hosting {
        launch: launch(args),
        port,
        settings: settings.clone(),
        settings_path: crate::settings::kept_at(
            cli.command.host().and_then(|h| h.settings.as_deref()),
        ),
    };
    // Shaders compile with the dxc `cn vendor` pinned, and a launch
    // loads the runtime SDKs it staged, which the renderer has to know of
    // before anything probes a device.
    crate::vendor::use_vendored_tools();
    if cli.command.launch_args(cli.quiet).is_some() {
        crate::vendor::use_staged_runtime();
    }
    // A run the server started as one of its sessions.
    if let Some(spec) = cli.session_spec(folder) {
        return crate::api::control(spec);
    }
    match &cli.command {
        Commands::Cook(args) => command::cook(
            args.target.target(),
            if args.verbose {
                Verbosity::Verbose
            } else {
                Verbosity::Normal
            },
        ),
        Commands::Check(args) => command::check(args.file.as_deref()),
        Commands::Run(args) => match args.platform {
            Some(RunPlatformArg::Web) => {
                refuse_launch_flags(&args.launch.args)?;
                crate::run_web(args.target.target(), args.from.as_deref())
            }
            None => crate::run_app(
                args.target.target(),
                launch(&args.launch.args),
                settings.preferences(),
                tree,
            ),
        },
        Commands::Bench(args) => {
            let _gpu = crate::GpuLock::take()?;
            crate::run_app(
                args.target.target(),
                launch(&args.launch.args),
                settings.preferences(),
                tree,
            )
        }
        Commands::Add(args) => command::add(
            args.target.target(),
            args.id.as_deref(),
            &args.targets,
            args.template.as_deref(),
            settings.ignored_folders().as_deref(),
        ),
        Commands::Rm(args) => command::rm(args.target.target(), &args.id),
        Commands::List(args) => command::list(args.target.target(), args.expanded, args.systems),
        Commands::Explain(args) => command::explain(&args.id, args.target.target()),
        Commands::Docs(args) => command::docs(args.topic.as_deref(), args.search.as_deref()),
        Commands::InstallSkill(args) => crate::skill::write(Path::new("."), args.target.into()),
        Commands::Export(args) => {
            let options = ExportOptions {
                target: args.target.target(),
                name: args.name.clone(),
                version: args.version.clone(),
                platform: args.platform.clone(),
                out: match &args.out {
                    Some(out) => out.clone(),
                    None => settings
                        .export_folder(Path::new("."))
                        .map_err(super::invalid)?,
                },
                format: args.format.map_or(settings.export_format, Into::into),
                dmg: args.dmg,
                no_shaders: args.no_shaders,
                status: Reporter::none(),
            };
            if args.control.is_some() {
                return crate::api::control_export(options);
            }
            crate::bundle::export(&options).map(drop)
        }
        Commands::Serve(args) => crate::api::serve(
            &hosting(args.port, &args.host.launch.args),
            open && settings.open_browser,
            args.dev,
            folder,
        ),
        Commands::Mcp(args) => crate::api::mcp(
            &hosting(args.port, &args.host.launch.args),
            args.standalone,
            folder,
        ),
        Commands::Vendor(args) => crate::vendor::vendor(&crate::vendor::VendorRequest {
            components: &args.components,
            force: args.force,
            accept_licenses: args.accept_licenses,
            status: args.status,
        }),
        Commands::Update => crate::update::update(),
        // Only Unix has watchers, and they never reach here.
        Commands::AgentWatch { .. } => Ok(()),
        Commands::Version => {
            command::version();
            Ok(())
        }
    }
}
