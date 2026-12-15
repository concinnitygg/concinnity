// The one file that joins argv to behavior: match the parsed command and call
// the matching entry point. Everything here is a call; any logic worth testing
// belongs on the other side of it, where the `concinnity` package's
// `tests/cli.rs` and this crate's own tests can reach it.

use super::value_enums::RunPlatformArg;
use super::{Cli, Commands};
use crate::api::Hosting;
use crate::command;
use crate::command::export::ExportOptions;
use crate::config::ToolConfig;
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
    config: &ToolConfig,
    open: bool,
    tree: &StateTree,
) -> std::io::Result<()> {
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
        config: config.clone(),
        config_path: crate::config::kept_at(cli.command.host().and_then(|h| h.config.as_deref())),
    };
    // Shaders compile with the dxc `cn vendor` pinned, and a launch
    // loads the runtime SDKs it staged, which the renderer has to know of
    // before anything probes a device.
    crate::vendor::use_vendored_tools();
    if cli.command.launch_args(cli.quiet).is_some() {
        crate::vendor::use_staged_runtime();
    }
    // A run the server started as one of its sessions.
    if let Some(spec) = cli.session_spec(tree.content_root()) {
        return crate::api::control(spec);
    }
    match &cli.command {
        Commands::Init(args) => command::init(&args.skills.targets()),
        Commands::New(args) => command::new(Path::new(&args.path), &args.skills.targets()),
        Commands::Cook(args) => command::cook(
            args.target.target(),
            if args.verbose {
                command::Verbosity::Verbose
            } else {
                command::Verbosity::Normal
            },
        ),
        Commands::Check(args) => command::check(args.file.as_deref()),
        Commands::Run(args) => match args.platform {
            Some(RunPlatformArg::Web) => {
                refuse_launch_flags(&args.launch.args)?;
                crate::run_web(args.target.target(), args.from.as_deref())
            }
            None => crate::run_app(args.target.target(), launch(&args.launch.args), tree),
        },
        Commands::Bench(args) => {
            let _gpu = crate::GpuLock::take()?;
            crate::run_app(args.target.target(), launch(&args.launch.args), tree)
        }
        Commands::Add(args) => command::add(
            args.target.target(),
            args.id.as_deref(),
            &args.targets,
            args.template.as_deref(),
        ),
        Commands::Rm(args) => command::rm(args.target.target(), &args.id),
        Commands::List(args) => command::list(args.target.target(), args.expanded, args.systems),
        Commands::Explain(args) => command::explain(&args.id, args.target.target()),
        Commands::Docs(args) => command::docs(args.topic.as_deref(), args.search.as_deref()),
        Commands::InstallSkill(args) => command::write_skill(Path::new("."), args.target.into()),
        Commands::Export(args) => command::export::export(&ExportOptions {
            target: args.target.target(),
            name: args.name.clone(),
            version: args.version.clone(),
            platform: args.platform.clone(),
            out: args.out.clone(),
            format: args.format.into(),
            dmg: args.dmg,
            no_shaders: args.no_shaders,
        }),
        Commands::Serve(args) => crate::api::serve(
            &hosting(args.port, &args.host.launch.args),
            open && config.open_browser,
            args.dev,
            tree,
        ),
        Commands::Mcp(args) => crate::api::mcp(
            &hosting(args.port, &args.host.launch.args),
            args.standalone,
            tree,
        ),
        Commands::Vendor(args) => crate::vendor::vendor(&crate::vendor::VendorRequest {
            components: &args.components,
            force: args.force,
            accept_licenses: args.accept_licenses,
            status: args.status,
        }),
        Commands::Update => crate::update::update(),
        Commands::Version => {
            command::version();
            Ok(())
        }
    }
}
