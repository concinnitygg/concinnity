//! The `cn` binary's argv face: the clap command tree, the value enums
//! that mirror engine types so no other layer carries a clap dependency, and
//! the dispatch that turns a parsed command into a call.

mod commands;
mod dispatch;
mod launch_args;
mod value_enums;

use std::ffi::OsString;
use std::io::IsTerminal;
use std::path::Path;

use clap::{Command, CommandFactory, FromArgMatches, Parser};

pub(crate) use commands::{Commands, DEFAULT_EXPORT_DIR};

use concinnity_engine::launch::LaunchArgs;

use crate::config::ToolConfig;
use crate::session::{SessionSpec, Source};

const BANNER: &str = r"
   ______                                
  / ____/___  ____  ___________  ____  __________  __
 / /   / __ \/ __ \/ ___/ / __ \/ __ \/ /_  __/ / / /
/ /___/ /_/ / / / / /__/ / / / / / / / / / / / /_/ /
\____/\____/_/ /_/\___/_/_/ /_/_/ /_/_/ /_/  \__, /
                                            /____/";

/// One run of the `cn` command line: the arguments it was given, the
/// command they name, and the tool's config for a command that reads it.
pub struct Invocation {
    cli: Cli,
    config: ToolConfig,
    // A bare `cn`, which opens the server's page in a browser.
    bare: bool,
}

impl Invocation {
    /// Parse this process's arguments, exiting the process on a parse error or
    /// a `--help` / `--version` request the way a command line is expected to.
    /// A bare `cn` on a terminal is `cn serve` that opens the
    /// page in a browser. A command that hosts sessions reads the tool's config
    /// here, under its flags, and exits the process when the config cannot be
    /// read.
    ///
    /// On macOS a command that asks for graphics validation replaces this
    /// process image here: Metal reads its validation switch out of the
    /// environment during early framework initialization, so the only way to
    /// turn it on is to relaunch with the variable already set. Likewise the
    /// Vulkan loader finds the vendored validation layer only through the
    /// environment.
    ///
    /// # Safety
    ///
    /// It may set an environment variable, so call it before the process starts
    /// a thread, and before anything touches Metal.
    pub unsafe fn from_args() -> Self {
        let terminal = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
        let (argv, bare) = with_default_command(std::env::args_os().collect(), terminal);
        let mut command = terminal_help(Cli::command());
        let mut matches = command
            .try_get_matches_from_mut(argv)
            .unwrap_or_else(|e| e.exit());
        let mut cli = Cli::from_arg_matches_mut(&mut matches)
            .unwrap_or_else(|e| e.format(&mut command).exit());
        let config = settle_config(&mut cli).unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(1)
        });
        if let Some(args) = cli.command.launch_args(cli.quiet) {
            concinnity_runtime::reexec_with_metal_validation(args.graphics_validation);
            // SAFETY: the caller guarantees no other thread is running.
            unsafe { crate::vendor::use_vendored_layers() };
        }
        Self { cli, config, bare }
    }

    /// Run the command the arguments named, against `tree`.
    ///
    /// # Errors
    ///
    /// Returns the error the command failed with.
    pub fn dispatch(&self, tree: &concinnity_host::store::paths::StateTree) -> std::io::Result<()> {
        dispatch::dispatch(&self.cli, &self.config, self.bare, tree)
    }
}

// A bare `cn` on a terminal runs the server, and says it was bare.
// Anywhere else it asks for a command, so a script never starts a server by
// accident.
fn with_default_command(mut argv: Vec<OsString>, terminal: bool) -> (Vec<OsString>, bool) {
    let bare = argv.len() == 1 && terminal;
    if bare {
        argv.push("serve".into());
    }
    (argv, bare)
}

// The tool's config for a command that hosts sessions, with its launch flags
// over the config's. Any other command reads none.
fn settle_config(cli: &mut Cli) -> std::io::Result<ToolConfig> {
    let Some(host) = cli.command.host_mut() else {
        return Ok(ToolConfig::default());
    };
    let config = match &host.config {
        Some(path) => ToolConfig::load_named(path)?,
        None => ToolConfig::load()?,
    };
    let launch = &mut host.launch.args;
    *launch = config
        .launch_under(launch)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok(config)
}

#[derive(Parser, Debug)]
#[command(name = "cn")]
#[command(about = BANNER, long_about = None)]
#[command(arg_required_else_help = true)]
// clap renders its own `-V, --version` as "{name} {version}", which is the
// pair `command::version_line` prints, so `cn version` and
// `cn --version` render the same line off one source.
#[command(version = crate::command::version_details())]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Commands,

    /// Do not print log messages
    #[arg(short = 'q', long, global = true)]
    pub(crate) quiet: bool,
}

impl Cli {
    // The session a run started with `--control` opens in `project`, `None`
    // for any other command.
    pub(crate) fn session_spec(&self, project: &Path) -> Option<SessionSpec> {
        let (target, launch, control) = match &self.command {
            Commands::Run(a) => (&a.target, &a.launch.args, &a.control),
            Commands::Bench(a) => (&a.target, &a.launch.args, &a.control),
            _ => return None,
        };
        control.control?;
        let target = target.target();
        let source = match target.file {
            Some(file) => Source::File(file.into()),
            None => Source::App(target.app.map(str::to_string)),
        };
        Some(SessionSpec {
            project: project.to_path_buf(),
            source,
            window_size: control.window_size,
            launch: LaunchArgs {
                quiet: self.quiet,
                ..launch.clone()
            },
            play: !control.gated,
            loading: control.loading,
        })
    }
}

// The tree as a terminal shows it: each command's example blocks, which are
// Markdown fences in its rustdoc, as indented lines.
fn terminal_help(command: Command) -> Command {
    command.mut_subcommands(|sub| match sub.get_long_about() {
        Some(about) => {
            let about = unfenced(&about.to_string());
            sub.long_about(about)
        }
        None => sub,
    })
}

// `text` with each fenced block's fence lines dropped and its lines indented.
fn unfenced(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_block = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            in_block = !in_block;
            continue;
        }
        if in_block {
            out.push_str("  ");
        }
        out.push_str(line);
        out.push('\n');
    }
    out.truncate(out.trim_end().len());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // Walks the whole command tree and asserts clap's own invariants (no
    // conflicting args, valid defaults, unique names). A cheap guard against
    // an ill-formed derive that would only surface at runtime otherwise.
    #[test]
    fn cli_config_is_valid() {
        Cli::command().debug_assert();
    }

    // A bare invocation runs the server on a terminal, and elsewhere prints
    // the help rather than running anything.
    #[test]
    fn a_bare_invocation_asks_for_a_command_only_without_a_terminal() {
        let bare = || vec![OsString::from("cn")];
        let (argv, opens) = with_default_command(bare(), true);
        assert!(opens);
        let cli = Cli::try_parse_from(argv).unwrap();
        assert!(matches!(cli.command, Commands::Serve(_)));

        let (argv, opens) = with_default_command(bare(), false);
        assert!(!opens);
        let err = Cli::try_parse_from(argv).unwrap_err();
        assert_eq!(
            err.kind(),
            clap::error::ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
        );
        let (named, opens) = with_default_command(vec!["cn".into(), "cook".into()], true);
        assert_eq!(named, ["cn", "cook"]);
        assert!(!opens);
    }

    #[test]
    fn the_version_is_upper_case_v_only() {
        let err = Cli::try_parse_from(["cn", "-V"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayVersion);
        assert!(Cli::try_parse_from(["cn", "-v"]).is_err());
        let cli = Cli::try_parse_from(["cn", "version"]).unwrap();
        assert!(matches!(cli.command, Commands::Version));
    }

    #[test]
    fn a_fenced_example_reads_as_indented_lines() {
        assert_eq!(
            unfenced("Run it\n\n```sh\ncn run\n```\n"),
            "Run it\n\n  cn run"
        );
        let mut command = terminal_help(Cli::command());
        let run = command.find_subcommand_mut("run").expect("run");
        let help = run.render_long_help().to_string();
        assert!(help.contains("\n  cn run\n"), "{help}");
        assert!(!help.contains("```"), "{help}");
    }

    #[test]
    fn an_unknown_subcommand_is_an_error() {
        assert!(Cli::try_parse_from(["cn", "edtior"]).is_err());
    }
}
