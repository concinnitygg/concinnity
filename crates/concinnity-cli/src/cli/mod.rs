//! The `cn` binary's argv face: the clap command tree, the value enums
//! that mirror engine types so no other layer carries a clap dependency, and
//! the dispatch that turns a parsed command into a call, and the command line's
//! reference page.

mod commands;
mod dispatch;
mod launch_args;
mod reference;
#[cfg(test)]
mod skill_tests;
mod value_enums;

use std::ffi::OsString;
use std::io::IsTerminal;
use std::path::Path;

use clap::error::ErrorKind;
use clap::{ArgMatches, Command, CommandFactory, FromArgMatches, Parser};

pub(crate) use commands::Commands;
pub use reference::reference_pages;

use concinnity_host::store::paths::StateTree;

use concinnity_api::settings::ToolSettings;

const BANNER: &str = r"
   ______                                
  / ____/___  ____  ___________  ____  __________  __
 / /   / __ \/ __ \/ ___/ / __ \/ __ \/ /_  __/ / / /
/ /___/ /_/ / / / / /__/ / / / / / / / / / / / /_/ /
\____/\____/_/ /_/\___/_/_/ /_/_/ /_/_/ /_/  \__, /
                                            /____/";

/// One run of the `cn` command line: the arguments it was given, the
/// command they name, and the tool's settings for a command that reads it.
pub struct Invocation {
    cli: Cli,
    settings: ToolSettings,
    // A bare `cn`, which opens the server's page in a browser.
    bare: bool,
}

impl Invocation {
    /// Parse this process's arguments, exiting the process on a parse error or
    /// a `--help` / `--version` request the way a command line is expected to.
    /// A command given none of the arguments it requires prints its help.
    /// A bare `cn` on a terminal is `cn serve` that opens the
    /// page in a browser. A command that hosts sessions, or runs or exports
    /// an app, reads the tool's settings here and exits the process when they
    /// cannot be read, as does one that works on a project when it is run in
    /// the home directory.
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
        concinnity_api::docs::add_command_line(reference::render);
        let terminal = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
        let (argv, bare) = with_default_command(std::env::args_os().collect(), terminal);
        let mut command = terminal_help(Cli::command());
        let mut matches = matches_or_help(&mut command, argv).unwrap_or_else(|e| e.exit());
        let mut cli = Cli::from_arg_matches_mut(&mut matches)
            .unwrap_or_else(|e| e.format(&mut command).exit());
        // An update replaces the release it runs, so it holds none.
        if !matches!(cli.command, Commands::Update) {
            concinnity_api::installed::hold();
        }
        let settled = refuse_home(&cli).and_then(|()| settle_settings(&mut cli));
        let (settings, ignored) = settled.unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(1)
        });
        if let Some(args) = cli.command.launch_args(cli.quiet) {
            // Before any window, the one a cook is shown in included.
            args.apply_window_policy();
            concinnity_runtime::reexec_with_metal_validation(args.graphics_validation);
            // SAFETY: the caller guarantees no other thread is running.
            unsafe { concinnity_api::vendor::use_vendored_layers() };
        }
        // After the launch, which may start this process over.
        if let Some(warning) = ignored {
            eprintln!("Warning: {warning}");
        }
        Self {
            cli,
            settings,
            bare,
        }
    }

    /// Whether the command works on the project in the folder it runs in.
    pub fn opens_project(&self) -> bool {
        self.cli.command.opens_project()
    }

    /// The tree of the project in `folder` as the command uses it: its own, or
    /// one that writes to the folder the command line names.
    ///
    /// # Errors
    ///
    /// When the project's settings file, which names its assets folder, cannot
    /// be read or used, or the folder named cannot be written to.
    pub fn tree_for(&self, folder: &Path) -> std::io::Result<StateTree> {
        match self.cli.command.state_dir() {
            Some(dir) => concinnity_api::project::tree_kept_in(folder, dir),
            None => concinnity_api::project::tree_for(folder),
        }
    }

    /// Run the command the arguments named, against the `tree` of the project
    /// it was run in.
    ///
    /// # Errors
    ///
    /// Returns the error the command failed with.
    pub fn dispatch(&self, tree: &StateTree) -> std::io::Result<()> {
        dispatch::dispatch(&self.cli, &self.settings, self.bare, tree)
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

// A command that works on the project in the folder it runs in refuses the
// home directory and the tool's own folder, before anything reads a project's
// settings out of it.
fn refuse_home(cli: &Cli) -> std::io::Result<()> {
    if cli.command.opens_project() {
        concinnity_api::per_user::refuse_as_project(Path::new("."))
    } else {
        Ok(())
    }
}

// The tool's settings for the command in the folder it runs in. A command that
// hosts sessions takes the person's alone, since each session reads its own
// project's as it opens. One that runs, exports or adds to an app takes the
// project's too, with a run's launch filled in from them. Any other command
// reads none, and neither does a run kept apart from them. With them is what to
// tell the person of a project's that are ignored.
fn settle_settings(cli: &mut Cli) -> std::io::Result<(ToolSettings, Option<String>)> {
    if let Some(host) = cli.command.host() {
        return Ok((ToolSettings::load(host.settings.as_deref())?, None));
    }
    let folder = Path::new(".");
    let apart = cli.command.state_dir().is_some();
    let here = || {
        if apart {
            return Ok((ToolSettings::default(), None));
        }
        ToolSettings::load(None)?
            .in_project(folder)
            .map_err(invalid)
    };
    if let Some(launch) = cli.command.app_launch_mut() {
        let (settings, ignored) = here()?;
        *launch = settings.launch_under(launch, folder).map_err(invalid)?;
        return Ok((settings, ignored));
    }
    if matches!(cli.command, Commands::Add(_) | Commands::Export(_)) {
        return here();
    }
    Ok((ToolSettings::default(), None))
}

fn invalid(e: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, e)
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

// The tree as a terminal shows it: each command's example blocks, which are
// Markdown fences in its rustdoc, as indented lines, and a command that
// requires an argument asking for help when it is given none.
fn terminal_help(command: Command) -> Command {
    command.mut_subcommands(|sub| {
        let requires = sub.get_arguments().any(clap::Arg::is_required_set);
        let sub = sub.arg_required_else_help(requires);
        match sub.get_long_about() {
            Some(about) => {
                let about = unfenced(&about.to_string());
                sub.long_about(about)
            }
            None => sub,
        }
    })
}

// Parse `argv`, reading a command given none of what it requires as a request
// for its `--help`. clap's own answer is the short help, as a failure.
fn matches_or_help(
    command: &mut Command,
    mut argv: Vec<OsString>,
) -> Result<ArgMatches, clap::Error> {
    match command.try_get_matches_from_mut(&argv) {
        Err(e) if e.kind() == ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand => {
            // After a `--`, the flag would read as an argument.
            argv.pop_if(|last| last == "--");
            argv.push("--help".into());
            command.try_get_matches_from_mut(argv)
        }
        parsed => parsed,
    }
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
            ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
        );
        let (named, opens) = with_default_command(vec!["cn".into(), "cook".into()], true);
        assert_eq!(named, ["cn", "cook"]);
        assert!(!opens);
    }

    #[test]
    fn the_version_is_upper_case_v_only() {
        let err = Cli::try_parse_from(["cn", "-V"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DisplayVersion);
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
    fn a_command_given_none_of_what_it_requires_prints_its_help() {
        let parse = |args: &[&str]| {
            let argv = args.iter().map(OsString::from).collect();
            matches_or_help(&mut terminal_help(Cli::command()), argv)
        };
        for name in ["add", "rm", "explain", "install-skill"] {
            let bare = parse(&["cn", name]).unwrap_err();
            assert_eq!(bare.kind(), ErrorKind::DisplayHelp, "{name}");
            let asked = parse(&["cn", name, "--help"]).unwrap_err();
            assert_eq!(bare.to_string(), asked.to_string());
            let dashes = parse(&["cn", name, "--"]).unwrap_err();
            assert_eq!(dashes.to_string(), asked.to_string());
        }
        assert!(parse(&["cn", "list"]).is_ok());

        let partial = parse(&["cn", "rm", "-f", "app.jsonl"]).unwrap_err();
        assert_eq!(partial.kind(), ErrorKind::MissingRequiredArgument);
        let unknown = parse(&["cn", "install-skill", "copilot"]).unwrap_err();
        assert_eq!(unknown.kind(), ErrorKind::InvalidValue);
    }

    #[test]
    fn an_unknown_subcommand_is_an_error() {
        assert!(Cli::try_parse_from(["cn", "edtior"]).is_err());
    }
}
