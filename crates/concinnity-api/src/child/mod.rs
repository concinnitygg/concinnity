//! The processes a server starts to do its work: an app's session, an export,
//! a cook, and the watcher of an agent. Each is this same program, started with
//! `WORD`, what it is to do and what that takes. A program that hosts a
//! server calls [`run`] before anything else, so it can be its own children.
//!
//!   session  a session's spec, as one argument

mod session;

use std::ffi::{OsStr, OsString};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use concinnity_host::store::paths::StateTree;

use crate::build_status::Verbosity;
use crate::bundle::{BundleFormat, ExportOptions};
use crate::host::group::end_group;
use crate::host::{drop_death_signal, end_now};
use crate::project::Target;
use crate::session::SessionSpec;
use crate::settings::ToolSettings;
use crate::status::Reporter;

/// The first argument of a process a server started.
pub(crate) const WORD: &str = "concinnity-child";

// The second: what the process is to do.
const SESSION: &str = "session";
const EXPORT: &str = "export";
const COOK: &str = "cook";
#[cfg(unix)]
const WATCH: &str = "watch";

/// The command that opens `spec` in a child, `program`, driven over its stdin
/// and stdout.
///
/// # Errors
///
/// When `spec` cannot be written as an argument.
pub(crate) fn session(program: &Path, spec: &SessionSpec) -> io::Result<Command> {
    let mut command = child(program, SESSION);
    command
        .arg(session::write(spec)?)
        .current_dir(&spec.project);
    Ok(command)
}

/// The command that exports the application at `file` of the project in
/// `project` into the folder `out`, as `format` says, in a child, `program`.
pub(crate) fn export(
    program: &Path,
    project: &Path,
    file: &Path,
    format: BundleFormat,
    out: &Path,
) -> Command {
    let mut command = child(program, EXPORT);
    command
        .arg(file)
        .arg(format.key())
        .arg(out)
        .current_dir(project);
    command
}

/// The command that cooks the application at `file` of the project in `project`
/// in a child, `program`.
pub(crate) fn cook(program: &Path, project: &Path, file: &Path) -> Command {
    let mut command = child(program, COOK);
    command.arg(file).current_dir(project);
    command
}

/// The command that starts `agent` with a child, `program`, as its parent, which
/// ends all the agent started. The arguments added to it are the agent's.
#[cfg(unix)]
pub(crate) fn watch(program: &Path, agent: &Path) -> Command {
    let mut command = child(program, WATCH);
    command.arg(agent);
    command
}

fn child(program: &Path, task: &str) -> Command {
    let mut command = Command::new(program);
    command.args([WORD, task]);
    command
}

/// Do what the server that started this process asks of it, and return what to
/// exit with. `None`, with nothing done, when no server started it as a child.
///
/// On macOS a session that asks for graphics validation replaces this process
/// image here, with the same arguments.
///
/// # Safety
///
/// It may set an environment variable, so call it before the process starts a
/// thread, and before anything touches Metal.
pub unsafe fn run() -> Option<ExitCode> {
    let mut words = std::env::args_os().skip(1);
    if words.next()? != WORD {
        return None;
    }
    let words: Vec<OsString> = words.collect();
    let done = Task::read(&words).and_then(|task| match task {
        // SAFETY: the caller guarantees no other thread is running.
        Task::Session(spec) => unsafe { run_session(spec) },
        Task::Export { file, format, out } => run_export(&file, format, out),
        Task::Cook { file } => run_cook(&file),
        #[cfg(unix)]
        Task::Watch(agent) => crate::agent::watch::watch(&agent),
    });
    // Printed with Display, so a multi-line report reads as written.
    Some(match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    })
}

// What a child is to do.
#[derive(Debug, PartialEq, Eq)]
enum Task {
    Session(SessionSpec),
    Export {
        file: String,
        format: BundleFormat,
        out: String,
    },
    Cook {
        file: String,
    },
    // An agent's program and its arguments.
    #[cfg(unix)]
    Watch(Vec<OsString>),
}

impl Task {
    // What the arguments after `WORD` ask for.
    fn read(words: &[OsString]) -> io::Result<Self> {
        let unknown = || invalid(format!("no work for a child process: {words:?}"));
        let (task, rest) = words.split_first().ok_or_else(unknown)?;
        match (task.to_str(), rest) {
            (Some(SESSION), [spec]) => {
                session::read(&text(spec)?, &project_folder()).map(Self::Session)
            }
            (Some(EXPORT), [file, format, out]) => Ok(Self::Export {
                file: text(file)?,
                format: BundleFormat::ALL
                    .into_iter()
                    .find(|known| format == known.key())
                    .ok_or_else(unknown)?,
                out: text(out)?,
            }),
            (Some(COOK), [file]) => Ok(Self::Cook { file: text(file)? }),
            #[cfg(unix)]
            (Some(WATCH), [_, ..]) => Ok(Self::Watch(rest.to_vec())),
            _ => Err(unknown()),
        }
    }
}

fn text(word: &OsStr) -> io::Result<String> {
    word.to_str()
        .map(str::to_string)
        .ok_or_else(|| invalid(format!("{} is not UTF-8", word.display())))
}

fn invalid(why: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

// The folder of the project the child works on, which the server starts it in.
fn project_folder() -> PathBuf {
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

// Open the project `tree` is of, with a crash reported among its outputs unless
// its links lead those elsewhere.
fn open(tree: StateTree) {
    let crash_log = tree
        .check_generated()
        .is_ok()
        .then(|| tree.crash_log_path());
    concinnity_runtime::crash::install(crash_log.as_deref());
    crate::project::open(tree);
}

// # Safety
//
// No other thread may be running.
unsafe fn run_session(spec: SessionSpec) -> io::Result<()> {
    crate::installed::hold();
    // The demo's project is in the tool's own folder, so that one is not refused.
    crate::per_user::refuse_home(Path::new("."))?;
    // Before any window, the one a cook is shown in included.
    spec.launch.apply_window_policy();
    concinnity_runtime::reexec_with_metal_validation(spec.launch.graphics_validation);
    // SAFETY: the caller guarantees no other thread is running.
    unsafe { crate::vendor::use_vendored_layers() };
    open(crate::project::tree_for(&spec.project)?);
    crate::vendor::use_vendored_tools();
    crate::vendor::use_staged_runtime();
    crate::host::control::control(spec)
}

fn run_export(file: &str, format: BundleFormat, out: String) -> io::Result<()> {
    crate::installed::hold();
    let here = Path::new(".");
    crate::per_user::refuse_as_project(here)?;
    // The server chose what they say of an export; ones that cannot be used
    // still fail it.
    let (_, ignored) = ToolSettings::load(None)?
        .in_project(here)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if let Some(warning) = ignored {
        eprintln!("Warning: {warning}");
    }
    open(crate::project::tree_building_apart(&project_folder())?);
    crate::vendor::use_vendored_tools();
    crate::export::control(ExportOptions {
        target: Target::file(file),
        format,
        out,
        ..ExportOptions::default()
    })
}

fn run_cook(file: &str) -> io::Result<()> {
    on_close(io::stdin(), || {
        // The server started this process as the leader of its group, which
        // holds the shader compilers too. Where it leads none, it ends alone.
        end_group(std::process::id());
        end_now();
    })?;
    // Nothing is started yet, so a server gone before this leaves nothing.
    drop_death_signal();
    crate::installed::hold();
    crate::per_user::refuse_as_project(Path::new("."))?;
    open(crate::project::tree_for(&project_folder())?);
    crate::vendor::use_vendored_tools();
    let path = Target::file(file).resolve()?;
    crate::authoring::build_world_file_as(&path, &path, Verbosity::Normal, &Reporter::none())
        .map(drop)
}

// Call `gone` on a thread of its own once `input`, which the server says
// nothing on, closes: it does however the server ends.
fn on_close(
    mut input: impl Read + Send + 'static,
    gone: impl FnOnce() + Send + 'static,
) -> io::Result<()> {
    std::thread::Builder::new()
        .name("cook-control".to_string())
        .spawn(move || {
            drop(io::copy(&mut input, &mut io::sink()));
            gone();
        })
        .map(drop)
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{RecvTimeoutError, channel};
    use std::time::Duration;

    use super::*;

    // What a child started by `command` reads it is to do.
    fn read(command: &Command) -> io::Result<Task> {
        let words: Vec<OsString> = command.get_args().map(OsStr::to_os_string).collect();
        assert_eq!(words[0], WORD);
        Task::read(&words[1..])
    }

    #[test]
    fn an_export_and_a_cook_read_back_as_they_were_asked() {
        let (cn, project) = (Path::new("cn"), Path::new("/work/arena"));
        let file = Path::new("/work/arena/app one.jsonl");
        for format in BundleFormat::ALL {
            let command = export(cn, project, file, format, Path::new("-out"));
            assert_eq!(command.get_current_dir(), Some(project));
            let asked = Task::Export {
                file: "/work/arena/app one.jsonl".to_string(),
                format,
                out: "-out".to_string(),
            };
            assert_eq!(read(&command).unwrap(), asked);
        }
        let command = cook(cn, project, file);
        assert_eq!(command.get_current_dir(), Some(project));
        let asked = Task::Cook {
            file: "/work/arena/app one.jsonl".to_string(),
        };
        assert_eq!(read(&command).unwrap(), asked);
    }

    // An agent's own arguments are its alone, whatever they look like.
    #[cfg(unix)]
    #[test]
    fn a_watcher_is_given_the_agent_and_its_arguments_as_they_are() {
        use std::os::unix::ffi::OsStringExt;

        let odd = OsString::from_vec(vec![b'a', 0xff]);
        let mut command = watch(Path::new("cn"), Path::new("/bin/agent"));
        command.args(["--", "--help"]).arg(&odd);
        let agent = vec!["/bin/agent".into(), "--".into(), "--help".into(), odd];
        assert_eq!(read(&command).unwrap(), Task::Watch(agent));
    }

    #[test]
    fn a_cook_is_told_the_server_is_gone_once_its_stdin_closes() {
        let (input, server) = io::pipe().unwrap();
        let (sender, gone) = channel();
        on_close(input, move || sender.send(()).unwrap()).unwrap();
        let early = gone.recv_timeout(Duration::from_millis(100));
        assert_eq!(early, Err(RecvTimeoutError::Timeout));
        drop(server);
        assert_eq!(gone.recv_timeout(Duration::from_secs(20)), Ok(()));
    }

    #[test]
    fn arguments_no_server_gives_are_refused() {
        for words in [
            &[][..],
            &["play"],
            &["cook"],
            &["cook", "a", "b"],
            &["export", "app.jsonl", "tarball", "out"],
            &["session", "{}"],
            &["watch"],
        ] {
            let words: Vec<OsString> = words.iter().map(OsString::from).collect();
            assert!(Task::read(&words).is_err(), "{words:?}");
        }
    }
}
