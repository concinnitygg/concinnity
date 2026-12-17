// Running the tools a task drives, from the checkout's root.

use std::io;
use std::path::Path;
use std::process::Command;

/// Run `program` with `args` in `root`, echoing the command line first, and
/// fail when it exits with an error.
pub(crate) fn run(root: &Path, program: &str, args: &[&str]) -> io::Result<()> {
    let line = command_line(program, args);
    println!("$ {line}");
    let status = Command::new(program)
        .args(args)
        .current_dir(root)
        .status()
        .map_err(|e| io::Error::new(e.kind(), format!("could not run `{program}`: {e}")))?;
    if status.success() {
        Ok(())
    } else {
        Err(io::Error::other(format!("`{line}` failed ({status})")))
    }
}

/// Run `program` with `args` in `root` and return what it printed, failing
/// with what it printed to stderr when it exits with an error.
pub(crate) fn output(root: &Path, program: &str, args: &[&str]) -> io::Result<String> {
    let out = Command::new(program)
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|e| io::Error::new(e.kind(), format!("could not run `{program}`: {e}")))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        Err(io::Error::other(format!(
            "`{}` failed: {}",
            command_line(program, args),
            String::from_utf8_lossy(&out.stderr).trim()
        )))
    }
}

/// The npm executable: a `.cmd` shim on Windows, which `Command` does not
/// resolve on its own.
pub(crate) const NPM: &str = if cfg!(windows) { "npm.cmd" } else { "npm" };

fn command_line(program: &str, args: &[&str]) -> String {
    let program = program.strip_suffix(".cmd").unwrap_or(program);
    std::iter::once(program)
        .chain(args.iter().copied())
        .collect::<Vec<_>>()
        .join(" ")
}
