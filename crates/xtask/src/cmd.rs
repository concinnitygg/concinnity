// Running the tools a task drives, from the checkout's root.

use std::io;
use std::path::Path;
use std::process::Command;

/// Run `program` with `args` in `root`, echoing the command line first, and
/// fail when it exits with an error.
///
/// On Windows a tool such as pnpm is an `.exe` or a `.cmd` shim, depending on
/// how it was installed. `Command` finds only the `.exe` by its bare name, so
/// the shim is tried when there is none.
pub(crate) fn run(root: &Path, program: &str, args: &[&str]) -> io::Result<()> {
    let line = command_line(program, args);
    println!("$ {line}");
    let status = |program: &str| Command::new(program).args(args).current_dir(root).status();
    let status = status(program)
        .or_else(|e| match e.kind() {
            io::ErrorKind::NotFound if cfg!(windows) => status(&format!("{program}.cmd")),
            _ => Err(e),
        })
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

fn command_line(program: &str, args: &[&str]) -> String {
    std::iter::once(program)
        .chain(args.iter().copied())
        .collect::<Vec<_>>()
        .join(" ")
}
