//! Running the external programs vendoring needs.

use std::path::Path;
use std::process::{Command, Stdio};

use super::{Context, Result, fail};

/// Run `command`, failing unless it exits cleanly.
pub(crate) fn run(command: &mut Command) -> Result {
    let what = describe(command);
    let status = command.status().context(format!("could not run {what}"))?;
    if !status.success() {
        return fail(format!("{what} exited {status}"));
    }
    Ok(())
}

// The program and its first argument, which is enough to say which step failed.
fn describe(command: &Command) -> String {
    let program = command.get_program().to_string_lossy();
    match command.get_args().next() {
        Some(first) => format!("`{program} {}`", first.to_string_lossy()),
        None => format!("`{program}`"),
    }
}

/// Strip `library`'s debug information in place with the host's `strip`.
///
/// # Errors
///
/// When there is no `strip`, or it refuses the file, which it leaves as it was.
pub(crate) fn strip_debug(library: &Path) -> Result {
    run(Command::new("strip")
        .arg("-S")
        .arg(library)
        .stderr(Stdio::null()))
}

/// What a tool says it is, which proves it loads its libraries.
pub(crate) fn report(exe: &Path) -> String {
    match Command::new(exe).arg("--version").output() {
        Err(e) => format!("does not run: {e}"),
        Ok(done) if !done.status.success() => {
            let stderr = String::from_utf8_lossy(&done.stderr);
            let stdout = String::from_utf8_lossy(&done.stdout);
            let said = if stderr.trim().is_empty() {
                stdout
            } else {
                stderr
            };
            format!("does not run: {}", said.trim())
        }
        Ok(done) => String::from_utf8_lossy(&done.stdout)
            .lines()
            .next()
            .unwrap_or_default()
            .trim()
            .to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failing_command_names_its_step() {
        let Err(failure) = run(Command::new("cn-no-such-tool").arg("clone")) else {
            panic!("a missing program ran");
        };
        assert!(failure.0.contains("`cn-no-such-tool clone`"));
    }

    // Whether a host's strip refuses a non-library outright or only warns, the
    // file comes through unchanged.
    #[test]
    fn stripping_what_is_not_a_library_leaves_it_alone() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("notes.txt");
        std::fs::write(&file, b"not a library").unwrap();
        let _either = strip_debug(&file);
        assert_eq!(std::fs::read(&file).unwrap(), b"not a library");
        assert!(strip_debug(&dir.path().join("absent.so")).is_err());
    }

    #[test]
    fn a_missing_tool_reports_that_it_does_not_run() {
        assert!(report(Path::new("/nonexistent/dxc")).starts_with("does not run:"));
    }
}
