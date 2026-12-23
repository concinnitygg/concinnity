//! Running an export's process: what it tells as it goes, and how it ended.

use std::io::{BufRead, BufReader, Read, Write as _};
use std::path::{Component, Path};
use std::process::Command;
use std::sync::atomic::AtomicBool;

use super::Cut;
use super::child::Told;
use crate::api::agent::capped;
use crate::api::host::group::{self, read_all, start_group, wait_group};
use crate::api::host::{Exit, START, Spawned};
use crate::status::Reporter;

/// Run `command`, an export, to its end, reporting what it does to `status`,
/// and return the name its folder is to have. Setting `stop` ends it, with all
/// it started. Call it on a thread that lives as long as the export: on Linux
/// the export ends with the thread that started it.
///
/// # Errors
///
/// Why it did not finish.
pub(super) fn run(command: Command, stop: &AtomicBool, status: &Reporter) -> Result<String, Cut> {
    let failed = |why: String| Cut::Failed(why);
    let Spawned {
        pid,
        input,
        output,
        errors,
        process,
    } = start_group(command, |input| {
        writeln!(input, "{START}")?;
        input.flush()
    })
    .map_err(|e| failed(format!("the export did not start: {e}")))?;
    let stderr = read_all(errors);
    let status = status.clone();
    let told = std::thread::spawn(move || listen(output, &status));
    let waited = wait_group(pid, process, stop, None);
    // Kept open until here: its end tells the export that the server is gone.
    drop(input);
    let exit = match waited {
        Ok(exit) => exit,
        Err(group::Cut::Stopped) => return Err(Cut::Canceled),
        Err(group::Cut::TooLong | group::Cut::Unwatched) => {
            return Err(failed("the export could not be watched".to_string()));
        }
    };
    if exit != Exit::Code(0) {
        return Err(failed(reason(&stderr.join().unwrap_or_default(), exit)));
    }
    told.join()
        .ok()
        .flatten()
        .filter(|name| is_plain(name))
        .ok_or_else(|| failed("the export ended without saying it was done".to_string()))
}

// Report each step the export tells on `output`, and return the name it says
// its folder is to have. Any other line is not for the server.
fn listen(output: Box<dyn Read + Send>, status: &Reporter) -> Option<String> {
    let mut exported = None;
    for line in BufReader::new(output).lines().map_while(Result::ok) {
        match serde_json::from_str(&line) {
            Ok(Told::Status { line, progress }) => status.running(&line, progress),
            Ok(Told::Exported { name }) => exported = Some(name),
            Err(_) => {}
        }
    }
    exported
}

// Whether `name` names one thing in a folder, and not another place.
fn is_plain(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    matches!(parts.next(), Some(Component::Normal(_))) && parts.next().is_none()
}

// Why an export that ended as `exit` says failed, from what it wrote to
// `stderr`: each problem the check of the app's files found, else all of the
// error it ended with, which a shader's takes several lines for.
fn reason(stderr: &str, exit: Exit) -> String {
    let problems: Vec<String> = stderr
        .lines()
        .filter_map(|line| line.strip_prefix("error: "))
        .map(|problem| problem.trim().to_string())
        .collect();
    if !problems.is_empty() {
        return capped(&problems).join("\n");
    }
    let error = stderr
        .strip_prefix("Error: ")
        .or_else(|| stderr.rsplit_once("\nError: ").map(|(_, error)| error))
        .map(str::trim)
        .filter(|error| !error.is_empty());
    error.map_or_else(
        || format!("it stopped before it was done: {}", exit.reason()),
        str::to_string,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_export_gives_the_part_of_its_output_that_says_why() {
        let failed = |stderr| reason(stderr, Exit::Code(1));
        assert_eq!(
            failed(
                "Building assets/app.jsonl\nerror: Nope 'a': unknown type\n\
                 error: Shader 's': no file\nFailed after 0ms\nError: validation failed\n"
            ),
            "Nope 'a': unknown type\nShader 's': no file"
        );
        assert_eq!(
            failed("Compiled 3\nError: glow.hlsl:4: bad token\n  shade(\n        ^\n"),
            "glow.hlsl:4: bad token\n  shade(\n        ^"
        );
        assert_eq!(failed("Error: disk full\n"), "disk full");
        assert_eq!(
            failed("Compiled 3\n"),
            "it stopped before it was done: exited with code 1"
        );
        assert_eq!(
            reason("", Exit::Signal(9)),
            "it stopped before it was done: killed by signal 9 (SIGKILL)"
        );
    }

    #[test]
    fn a_folder_name_that_leads_elsewhere_is_not_taken() {
        assert!(is_plain("Arena-0.1.0-mac"));
        for name in ["", ".", "..", "../Arena", "a/b", "/Arena"] {
            assert!(!is_plain(name), "{name}");
        }
    }
}
