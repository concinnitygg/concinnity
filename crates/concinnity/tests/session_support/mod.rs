//! What the suites that run sessions in this process share.

use std::io;

use concinnity::dev::LoggedError;
use concinnity_testing::TempTree;

// What the app reports when this host has no window platform or no usable GPU,
// the two reasons a suite skips rather than fails.
const NO_RENDERER: [&str; 2] = ["no window platform", "no usable GPU was found"];
// Distinct logged errors a failure lists.
const REPORTED_ERRORS: usize = 8;

/// A home directory of the suite's own, with the tool's files kept in its
/// `.concinnity` as a `cn` started with it as its home keeps them, so the
/// suite neither reads nor writes the person's. Call it first, and hold it for
/// the run.
pub(crate) fn own_home() -> TempTree {
    let home = TempTree::new();
    concinnity::dev::keep_tool_files_in(&home.join(".concinnity"));
    home
}

/// Why the suite skips, when `error` says this host can run no session.
pub(crate) fn no_renderer(error: &io::Error) -> Option<String> {
    let error = error.to_string();
    NO_RENDERER
        .iter()
        .any(|why| error.contains(why))
        .then(|| format!("no window platform or GPU on this host: {error}"))
}

/// Fails with the errors a session logged.
pub(crate) fn no_errors(errors: &[LoggedError]) -> Result<(), String> {
    if errors.is_empty() {
        return Ok(());
    }
    let lines: Vec<String> = errors
        .iter()
        .take(REPORTED_ERRORS)
        .map(|e| {
            if e.key == e.message {
                format!("{}x {}", e.count, e.message)
            } else {
                format!("{}x [{}] {}", e.count, e.key, e.message)
            }
        })
        .collect();
    Err(format!(
        "the session logged {} distinct errors:\n{}",
        errors.len(),
        lines.join("\n")
    ))
}
