//! An export in a child process of the server: `cn export --control stdio`. It
//! does nothing until the server's first line says to start, tells the server
//! each step on stdout, and ends at once when the server is gone.

use std::io::{self, BufReader, Write};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::api::host::control::started;
use crate::api::host::end_now;
use crate::api::transport::{stdio, stdout};
use crate::command::export::{ExportOptions, export};
use crate::status::Reporter;

/// What the export tells the server, each a line of JSON.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Told {
    /// What it is doing.
    Status { line: String, progress: Option<f32> },
    /// It is done, and the name its folder is to have.
    Exported { name: String },
}

/// Export as `options` ask, for the server that started this process. Call it
/// from the main thread, before the process starts another.
///
/// # Errors
///
/// As [`export`], and when stdout cannot be kept for the server.
pub(crate) fn control(options: ExportOptions<'_>) -> io::Result<()> {
    let output = Arc::new(Mutex::new(stdout::claim()?));
    let mut input = BufReader::new(io::stdin());
    if !started(&mut input) {
        return Ok(());
    }
    std::thread::Builder::new()
        .name("export-control".to_string())
        .spawn(move || {
            // Nothing more is said, so this ends once the server is gone.
            drop(io::copy(&mut input, &mut io::sink()));
            end_now();
        })?;
    let told = Arc::clone(&output);
    let exported = export(&ExportOptions {
        status: Reporter::new(move |status| {
            tell(
                &told,
                &Told::Status {
                    line: status.line.to_string(),
                    progress: status.progress,
                },
            );
        }),
        ..options
    });
    // The build is in the export now, and the cache holds what the next needs.
    crate::project::clear_build_apart();
    tell(&output, &Told::Exported { name: exported? });
    Ok(())
}

// Tell the server `what`. One that is gone hears nothing, and this process ends.
fn tell<W: Write>(output: &Mutex<W>, what: &Told) {
    if let Ok(line) = serde_json::to_string(what) {
        drop(stdio::write_line(output, &line));
    }
}
