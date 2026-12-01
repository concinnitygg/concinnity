//! The WebGPU leg's second half: Tint, Dawn's shader compiler, reading the
//! SPIR-V dxc emitted and writing WGSL. Tint resolves the way dxc does (see
//! `locate`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use crate::locate::TINT;

// Resolved once per process.
fn resolved() -> &'static Result<PathBuf, String> {
    static RESOLVED: OnceLock<Result<PathBuf, String>> = OnceLock::new();
    RESOLVED.get_or_init(probe)
}

// The first candidate that answers `--help` with its usage. Tint has no
// `--version` and exits non-zero on `--help`, so the usage text is the answer.
fn probe() -> Result<PathBuf, String> {
    for path in TINT.candidates() {
        let Ok(output) = Command::new(&path).arg("--help").output() else {
            continue;
        };
        let usage =
            String::from_utf8_lossy(&output.stdout) + String::from_utf8_lossy(&output.stderr);
        if usage.contains("--format") {
            return Ok(path);
        }
    }
    Err(format!(
        "tint not found: compiling shaders for WebGPU needs Tint, Dawn's shader \
         compiler, to turn SPIR-V into WGSL. Put a build in `tint/bin/` beside \
         the executable, in the vendor directory as \
         `tint-<version>-<os>-<arch>/bin/{}`, or on PATH.",
        TINT.exe
    ))
}

/// Whether this host has a Tint to translate SPIR-V into WGSL with.
#[must_use]
pub fn tint_available() -> bool {
    resolved().is_ok()
}

/// Translate the SPIR-V `spirv` into WGSL, working in `scratch`, returning the
/// WGSL and what Tint printed beside it. `file_name` names the source in
/// messages.
///
/// WGSL refuses an implicit-derivative sample or `fwidth` in control flow it
/// cannot prove uniform, which HLSL, SPIR-V and the native backends allow.
/// The translation suppresses that check, so a program means in WGSL what it
/// means on the native backends.
pub(crate) fn to_wgsl(
    scratch: &Path,
    spirv: &[u8],
    file_name: &str,
) -> Result<(Vec<u8>, String), String> {
    let tint = resolved().as_ref().map_err(Clone::clone)?;
    let (input, output) = ("artifact.spv", "artifact.wgsl");
    std::fs::write(scratch.join(input), spirv)
        .map_err(|e| format!("hlsl: write {file_name} SPIR-V for tint: {e}"))?;
    let printed = crate::run(
        Command::new(tint)
            .current_dir(scratch)
            .arg(input)
            .args([
                "--format",
                "wgsl",
                "--allow-non-uniform-derivatives",
                "true",
            ])
            .args(["-o", output]),
        "tint",
        file_name,
    )?;
    let wgsl = std::fs::read(scratch.join(output))
        .map_err(|e| format!("hlsl: read {file_name} WGSL: {e}"))?;
    Ok((wgsl, printed))
}
