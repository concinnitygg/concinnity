//! The Xcode Metal toolchain: its binaries and SDK, found once, and the two
//! steps that turn MSL into a library.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use super::{NO_TOOLCHAIN, toolchain_id_from};
use crate::{run, stdout, stdout_line};

// The MSL dialect `msl::translate` emits, and the one the Metal backend's
// pipelines are built against.
const STANDARD: &str = "-std=metal3.0";

// A usable Metal toolchain: its two binaries, the SDK they compile against,
// and the id a cache keys their output under.
struct Toolchain {
    metal: PathBuf,
    metallib: PathBuf,
    sdk: PathBuf,
    id: String,
}

fn resolved() -> Option<&'static Toolchain> {
    static TOOLCHAIN: OnceLock<Option<Toolchain>> = OnceLock::new();
    TOOLCHAIN.get_or_init(probe).as_ref()
}

// The resolved toolchain's cache id.
pub(super) fn resolved_id() -> Option<&'static str> {
    resolved().map(|t| t.id.as_str())
}

fn probe() -> Option<Toolchain> {
    let metal = PathBuf::from(xcrun(&["-f", "metal"])?);
    let metallib = PathBuf::from(xcrun(&["-f", "metallib"])?);
    let sdk = PathBuf::from(xcrun(&["--show-sdk-path"])?);
    let sdk_version = xcrun(&["--show-sdk-version"])?;
    let version = stdout(Command::new(&metal).arg("--version"))?;
    let id = toolchain_id_from(&version, &sdk_version)?;
    Some(Toolchain {
        metal,
        metallib,
        sdk,
        id,
    })
}

// One `xcrun --sdk macosx` query, answered on the first line of stdout.
fn xcrun(args: &[&str]) -> Option<String> {
    stdout_line(Command::new("xcrun").args(["--sdk", "macosx"]).args(args))
}

// Compile `msl` in `scratch`. Two steps rather than `metal -o x.metallib`: the
// one-step driver stamps a fresh UUID into every library, so no two builds of
// the same source would agree.
pub(crate) fn build(scratch: &Path, msl: &str) -> Result<Vec<u8>, String> {
    let toolchain = resolved().ok_or(NO_TOOLCHAIN)?;
    let (msl_name, air_name, lib_name) = ("artifact.metal", "artifact.air", "artifact.metallib");
    std::fs::write(scratch.join(msl_name), msl)
        .map_err(|e| format!("hlsl: write {msl_name}: {e}"))?;
    run(
        Command::new(&toolchain.metal)
            .current_dir(scratch)
            .arg("-isysroot")
            .arg(&toolchain.sdk)
            .args([STANDARD, "-c", msl_name, "-o", air_name]),
        "metal",
        msl_name,
    )?;
    run(
        Command::new(&toolchain.metallib)
            .current_dir(scratch)
            .args([air_name, "-o", lib_name]),
        "metallib",
        msl_name,
    )?;
    std::fs::read(scratch.join(lib_name)).map_err(|e| format!("hlsl: read {lib_name}: {e}"))
}
