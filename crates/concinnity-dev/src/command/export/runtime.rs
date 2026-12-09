//! The prebuilt player a bundle ships: where it is, which platforms it was built for, and the libraries it needs beside it.

use concinnity_cook::platform::{Platform, PlatformSet};
use std::io;
use std::path::{Path, PathBuf};

/// Where an export runs: on this machine, or in a web browser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Destination {
    Host,
    Web,
}

// The destination `platform` names, or this machine when none is named. A
// native bundle can only target the host: the runtime player is a single
// compiled binary and cooked blobs embed platform-native shaders. A web export
// runs in any browser, so any host exports it.
pub(super) fn export_destination(platform: Option<&str>) -> io::Result<Destination> {
    let Some(requested) = platform else {
        return Ok(Destination::Host);
    };
    let host = std::env::consts::OS;
    match normalize_platform(requested) {
        "web" => Ok(Destination::Web),
        named if named == host => Ok(Destination::Host),
        _ => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "cross-platform export is not supported yet: this `concinnity` targets '{host}' \
                 and the web. Run `concinnity export` on a {requested} machine to produce a \
                 {requested} build."
            ),
        )),
    }
}

pub(super) fn normalize_platform(p: &str) -> &str {
    match p.to_lowercase().as_str() {
        "mac" | "macos" | "osx" | "darwin" => "macos",
        "win" | "windows" => "windows",
        "linux" => "linux",
        "web" | "browser" | "webgpu" => "web",
        // Unknown values fall through and simply won't match the host.
        _ => "",
    }
}

// Locate the runtime player that ships beside this executable. Named for no
// binary in particular, so the lookup holds for `cn` and for
// `concinnity-editor` in a packaged app alike.
pub(super) fn runtime_binary_path() -> io::Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let dir = exe
        .parent()
        .ok_or_else(|| io::Error::other("cannot locate this executable's directory"))?;
    let path = dir.join(exe_file_name("concinnity-player"));
    if path.exists() {
        Ok(path)
    } else {
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "runtime player not found at {} -- the `concinnity-player` binary must sit \
                 beside this executable (in a dev checkout, build it with `cargo build`)",
                path.display()
            ),
        ))
    }
}

// The fixed prefix of the backend stamp baked into `concinnity-player` (see its
// definition in that binary's main.rs); the comma-separated shader-platform
// keys follow it.
pub(super) const RUNTIME_PLATFORM_MARKER: &[u8] = b"cn-runtime-platform:";

// Read the runtime player's stamped shader platforms by scanning its binary for
// the backend marker. Returns None for an unstamped runtime, warning once so the
// skipped backend check is visible.
pub(super) fn read_runtime_platforms(
    bytes: &[u8],
    runtime: &Path,
) -> io::Result<Option<PlatformSet>> {
    let Some(token) = find_platform_stamp(bytes) else {
        eprintln!(
            "warning: no backend stamp found in {}; skipping the runtime/cook \
             backend check (rebuild `concinnity-player` to enable it)",
            runtime.display()
        );
        return Ok(None);
    };
    parse_runtime_platforms(&token).map(Some)
}

// The platforms a stamp token names, refusing a key this `cn` does not know.
pub(super) fn parse_runtime_platforms(token: &str) -> io::Result<PlatformSet> {
    token
        .split(',')
        .map(|key| {
            Platform::from_key(key).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("the `concinnity-player` binary names an unknown backend `{key}`"),
                )
            })
        })
        .collect()
}

// The platforms the export cooks for: the player's, when this `cn` can cook
// every one of them. `cn` and `concinnity-player` compile independently, so a `cn`
// built without Vulkan beside a player that renders with it would otherwise ship
// blobs missing the SPIR-V that player loads. `found` is None for an unstamped
// runtime (already warned about), which gets everything `cookable` covers.
pub(super) fn verify_runtime_backend(
    found: Option<PlatformSet>,
    cookable: PlatformSet,
) -> io::Result<PlatformSet> {
    let Some(found) = found else {
        return Ok(cookable);
    };
    if found.is_subset(cookable) {
        return Ok(found);
    }
    let missing: Vec<&str> = found
        .iter()
        .filter(|p| !cookable.contains(*p))
        .map(|p| backend_label(p.key()))
        .collect();
    let hint = if missing.len() == 1 && !cookable.contains(Platform::Vulkan) {
        " Rebuild `concinnity` with the `vulkan` feature (`cargo build --features vulkan`)."
    } else {
        ""
    };
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "runtime/cook backend mismatch: the `concinnity-player` binary beside this `concinnity` \
             renders with {}, which this `concinnity` cannot cook blobs for.{hint}",
            missing.join(" and "),
        ),
    ))
}

// Extract the shader-platform token from a runtime binary's backend stamp: the
// run of lowercase ASCII and commas immediately after the marker prefix. Returns None when
// the marker is absent (an older, unstamped runtime).
pub(super) fn find_platform_stamp(bytes: &[u8]) -> Option<String> {
    let start = find_subslice(bytes, RUNTIME_PLATFORM_MARKER)? + RUNTIME_PLATFORM_MARKER.len();
    let rest = &bytes[start..];
    let end = rest
        .iter()
        .position(|b| !(b.is_ascii_lowercase() || *b == b','))
        .unwrap_or(rest.len());
    let token = &rest[..end];
    if token.is_empty() {
        None
    } else {
        std::str::from_utf8(token).ok().map(str::to_string)
    }
}

/// How to rebuild the native player to match this `concinnity`.
pub(super) const REBUILD_NATIVE_PLAYER: &str =
    "Build `concinnity` and `concinnity-player` from the same source (`cargo build`).";

// Refuse a player whose shader stamp is not `ours`: the shaders this `cn`
// compiles for the bundle would be refused by it, and it carries no compiler to
// fall back on. `rebuild` says how to rebuild the player to match.
pub(super) fn verify_runtime_shader_stamp(
    bytes: &[u8],
    runtime: &Path,
    ours: u64,
    rebuild: &str,
) -> io::Result<()> {
    let found = find_shader_stamp(bytes);
    if found == Some(ours) {
        return Ok(());
    }
    let theirs = found.map_or_else(
        || "no shader stamp".to_string(),
        |s| format!("shader stamp {s:016x}"),
    );
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "runtime/export shader mismatch: {} carries {theirs}, but this `concinnity` compiles \
             shaders stamped {ours:016x}. {rebuild}",
            runtime.display()
        ),
    ))
}

// The shader stamp after the marker, or None when the marker or its 16 hex
// digits are absent.
pub(super) fn find_shader_stamp(bytes: &[u8]) -> Option<u64> {
    let start = find_subslice(bytes, concinnity_runtime::SHADER_STAMP_MARKER)?
        + concinnity_runtime::SHADER_STAMP_MARKER.len();
    let digits = bytes.get(start..start + 16)?;
    if !digits
        .iter()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
    {
        return None;
    }
    u64::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()
}

// Index of the first occurrence of `needle` in `haystack`, or None.
pub(super) fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

// A human-facing label for a shader-platform key.
pub(super) fn backend_label(platform_key: &str) -> &str {
    match Platform::from_key(platform_key) {
        Some(Platform::Metal) => "Metal (MSL)",
        Some(Platform::DirectX) => "DirectX (DXIL)",
        Some(Platform::Vulkan) => "Vulkan (SPIR-V)",
        Some(Platform::WebGpu) => "WebGPU (WGSL)",
        None => platform_key,
    }
}

// Platform executable file name: append `.exe` on Windows.
pub(super) fn exe_file_name(stem: &str) -> String {
    if cfg!(windows) {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    }
}
