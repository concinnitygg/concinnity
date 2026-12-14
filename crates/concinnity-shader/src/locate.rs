//! Where to look for the shader tools, `dxc` and `tint`, in order.
//!
//! The tool's directory beside the running executable or in the release the
//! dev CLI named, then the releases
//! vendored in the directory the dev CLI named, then those under the checkout's
//! `vendor/`, then PATH; dxc tries `$VULKAN_SDK/bin` last. `cn vendor`
//! pins one dxc release, so a given revision compiles its shaders with a given
//! compiler rather than with whatever a machine installed. Each beats PATH,
//! because each is the answer nearest to the thing being run.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// A shader tool and where its releases keep it.
pub(crate) struct Tool {
    /// The directory beside the running executable a copy of the tool may sit
    /// in (`<name>/bin/`), and the name a vendored release directory starts
    /// with, before `-<version>-<slug>`.
    name: &'static str,
    /// The tool's file name on this platform.
    pub(crate) exe: &'static str,
    /// Where a vendored release for the host `slug` keeps the executable.
    vendored_exe: fn(release: &Path, slug: &str, exe: &str) -> PathBuf,
}

/// The DirectX Shader Compiler.
pub(crate) const DXC: Tool = Tool {
    name: "dxc",
    exe: if cfg!(windows) { "dxc.exe" } else { "dxc" },
    vendored_exe: dxc_vendored_exe,
};

/// Tint, Dawn's shader compiler.
pub(crate) const TINT: Tool = Tool {
    name: "tint",
    exe: if cfg!(windows) { "tint.exe" } else { "tint" },
    vendored_exe: |release, _, exe| release.join("bin").join(exe),
};

// WORKSPACE_ROOT: the engine checkout this crate was built from, and `None` for
// a registry copy.
include!(concat!(env!("OUT_DIR"), "/workspace_root.rs"));

static VENDOR_DIR: OnceLock<PathBuf> = OnceLock::new();
static RELEASE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Look for the shader tools a release ships in `release` too, right after
/// beside the running executable, for the life of the process. Only the first
/// call counts.
pub fn use_release_dir(release: &Path) {
    let _first = RELEASE_DIR.set(release.to_path_buf());
}

/// Look for the shader tools among the releases vendored in `vendor` before
/// any other vendored release, for the life of the process. Call it before the
/// first compile; only the first call counts.
pub fn use_vendor_dir(vendor: &Path) {
    let _first = VENDOR_DIR.set(vendor.to_path_buf());
}

/// The tool in `cell`, else the one `probe` finds, which `cell` then keeps for
/// the life of the process. A miss is not kept, so a tool installed while the
/// process runs is found on the next ask.
pub(crate) fn kept<T>(
    cell: &'static OnceLock<T>,
    probe: impl FnOnce() -> Result<T, String>,
) -> Result<&'static T, String> {
    if let Some(found) = cell.get() {
        return Ok(found);
    }
    let found = probe()?;
    Ok(cell.get_or_init(|| found))
}

/// Every vendored dxc for this machine under `vendor`, newest first.
pub fn vendored_dxc(vendor: &Path) -> Vec<PathBuf> {
    DXC.vendored(vendor)
}

/// Every dxc to try, in resolution order.
#[expect(
    clippy::disallowed_methods,
    reason = "the Vulkan SDK installer publishes its location only as VULKAN_SDK"
)]
pub(crate) fn dxc_candidates() -> Vec<PathBuf> {
    dxc_ordered(
        DXC.candidates(),
        std::env::var("VULKAN_SDK").ok().as_deref(),
    )
}

// dxc's own candidates, then the one a named Vulkan SDK install carries. Split
// from `dxc_candidates` so the order is testable without the environment.
fn dxc_ordered(mut found: Vec<PathBuf>, vulkan_sdk: Option<&str>) -> Vec<PathBuf> {
    found.extend(
        vulkan_sdk
            .filter(|s| !s.is_empty())
            .map(|s| Path::new(s).join("bin").join(DXC.exe)),
    );
    found
}

impl Tool {
    /// Every copy of the tool to try, in resolution order.
    ///
    /// Resolution runs on the machine doing the compile, which
    /// `std::env::consts` names.
    pub(crate) fn candidates(&self) -> Vec<PathBuf> {
        let named = VENDOR_DIR.get().map(PathBuf::as_path);
        let workspace = WORKSPACE_ROOT.map(|root| Path::new(root).join("vendor"));
        let mut vendored = named.map_or_else(Vec::new, |dir| self.vendored(dir));
        if workspace.as_deref() != named {
            vendored.extend(
                workspace
                    .as_deref()
                    .map_or_else(Vec::new, |dir| self.vendored(dir)),
            );
        }
        let beside: Vec<PathBuf> = exe_dir()
            .into_iter()
            .chain(RELEASE_DIR.get().cloned())
            .collect();
        self.ordered(&beside, vendored)
    }

    // Every vendored release for this machine under `vendor`, newest first.
    fn vendored(&self, vendor: &Path) -> Vec<PathBuf> {
        host_slug().map_or_else(Vec::new, |slug| self.vendored_in(vendor, slug))
    }

    // Split from `candidates` so the order is testable without the running
    // machine's `vendor/` or where the test binary happens to sit.
    fn ordered(&self, beside: &[PathBuf], vendored: Vec<PathBuf>) -> Vec<PathBuf> {
        let mut found: Vec<PathBuf> = beside
            .iter()
            .map(|dir| dir.join(self.name).join("bin").join(self.exe))
            .collect();
        found.extend(vendored);
        found.push(PathBuf::from(self.exe));
        found
    }

    // Every vendored release's executable for `slug`, newest first. Split out
    // so the scan is testable against a synthetic tree rather than whatever the
    // running machine happens to vendor.
    fn vendored_in(&self, vendor: &Path, slug: &str) -> Vec<PathBuf> {
        crate::vendored_releases(vendor, self.name, slug)
            .into_iter()
            .map(|release| (self.vendored_exe)(&release, slug, self.exe))
            .filter(|exe| exe.is_file())
            .collect()
    }
}

// The directory holding the running executable. A test binary's directory
// under `target/` carries no tools, so the candidate costs a failed probe there
// and nothing more.
fn exe_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    Some(exe.parent()?.to_path_buf())
}

// The `<os>-<arch>` half of a release directory name. `None` on a platform
// no tool is vendored for.
fn host_slug() -> Option<&'static str> {
    Some(match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "macos-aarch64",
        ("linux", "x86_64") => "linux-x86_64",
        ("windows", "x86_64") => "windows-x86_64",
        _ => return None,
    })
}

// Where a vendored dxc release keeps its executable: Microsoft's Windows
// archive ships one per architecture under `bin/<arch>/`, every other layout
// `bin/`.
fn dxc_vendored_exe(release: &Path, slug: &str, exe: &str) -> PathBuf {
    let bin = release.join("bin");
    if slug.starts_with("windows") {
        bin.join("x64").join(exe)
    } else {
        bin.join(exe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_testing::TempTree;

    const EXE: &str = DXC.exe;

    // A tool installed after a miss is found; once found it is kept.
    #[test]
    fn a_found_tool_is_kept_and_a_miss_is_looked_for_again() {
        static CELL: OnceLock<u32> = OnceLock::new();
        assert_eq!(
            kept(&CELL, || Err("missing".to_string())),
            Err("missing".to_string())
        );
        assert_eq!(kept(&CELL, || Ok(7)), Ok(&7));
        assert_eq!(kept(&CELL, || Ok(8)), Ok(&7));
    }

    fn release(tree: &TempTree, name: &str, slug: &str) {
        let exe = dxc_vendored_exe(Path::new(name), slug, EXE);
        tree.write(&exe.to_string_lossy().replace('\\', "/"), b"");
    }

    #[test]
    fn what_sits_beside_the_binaries_leads_then_vendor_then_path_then_the_vulkan_sdk() {
        let exe = PathBuf::from("/apps/game");
        let release = PathBuf::from("/home/me/.local/share/concinnity/release");
        let vendored = PathBuf::from("/checkout/vendor/dxc-1.9.2607-linux-x86_64/bin").join(EXE);
        let found = dxc_ordered(
            DXC.ordered(&[exe.clone(), release.clone()], vec![vendored.clone()]),
            Some("/sdk/vulkan"),
        );
        assert_eq!(
            found,
            [
                exe.join("dxc").join("bin").join(EXE),
                release.join("dxc").join("bin").join(EXE),
                vendored,
                PathBuf::from(EXE),
                Path::new("/sdk/vulkan").join("bin").join(EXE),
            ]
        );
        assert_eq!(DXC.ordered(&[], Vec::new()), [PathBuf::from(EXE)]);
    }

    #[test]
    fn an_absent_or_empty_vulkan_sdk_contributes_no_candidate() {
        let path = vec![PathBuf::from(EXE)];
        assert_eq!(dxc_ordered(path.clone(), None), path);
        assert_eq!(dxc_ordered(path.clone(), Some("")), path);
    }

    // Tint resolves the way dxc does, from its own directories, and every
    // release keeps it under `bin/`.
    #[test]
    fn tint_resolves_from_its_own_directories() {
        let exe = PathBuf::from("/apps/game");
        let vendored = PathBuf::from("/checkout/vendor/tint-1.0-linux-x86_64/bin").join(TINT.exe);
        assert_eq!(
            TINT.ordered(std::slice::from_ref(&exe), vec![vendored.clone()]),
            [
                exe.join("tint").join("bin").join(TINT.exe),
                vendored,
                PathBuf::from(TINT.exe),
            ]
        );

        let tree = TempTree::new();
        tree.write(&format!("tint-1.2-windows-x86_64/bin/{}", TINT.exe), b"");
        tree.write(&format!("dxc-1.2-windows-x86_64/bin/{}", TINT.exe), b"");
        assert_eq!(
            TINT.vendored_in(tree.path(), "windows-x86_64"),
            [tree
                .path()
                .join("tint-1.2-windows-x86_64")
                .join("bin")
                .join(TINT.exe)]
        );
    }

    // Running another host's binary fails in a way the version probe cannot
    // explain, so it is never a candidate.
    #[test]
    fn another_platforms_release_is_not_a_candidate() {
        let tree = TempTree::new();
        release(&tree, "dxc-1.9.2607-macos-aarch64", "macos-aarch64");
        release(&tree, "dxc-1.9.2607-windows-x86_64", "windows-x86_64");

        let found = DXC.vendored_in(tree.path(), "macos-aarch64");
        assert_eq!(found.len(), 1);
        assert!(found[0].starts_with(tree.path().join("dxc-1.9.2607-macos-aarch64")));
    }

    // Microsoft's Windows archive nests the executable one level deeper than
    // every other layout, under the architecture it was built for.
    #[test]
    fn a_windows_release_resolves_its_x64_executable() {
        let tree = TempTree::new();
        release(&tree, "dxc-1.9.2607-windows-x86_64", "windows-x86_64");
        let found = DXC.vendored_in(tree.path(), "windows-x86_64");
        assert_eq!(
            found,
            [tree
                .path()
                .join("dxc-1.9.2607-windows-x86_64")
                .join("bin")
                .join("x64")
                .join(EXE)]
        );
    }

    // `vendor/` holds every other pinned SDK too, a half-synced release can
    // carry its licenses without its binaries, and a release is unpacked
    // beside them before it moves into place.
    #[test]
    fn a_directory_without_an_executable_or_another_components_is_ignored() {
        let tree = TempTree::new();
        tree.write("dxc-1.9.2607-linux-x86_64/LICENSE-MS.txt", b"");
        tree.dir("xess-3.0.1-windows-x86_64");
        tree.dir(".dxc-1.9.2607-linux-x86_64.incoming");
        release(&tree, "dxcx-1.9.2607-linux-x86_64", "linux-x86_64");

        assert!(DXC.vendored_in(tree.path(), "linux-x86_64").is_empty());
    }
}
