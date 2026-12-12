//! Building a component no upstream publishes for this host. Only Tint is
//! still built here; dxc comes from a concinnitygg/deps release.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use super::component::Component;
use super::files::{install, remove_dir_quietly, staging_dir};
use super::host::Host;
use super::process::{output, require, run};
use super::tools::{DAWN_REPO, TINT, TINT_COMMIT};
use super::{Context, Result, fail};

/// Build `component` for `host` into `vendor`, returning its directory.
pub(crate) fn build(component: &Component, host: Host, vendor: &Path) -> Result<PathBuf> {
    if component.name != TINT.name {
        return fail(format!("{} has no source build", component.name));
    }
    for tool in TINT_BUILD_TOOLS {
        require(tool)?;
    }
    println!(
        "{}: building {} from source",
        component.name, component.release
    );
    let started = Instant::now();
    let work = vendor
        .join(".build")
        .join(format!("{}-{}", component.name, component.release));
    let target = component.install_dir(vendor, host);
    let staging = staging_dir(&target);
    remove_dir_quietly(&staging);
    tint(component, host, &work, &staging)?;
    remove_dir_quietly(&target);
    fs::rename(&staging, &target).context(target.display())?;

    fs::remove_dir_all(&work).context(work.display())?;
    if let Some(parent) = work.parent() {
        // Only an empty `.build/` goes; another component may be building in it.
        let _removed = fs::remove_dir(parent);
    }
    println!(
        "{}: built {} in {:.1} min",
        component.name,
        target.display(),
        started.elapsed().as_secs_f64() / 60.0
    );
    Ok(target)
}

// Dawn's configure fetches its third-party sources with a Python script.
const TINT_BUILD_TOOLS: [&str; 4] = ["git", "cmake", "ninja", "python3"];

// What a recipe builds from: the source checkout and the build tree, both
// under the component's work directory.
fn trees(work: &Path) -> (PathBuf, PathBuf) {
    (work.join("src"), work.join("build"))
}

// A shallow checkout of `commit` at `src`, reused when a retried build finds
// one already there.
fn check_out(repo: &str, commit: &str, src: &Path) -> Result {
    if head(src).as_deref() == Some(commit) {
        return Ok(());
    }
    remove_dir_quietly(src);
    fs::create_dir_all(src).context(src.display())?;
    let git = || {
        let mut git = Command::new("git");
        git.arg("-C").arg(src);
        git
    };
    run(git().args(["init", "--quiet"]))?;
    run(git().args(["fetch", "--depth", "1", repo, commit]))?;
    run(git().args(["checkout", "--quiet", "--detach", "FETCH_HEAD"]))?;
    match head(src) {
        Some(found) if found == commit => Ok(()),
        found => fail(format!(
            "{repo} checked out {}, not the pinned {commit}",
            found.as_deref().unwrap_or("nothing")
        )),
    }
}

fn head(src: &Path) -> Option<String> {
    if !src.join(".git").is_dir() {
        return None;
    }
    output(
        Command::new("git")
            .arg("-C")
            .arg(src)
            .args(["rev-parse", "HEAD"]),
    )
    .ok()
}

// A Release Ninja configure of `src` into `tree` with `options`.
fn configure<S: AsRef<OsStr>>(src: &Path, tree: &Path, options: &[S]) -> Result {
    run(Command::new("cmake")
        .args(["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-S"])
        .arg(src)
        .arg("-B")
        .arg(tree)
        .args(options))
}

fn build_targets(tree: &Path, targets: &[&str]) -> Result {
    run(Command::new("cmake")
        .arg("--build")
        .arg(tree)
        .arg("--target")
        .args(targets))
}

// Only the SPIR-V reader and the WGSL writer: the engine hands Tint SPIR-V and
// takes WGSL back, and no GPU backend of Dawn's is built. Dawn's C++ module
// interface is off, since GCC passes Dawn's probe for it but CMake cannot scan
// GCC's module imports.
const TINT_OPTIONS: [&str; 17] = [
    "-DDAWN_SUPPORTS_CXX_MODULES=OFF",
    "-DDAWN_FETCH_DEPENDENCIES=ON",
    "-DDAWN_BUILD_SAMPLES=OFF",
    "-DDAWN_BUILD_TESTS=OFF",
    "-DDAWN_BUILD_NODE_BINDINGS=OFF",
    "-DDAWN_ENABLE_METAL=OFF",
    "-DDAWN_ENABLE_VULKAN=OFF",
    "-DDAWN_ENABLE_NULL=ON",
    "-DTINT_BUILD_TESTS=OFF",
    "-DTINT_BUILD_CMD_TOOLS=ON",
    "-DTINT_BUILD_SPV_READER=ON",
    "-DTINT_BUILD_WGSL_READER=ON",
    "-DTINT_BUILD_WGSL_WRITER=ON",
    "-DTINT_BUILD_MSL_WRITER=OFF",
    "-DTINT_BUILD_HLSL_WRITER=OFF",
    "-DTINT_BUILD_GLSL_WRITER=OFF",
    "-DTINT_BUILD_SPV_WRITER=OFF",
];

// Build the `tint` command from the pinned Dawn commit, whose configure fetches
// the third-party sources it needs. About 700 compile steps, once per pin.
fn tint(component: &Component, host: Host, work: &Path, staging: &Path) -> Result {
    let (src, tree) = trees(work);
    check_out(DAWN_REPO, TINT_COMMIT, &src)?;
    configure(&src, &tree, &TINT_OPTIONS)?;
    build_targets(&tree, &["tint_cmd_tint_cmd"])?;
    install(&tree.join("tint"), &staging.join((component.payload)(host)))?;
    install(&src.join("LICENSE"), &staging.join("LICENSE"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vendor::sdks::XESS;

    #[test]
    fn only_the_shader_tools_have_a_source_build() {
        let vendor = tempfile::tempdir().unwrap();
        let Err(failure) = build(&XESS, Host::WindowsX64, vendor.path()) else {
            panic!("xess built from source");
        };
        assert!(failure.0.contains("no source build"));
    }
}
