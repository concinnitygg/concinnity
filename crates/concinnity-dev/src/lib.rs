//! concinnity-dev: the dev tooling library.
//!
//! Everything the `concinnity` binary is, apart from the process it runs in:
//! the command line it parses, the world authoring / in-memory build code, the
//! implementations behind each subcommand, the asset-reference generator,
//! bundle packaging, the in-engine editor HUD, the localhost debug server, and
//! the `cn run` / `cn bench` run loop.
//!
//! The binary declares the global allocator, resolves the project's state tree,
//! installs the crash hooks, and hands the rest to [`cli::Invocation`].
#![cfg_attr(
    test,
    expect(
        clippy::float_cmp,
        reason = "tests assert exact, deterministic float results"
    )
)]

/// The shader platform `cn` cooks a world for when it plays in this process:
/// the backend this process renders with, so a world built here plays here.
pub fn cook_platform() -> concinnity_core::platform::Platform {
    concinnity_runtime::platform::current()
}

/// The shader platforms `cn` cooks a world's blobs for: every backend this
/// binary can render with, so the blobs play on whichever one a launch selects.
pub fn cook_targets() -> concinnity_core::platform::PlatformSet {
    concinnity_runtime::platform::compiled_set()
}

// Authoring / in-memory build.
mod authoring;
// The live status a world build shows on the terminal.
mod build_status;

// The in-engine editor HUD, the localhost debug server, the MCP transport it
// speaks, and the interpreted run loop.
mod debug;
mod editor;
mod frame_hook;
mod http;
mod mcp;
mod run;
mod vendor;

/// Have shader compiles use the dxc `concinnity vendor` pinned, the renderer
/// load the runtime SDKs it staged, and a Vulkan instance find the validation
/// layer it pinned, for the workspace the process was started in (else the
/// per-user vendor directory), as `concinnity run` does. Call it first, before
/// the process starts a thread, compiles a shader or starts a renderer. An
/// exported app ships its shaders and libraries and does not call this.
///
/// # Safety
///
/// It sets the loader's layer search path in the environment, so no other
/// thread may be running.
pub unsafe fn use_vendored() {
    vendor::use_vendored_tools();
    vendor::use_staged_runtime();
    // SAFETY: the caller guarantees no other thread is running.
    unsafe { vendor::use_vendored_layers() };
}

/// `VK_ADD_LAYER_PATH` with the Khronos Vulkan validation layer `concinnity
/// vendor` pinned under `vendor` searched first, ahead of the directories
/// `existing` already named. `None` when the layer is not vendored there for
/// this host.
pub fn vendored_layer_path(
    vendor: &std::path::Path,
    existing: Option<&std::ffi::OsStr>,
) -> Option<std::ffi::OsString> {
    vendor::vendored_layer_path(vendor, existing)
}

/// The `cn` command line: the arguments a run was given, and the command they
/// name.
pub mod cli;
/// The implementations behind each `cn` subcommand, and the only place in this
/// crate that writes to stdout.
pub(crate) mod command;
/// The asset reference pages, generated from the engine's own schema sources.
pub(crate) mod docs;
pub mod project;

// Process-global test serialization lock; test builds only.
#[cfg(test)]
mod test_support;

// Counts the test binary's heap, so a test can hold a path to no allocations.
#[cfg(test)]
concinnity_core::install_global_allocator!();

// Dev-session entry points, dispatched by `cli`: the world run with its
// optional debug server (`cn run`, `cn bench`), the in-engine editor (`cn edit`),
// and the MCP stdio bridge that forwards an agent's tool calls to a running
// app (`cn mcp`).
pub(crate) use editor::run_editor;
pub(crate) use mcp::run as run_mcp;
pub(crate) use run::run_app;
