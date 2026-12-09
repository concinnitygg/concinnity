//! concinnity-dev: the dev tooling library.
//!
//! Everything the `concinnity` and `concinnity-editor` binaries are, apart from
//! the processes they run in: the command lines they parse, the world authoring
//! / in-memory build code, the implementations behind each subcommand, the
//! asset-reference generator, bundle packaging, the in-engine editor HUD, the
//! API `cn serve` serves, and the `cn run` / `cn bench` run loop.
//!
//! Each binary declares the global allocator, resolves the project's state
//! tree, installs the crash hooks, and hands the rest to [`cli::Invocation`] or
//! [`EditorApp`].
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

// The in-engine editor HUD, the API and the transports it is served over, hot
// reload, the session log, and the run loop.
mod api;
mod editor;
mod frame_hook;
mod hot_reload;
mod http;
mod log;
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

/// The `cn` command line: the arguments a run was given, and the command they
/// name.
pub mod cli;
/// The implementations behind each `cn` subcommand, and the only place in this
/// crate that writes to stdout.
pub(crate) mod command;
/// The asset, command line and API references, generated from what this build
/// compiled in.
pub(crate) mod docs;
mod gpu_lock;
pub mod project;
pub mod session;

pub use editor::app::EditorApp;
pub use gpu_lock::GpuLock;

// Process-global test serialization lock; test builds only.
#[cfg(test)]
mod test_support;

// Counts the test binary's heap, so a test can hold a path to no allocations.
#[cfg(test)]
concinnity_core::install_global_allocator!();

// Dev-session entry points: the world run (`cn run`, `cn bench`), the in-engine
// editor (`concinnity-editor`), and the API server (`cn serve`).
pub(crate) use api::serve;
pub(crate) use editor::run_editor;
pub(crate) use run::run_app;
pub(crate) use run::web::run_web;
