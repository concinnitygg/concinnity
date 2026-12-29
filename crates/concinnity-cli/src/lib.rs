//! concinnity-cli: the dev tooling library.
//!
//! Everything the `cn` binary is, apart from the process it runs in:
//! the command line it parses, the world authoring / in-memory build code, the
//! implementations behind each subcommand, the asset-reference generator,
//! bundle packaging, the server `cn serve` and `cn mcp` run, and the `cn run` /
//! `cn bench` run loop.
//!
//! The binary declares the global allocator, does the work of a server's child
//! when it is one ([`child::run`]), resolves the project's state tree, installs
//! the crash hooks, and hands the rest to [`cli::Invocation`].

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
// Packaging an application for distribution.
mod bundle;

// The API and the transports it is served over, hot reload, the session log,
// and the run loop.
mod api;
// The processes a server starts to do its work, each this program run again.
pub mod child;
mod demo;
mod download;
mod frame_hook;
mod hot_reload;
mod http;
mod installed;
mod log;
mod per_user;
mod release_files;
mod run;
mod settings;
mod skill;
mod status;
mod storage;
mod update;
mod vendor;

/// Have shader compiles use the dxc `cn vendor` pinned, the renderer
/// load the runtime SDKs it staged, and a Vulkan instance find the validation
/// layer it pinned, for the workspace the process was started in (else the
/// per-user vendor directory), as `cn run` does. Call it first, before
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

/// Keep the tool's own files (the GPU lock, its settings, the release and the
/// vendored tools it looks for) in `folder` for the rest of the process, and
/// not in the person's `~/.concinnity`. For a host that has to leave the
/// person's alone, such as a test suite: call it before anything else here.
/// The first call wins.
pub fn keep_tool_files_in(folder: &std::path::Path) {
    per_user::keep_in(folder.to_path_buf());
}

/// The `cn` command line: the arguments a run was given, and the command they
/// name.
pub mod cli;
/// The `cn` subcommands that print what the rest of this crate answers.
pub(crate) mod command;
/// The asset, command line and API references, generated from what this build
/// compiled in.
pub mod docs;
mod gpu_lock;
pub mod project;
pub mod session;

pub use gpu_lock::GpuLock;

// Process-global test serialization lock; test builds only.
#[cfg(test)]
mod test_support;

// Counts the test binary's heap, so a test can hold a path to no allocations.
#[cfg(test)]
concinnity_core::install_global_allocator!();

// Dev-session entry points: the world run (`cn run`, `cn bench`) and the
// server that hosts sessions (`cn serve`, `cn mcp`).
pub(crate) use run::run_app;
pub(crate) use run::web::run_web;
