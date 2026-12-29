//! concinnity-api: the shared layer behind Concinnity's front ends.
//!
//! Everything the dev tooling does apart from how it is asked: world authoring
//! and the in-memory build, sessions and hot reload, the prompt and its agents,
//! exports, downloads, the reference docs, and the Concinnity API, the tools an
//! outside caller opens, inspects and drives a world with. A front end starts a
//! [`Backend`](backend::Backend) and carries calls to it. The command line and
//! the HTTP server are `concinnity-cli`'s.
//!
//! # The API
//!
//! The host answers the session tools itself and hands every other call to the
//! open session as a verb.
//!
//! Every verb is one tool, called by name with its parameters as the tool
//! arguments, and declared once in `verbs` beside its handler: its topic,
//! its description, whether it reads or mutates, and its typed parameters.
//! `catalog` collects them into the table every call goes through. A
//! call is checked against the parameters before the handler runs. A verb that
//! reads answers from the snapshot; one that needs the world, the animation
//! system or the render backend queues a closure `ApiHook` runs on the engine
//! thread, and blocks on its result for at most a few frames.
//!
//! The engine knows nothing of this: the only coupling is the `FrameHook` trait,
//! which the run loop invokes once per frame on the main thread (see
//! `frame_hook`). `ApiHook::tick` snapshots the live world into shared
//! state, which calls on other threads are answered from.
//!
//! A reply is a JSON object: `{"ok":true,...}` with the verb's fields, or
//! `{"ok":false,"error":"..."}`.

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

// The page's prompt: its agents, their tools and the undo of what they write.
pub mod agent;
/// World authoring and the in-memory build.
pub mod authoring;
// All of it together, as a front end starts, calls and stops it.
pub mod backend;
// The live status a world build shows on the terminal.
pub mod build_status;
// Packaging an application for distribution.
pub mod bundle;
// What a handler is handed: the snapshot and the engine queue.
mod call;
// The verb table and the entry point that answers a call.
mod catalog;
// The processes a server starts to do its work, each this program run again.
pub mod child;
// The page's own methods: the settings, projects and docs.
pub mod console;
mod demo;
/// The asset, command line and API references, generated from what this build
/// compiled in.
pub mod docs;
// Files fetched over the network.
pub mod download;
// The page's exports, each in a child process.
pub mod export;
// What the page is told as it happens.
pub mod feed;
mod frame_hook;
mod gpu_lock;
// Borrows of the parked render backend.
mod handoff;
// The per-frame drive.
mod hook;
// The sessions a backend opens, each in a child process, and the session
// tools.
pub mod host;
mod hot_reload;
// The releases installed for this user.
pub mod installed;
// The log of a process that runs dev sessions.
pub mod log;
mod memory;
// The system's own program for an address or a folder.
pub mod opener;
// The page's own files, built in.
pub mod page;
// The tool's own folder in the user's home directory.
pub mod per_user;
// Pictures a session draws, made small to send on.
mod picture;
// A project's folder: its applications, their files and names, and its
// outputs.
pub mod project;
// The jobs handlers queue for the engine thread.
mod queue;
// The files of a release.
pub mod release_files;
// The `cn run` and `cn bench` paths.
pub mod run;
// A world run in process and driven from another thread.
pub mod session;
// The tool's settings.
pub mod settings;
/// The skill an app project gets for coding agents.
pub mod skill;
// The shared world-snapshot data model.
mod state;
// How a long task says how far it is.
pub mod status;
mod storage;
// What a tool is about, for grouping the reference.
mod topic;
// The Model Context Protocol, apart from HTTP.
pub mod transport;
// Files the page uploads into a project and adds to it.
pub mod upload;
// The third-party tools `cn vendor` downloads.
pub mod vendor;
// The vocabulary a tool is declared in: params, schema, checks.
mod verb;
// The verbs themselves, grouped by what they reach.
mod verbs;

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

pub use gpu_lock::GpuLock;

// Process-global test serialization lock; test builds only.
#[cfg(test)]
mod test_support;

// Counts the test binary's heap, so a test can hold a path to no allocations.
#[cfg(test)]
concinnity_core::install_global_allocator!();
