//! Test scaffolding shared by the workspace.
//!
//! A dev-dependency only. It depends only on `concinnity-core` and
//! `concinnity-engine`, the bottom of the workspace, so any crate can take it
//! without a cycle and without pulling a std or GPU tier into its graph.
//!
//! What it offers:
//!
//!   - [`TempTree`]: every path a test writes, under a directory that deletes
//!     itself. A test that builds its own path under the system temporary
//!     directory leaves that tree behind on every run.
//!   - [`fixtures`]: synthetic asset bytes, so a test needs no checked-in
//!     binary and reads nothing outside its own crate.
//!   - [`source`]: reading the workspace's own sources, for the guard tests
//!     that forbid a shape which at runtime would hang rather than fail.
//!   - [`exclusive`]: the one lock over this binary's process-global state,
//!     held alone. [`GlobalState`] is that guard plus the cwd and
//!     window-policy moves, both put back on drop.
//!   - [`gpu_lease`]: the one lease on the GPU for a test that opens a
//!     device, which also checks nextest ran it in the `gpu` test group.
//!   - [`quietest_allocs`]: pinning a step's heap allocations while other
//!     tests allocate on parallel threads.
//!   - [`eventually`]: waiting on another thread's work with a bound, so work
//!     that never finishes fails the test instead of hanging it.
//!   - [`vendor_dir`]: the checkout's vendored tools, for a test that starts
//!     a binary outside the checkout.
//!   - [`shared_cache_dir`] / [`shared_state_dir`]: the two roots a suite keeps
//!     outside any one test -- a content-addressed cache shared by every
//!     process, and the state a process empties and keeps to itself.

mod access;
mod allocs;
mod global;
mod gpu;
mod shared_dirs;
mod temp;
mod vendor;
mod wait;

pub mod fixtures;
pub mod source;

pub use access::{ExclusiveAccess, exclusive};
pub use allocs::quietest_allocs;
pub use global::GlobalState;
pub use gpu::{GPU_TEST_GROUP, GpuLease, OnGpu, gpu_lease};
pub use shared_dirs::{shared_cache_dir, shared_state_dir};
pub use temp::{TempTree, utf8, write_into};
pub use vendor::vendor_dir;
pub use wait::eventually;

/// Forbid window creation for the rest of the process.
///
/// A world run on the windowed loop stands up a window and blocks on an event
/// loop the harness cannot end, so a test that reaches one hangs rather than
/// failing. Arming this turns that hang into a panic naming the backend.
///
/// [`GlobalState::without_windows`] does the same for the life of a guard, and
/// lifts it afterwards. Call this directly from a test binary that should never
/// open a window at all.
pub fn forbid_windows() {
    concinnity_engine::window::policy::forbid_windows();
}
