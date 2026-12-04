//! concinnity-host: what the engine needs from the machine it runs on.
//!
//! Five charters, sharing nothing but that dependency, plus a sixth in a
//! browser:
//!
//!   - [`store`]: the project's state tree on disk, and the reads over it.
//!   - [`thread`]: the worker pool and the per-thread interner.
//!   - [`scratch`]: the temporary paths an external tool is handed.
//!   - [`clock`]: the one monotonic time axis every crate compares on, and the
//!     time types that work on every target, the browser included.
//!   - [`sys`]: readings of the machine and this process (memory, cores, CPU).
//!   - `console`: in a browser, the console a page's diagnostics go to.
//!
//! They stay separate all the way down. Nothing in `store` reaches into
//! `thread`, and nothing in `thread` names a path. `scratch` names paths no
//! project owns, which is why it is not part of `store`.

pub mod clock;
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub mod console;
pub mod scratch;
pub mod store;
pub mod sys;
pub mod thread;
