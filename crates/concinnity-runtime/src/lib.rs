//! The std runtime: what runs a compiled world on an operating system.
//! `concinnity_engine` makes every decision; this crate holds the run loop and
//! host entry ([`Runtime`], [`run_from`]), the graphics driver that builds a
//! `Box<dyn RenderBackend>` through concinnity-device and submits each frame
//! without naming a concrete backend, and what the engine's systems are lent through
//! `SystemHost`: the job pool, the planet ground threads, the kira audio output,
//! gilrs gamepads and the file stores behind saves and settings. It also
//! installs crash capture and the allocator. Depends on concinnity-engine,
//! concinnity-host and concinnity-device (no concinnity-cook, no image
//! decoders). A host that edits a running world (concinnity-cli) does it
//! through [`live_edit`]; everything else it drives is the ordinary host API.

// The run loop, its frame drivers and the `cn run` / shipped-player entry.
mod app;
// The system table and what this host lends the engine's systems.
mod lend;
// The file stores behind the engine's persistence seams.
mod persist;
// The graphics driver: GraphicsSystem and its streaming load threads.
mod render;

// The kira audio output the engine's AudioSystem plays through; the one module that
// names kira.
mod audio;
// The gilrs gamepads the engine's InputSystem merges; the one module that names gilrs.
mod gamepad;
mod heap;

/// Crash reporting: panic hook, native fault capture, local report files.
/// `pub` so the binaries install the hooks and the editor composes the
/// recent-log ring layer into its tracing subscriber.
pub mod crash;
pub mod live_edit;
pub mod platform;

// The surface a host embeds: construct a Runtime, populate its world, and drive
// it with `Runtime::run`, or hand the run to `run` (`cn run`) or `run_from` (a
// shipped player, given the world's `BlobSource`).
pub use app::blob::{BlobSource, WorldLoadError, world_from};
pub use app::interrupt::{Interrupts, cancel_on_interrupt, on_interrupt};
pub use app::launch::{launch_args_from_env, reexec_with_metal_validation};
pub use app::loop_choice::App;
pub use app::run::{install_logging, run, run_from};
pub use app::runloop;
pub use app::runtime::Runtime;
pub use app::startup_error::StartupError;
// A browser build, the target `concinnity_toolchain` gives the WebGPU backend.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub use concinnity_device::prepare_gpu;
pub use concinnity_device::{
    SHADER_STAMP_MARKER, SHIPPED_SHADER_STAMP, embedded_shader_stamp, use_runtime_libraries,
};
pub use concinnity_device::{
    WorldField, WorldPrograms, precompile_shipped_shaders, use_shipped_shader_bytes,
    use_shipped_shaders,
};
pub use lend::{SYSTEMS, report_error};
pub use render::loading_window::LoadingWindow;
pub use render::system::{ActiveRenderBackend, OwnedBackend};
