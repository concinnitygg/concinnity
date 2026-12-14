//! What the runtime adds to `concinnity-device`'s entry points: the device probe
//! cached per process, and the backend recorded for a crash report before it is
//! built.
//!
//! A build with no backend still links `concinnity-device`, whose entry points
//! give the answers the callers need: backend construction reports
//! `Unsupported`, and the probes report a machine with no GPU.

use concinnity_core::platform::Platform;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::backend::init::BackendInit;
use concinnity_engine::render::backend::{DeviceProbe, RenderBackend};
use std::sync::OnceLock;

pub(crate) use concinnity_device::KeepWindow;

/// Whether a rendering backend compiles into this build. False leaves the
/// headless loop as the only one that can run a world.
pub(crate) const AVAILABLE: bool = !concinnity_device::COMPILED_PLATFORMS.is_empty();

/// Classify the GPU the renderer would draw on and read what it can run,
/// without building the renderer.
///
/// `None` means the machine exposes no usable GPU, which is the one hardware
/// condition that resolves a run to headless. A GPU that is present but
/// unclassifiable comes back with `GpuProfile::UNKNOWN`, which quality
/// auto-config reads as "no clamp".
pub(crate) fn probe_device() -> Option<DeviceProbe> {
    probe_device_on(crate::platform::current())
}

/// [`probe_device`] through `platform`'s backend rather than the selected one.
pub(crate) fn probe_device_on(platform: Platform) -> Option<DeviceProbe> {
    // Selection, run-mode resolution, the quality ceiling and the capability
    // clamp all ask, and a machine's GPU does not come and go mid-process, so
    // each API's throwaway device handle is built once. WebGPU builds none: it
    // reads the device the page handed over, which each run hands over anew.
    if platform == Platform::WebGpu {
        return concinnity_device::probe_device(platform);
    }
    static PROBED: [OnceLock<Option<DeviceProbe>>; Platform::ALL.len()] =
        [const { OnceLock::new() }; Platform::ALL.len()];
    let slot = Platform::ALL
        .iter()
        .position(|p| *p == platform)
        .unwrap_or(0);
    PROBED[slot]
        .get_or_init(|| concinnity_device::probe_device(platform))
        .clone()
}

/// Build the backend the runtime draws through, or report why there is none.
pub(crate) fn init_backend(init: BackendInit<'_>) -> RenderResult<Box<dyn RenderBackend>> {
    crate::crash::note("backend", init.platform.key());
    concinnity_device::init_backend(init)
}
