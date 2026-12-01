//! The GPU device the page asked for, held until the backend starts.

use std::cell::RefCell;

use concinnity_engine::render::backend::DeviceProbe;

use super::Gpu;

std::thread_local! {
    static GIVEN: RefCell<Option<Gpu>> = const { RefCell::new(None) };
}

/// Hand over the device the page asked for. The next WebGPU backend started on
/// this thread draws with it; until then, it answers what the device is.
pub(super) fn provide(gpu: Gpu) {
    GIVEN.with(|given| *given.borrow_mut() = Some(gpu));
}

/// The device handed over, for the backend starting now.
pub(super) fn take() -> Option<Gpu> {
    GIVEN.with(|given| given.borrow_mut().take())
}

/// What the device handed over is, or `None` when none was: a page whose
/// browser offers no WebGPU.
pub(crate) fn probe_device() -> Option<DeviceProbe> {
    GIVEN.with(|given| given.borrow().as_ref().map(Gpu::probe))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The device answers the probe until a backend takes it, and is taken once.
    #[test]
    fn a_handed_over_device_is_probed_then_taken_once() {
        let Some(crate::webgpu::TestGpu { gpu, _serial }) = crate::webgpu::headless_or_skip()
        else {
            return;
        };
        assert!(probe_device().is_none());
        provide(gpu);
        assert!(probe_device().is_some());
        assert!(take().is_some());
        assert!(take().is_none());
        assert!(probe_device().is_none());
    }
}
