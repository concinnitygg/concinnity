//! The WebGPU backend, through `wgpu`: the browser's GPU in a page. Its tests
//! run on the desktop through wgpu's native layers.
//!
//! A browser hands out its GPU device only asynchronously, while a backend is
//! built synchronously, so the page asks for the device first
//! ([`prepare_gpu`]) and the backend takes it when it starts.

mod canvas_layout;
mod composite;
mod frame;
mod fullscreen;
mod gpu;
mod handoff;
mod input;
mod present;
mod programs;
mod text;
mod texture;
// Drop the expectation once the scene's main pass binds the pool.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "nothing binds the pool until the scene draws")
)]
mod texture_pool;
mod uniform;

#[cfg(backend_webgpu)]
mod context;
#[cfg(backend_webgpu)]
mod events;
#[cfg(backend_webgpu)]
mod window;

#[cfg(backend_webgpu)]
pub(crate) use context::WebGpuContext;
use gpu::Gpu;
#[cfg(backend_webgpu)]
pub(crate) use handoff::probe_device;

/// Ask the browser for a GPU device that can present to `canvas`, for the
/// WebGPU backend started next on this thread to draw with. Once the backend
/// first draws to it, a canvas the page gave no CSS size of its own gets its
/// laid-out size written as one, so its drawing buffer can follow it.
///
/// # Errors
///
/// Returns an error if the browser has no WebGPU, or offers no adapter or
/// device for the canvas.
#[cfg(backend_webgpu)]
pub async fn prepare_gpu(canvas: web_sys::HtmlCanvasElement) -> Result<(), String> {
    handoff::provide(Gpu::for_canvas(canvas).await?);
    Ok(())
}

/// Let go of a device handed over that no backend took, for a run that draws
/// nothing.
#[cfg(backend_webgpu)]
pub fn release_gpu() {
    drop(handoff::take());
}

/// A device on this machine's GPU for a test, held by one test at a time.
#[cfg(test)]
struct TestGpu {
    gpu: Gpu,
    // Dropped after the device: a driver that crashed when devices were made
    // and destroyed on several threads of one test binary at once sees one at
    // a time there.
    _serial: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl std::ops::Deref for TestGpu {
    type Target = Gpu;

    fn deref(&self) -> &Gpu {
        &self.gpu
    }
}

/// A device on this machine's GPU for a test, or `None`, said on stderr, when
/// there is none to test on.
#[cfg(test)]
fn headless_or_skip() -> Option<TestGpu> {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(gpu) = Gpu::headless() else {
        eprintln!("skipped: no GPU adapter for wgpu's native layers");
        return None;
    };
    Some(TestGpu {
        gpu,
        _serial: serial,
    })
}
