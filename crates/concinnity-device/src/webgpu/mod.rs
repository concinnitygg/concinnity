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
// Drop the expectation once the frame draws the scene.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        unused_imports,
        reason = "nothing draws the scene until its passes exist"
    )
)]
mod scene;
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

/// Whether this host has the compilers that make the shipped WGSL, said on
/// stderr when it does not.
#[cfg(test)]
fn compilers_or_skip() -> bool {
    let present = concinnity_shader::dxc_available() && concinnity_shader::tint_available();
    if !present {
        eprintln!("skipped: no dxc or Tint to compile the shipped WGSL");
    }
    present
}

/// The program the WebGPU plan ships as `name`, compiled once per test binary.
#[cfg(test)]
fn shipped_artifact(name: &str) -> Option<crate::shader::shipped::Shipped<'static>> {
    use concinnity_core::platform::Platform;
    use concinnity_engine::render::shader::source::source_digest;
    static SHIPPED: std::sync::OnceLock<Vec<(String, u64, Vec<u8>)>> = std::sync::OnceLock::new();
    let shipped = SHIPPED.get_or_init(|| {
        crate::shader::shipped::plan(Platform::WebGpu)
            .expect("the web plan")
            .into_iter()
            .map(|planned| {
                let wgsl = planned.compile().expect("the program compiles for WebGPU");
                (planned.name, source_digest(&planned.source), wgsl)
            })
            .collect()
    });
    shipped
        .iter()
        .find(|(shipped, ..)| shipped == name)
        .map(|(_, digest, wgsl)| (*digest, wgsl.as_slice()))
}

/// `size` bytes `copy` writes into a readback buffer after `encoder`'s work.
#[cfg(test)]
fn read_back(
    gpu: &Gpu,
    mut encoder: wgpu::CommandEncoder,
    copy: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
    size: u64,
) -> Vec<u8> {
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    copy(&mut encoder, &buffer);
    gpu.queue.submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |result| {
        result.expect("the readback maps");
    });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the work finishes");
    buffer
        .slice(..)
        .get_mapped_range()
        .expect("the readback is mapped")
        .to_vec()
}
