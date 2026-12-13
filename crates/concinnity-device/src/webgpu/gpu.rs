//! The GPU device the backend draws with, and where it presents.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use concinnity_engine::render::backend::error::{DeviceLostReason, RenderError};
use concinnity_engine::render::backend::{DeviceCapabilities, DeviceProbe, GpuProfile, GpuVendor};
use concinnity_engine::render::output::upscaler::UpscalerAvailability;

/// What the WebGPU backend can run: no hardware ray tracing and no vendor
/// upscaler, and draw slots that are rebuilt rather than rewritten in place.
pub(super) const CAPABILITIES: DeviceCapabilities = DeviceCapabilities {
    ray_tracing: false,
    ray_tracing_with_xess: false,
    selectable_upscaler: false,
    upscalers: UpscalerAvailability::NONE,
    reuses_build_slots: false,
    rewrites_draws: false,
};

// How many uncaptured device errors are logged before the rest go unlogged,
// so one repeating every frame cannot flood the console.
const LOGGED_ERRORS: u32 = 8;

/// A WebGPU device and its queue, with the canvas it presents to in a page.
pub(super) struct Gpu {
    pub(super) adapter: wgpu::Adapter,
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) fault: DeviceFault,
    #[cfg(backend_webgpu)]
    pub(super) canvas: super::window::Canvas,
}

/// The first thing that went wrong with the device outside any call that could
/// return it: a loss, when the browser's GPU process restarts or it reclaims a
/// background tab's device, or an error, such as a program the browser refused
/// or an allocation it could not make. Either leaves the objects involved
/// unusable for good, so the fault stays and ends the run.
#[derive(Clone, Default)]
pub(super) struct DeviceFault(Arc<Mutex<Option<RenderError>>>);

impl DeviceFault {
    // Record what goes wrong with `device` as it happens. Uncaptured errors
    // are logged, the first few of them, rather than left to wgpu's default,
    // which panics.
    fn watch(device: &wgpu::Device) -> Self {
        let fault = Self::default();
        let lost = fault.clone();
        device.set_device_lost_callback(move |reason, detail| {
            lost.record_with(|| RenderError::DeviceLost {
                reason: lost_reason(reason),
                detail,
            });
        });
        let failed = fault.clone();
        let seen = AtomicU32::new(0);
        device.on_uncaptured_error(Arc::new(move |error| {
            let nth = seen.fetch_add(1, Ordering::Relaxed);
            if nth < LOGGED_ERRORS {
                tracing::error!("WebGPU: {error}");
            } else if nth == LOGGED_ERRORS {
                tracing::error!("WebGPU: further errors are not logged");
            }
            failed.record_with(|| RenderError::Other(format!("WebGPU: {error}")));
        }));
        fault
    }

    // Keep the first fault, built only if it is the first: what follows it is
    // usually its consequence.
    fn record_with(&self, fault: impl FnOnce() -> RenderError) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert_with(fault);
    }

    /// The first fault, if the device had one.
    pub(super) fn error(&self) -> Option<RenderError> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

// A device the backend destroyed is gone for good; a browser gives no other
// reason it can act on.
fn lost_reason(reason: wgpu::DeviceLostReason) -> DeviceLostReason {
    match reason {
        wgpu::DeviceLostReason::Destroyed => DeviceLostReason::Removed,
        wgpu::DeviceLostReason::Unknown => DeviceLostReason::Unknown,
    }
}

impl Gpu {
    /// Ask the browser for a GPU device that can present to `canvas`.
    ///
    /// # Errors
    ///
    /// Returns an error if the browser has no WebGPU, offers no adapter for the
    /// canvas, or refuses a device.
    #[cfg(backend_webgpu)]
    pub(super) async fn for_canvas(canvas: web_sys::HtmlCanvasElement) -> Result<Self, String> {
        let instance = wgpu::Instance::new(instance_descriptor(wgpu::Backends::BROWSER_WEBGPU));
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| format!("WebGPU: the canvas gave no surface: {e}"))?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("WebGPU: no adapter: {e}"))?;
        let (device, queue) = request_device(&adapter).await?;
        Ok(Self {
            fault: DeviceFault::watch(&device),
            adapter,
            device,
            queue,
            canvas: super::window::Canvas::new(canvas, surface),
        })
    }

    /// A device on this machine's own GPU through wgpu's native layers, held
    /// to WebGPU's default limits, or `None` when there is no usable GPU.
    #[cfg(test)]
    pub(super) fn headless() -> Option<Self> {
        let instance = wgpu::Instance::new(instance_descriptor(wgpu::Backends::PRIMARY));
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let (device, queue) = pollster::block_on(request_device(&adapter)).ok()?;
        Some(Self {
            fault: DeviceFault::watch(&device),
            adapter,
            device,
            queue,
        })
    }

    /// What the device is, as the settings resolver reads it before the
    /// renderer is sized.
    pub(super) fn probe(&self) -> DeviceProbe {
        let info = self.adapter.get_info();
        DeviceProbe {
            profile: profile(info.vendor, info.device_type),
            name: info.name,
            capabilities: CAPABILITIES,
        }
    }
}

fn instance_descriptor(backends: wgpu::Backends) -> wgpu::InstanceDescriptor {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = backends;
    descriptor
}

// The optional features the backend takes where the adapter offers them: BC
// compression keeps BC7 textures compressed on the GPU, and a nonzero first
// instance in an indirect draw carries each scene draw's record.
const OPTIONAL_FEATURES: wgpu::Features =
    wgpu::Features::TEXTURE_COMPRESSION_BC.union(wgpu::Features::INDIRECT_FIRST_INSTANCE);

// A device held to WebGPU's default limits, whatever the adapter offers, so a
// native device refuses what a browser would, except for the texture sizes,
// which follow the adapter so a large canvas draws at its full resolution, and
// the array layers and storage sizes, so a world with many textures of one
// class or a large scene fits where the adapter allows.
async fn request_device(adapter: &wgpu::Adapter) -> Result<(wgpu::Device, wgpu::Queue), String> {
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("concinnity"),
            required_features: adapter.features() & OPTIONAL_FEATURES,
            required_limits: wgpu::Limits {
                max_texture_array_layers: adapter.limits().max_texture_array_layers,
                max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
                max_buffer_size: adapter.limits().max_buffer_size,
                ..wgpu::Limits::default().using_resolution(adapter.limits())
            },
            ..Default::default()
        })
        .await
        .map_err(|e| format!("WebGPU: the adapter refused a device: {e}"))?;
    Ok((device, queue))
}

// The coarse class an adapter's report places it in. Browsers report little
// beyond the kind of device, so the tier stays unknown.
fn profile(vendor: u32, device_type: wgpu::DeviceType) -> GpuProfile {
    GpuProfile {
        vendor: GpuVendor::from_pci_id(vendor),
        discrete: device_type == wgpu::DeviceType::DiscreteGpu,
        unified_memory: device_type == wgpu::DeviceType::IntegratedGpu,
        ..GpuProfile::UNKNOWN
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::render::backend::GpuTier;

    #[test]
    fn a_report_places_the_adapter_without_guessing_its_tier() {
        let discrete = profile(0x10DE, wgpu::DeviceType::DiscreteGpu);
        assert_eq!(discrete.vendor, GpuVendor::Nvidia);
        assert!(discrete.discrete && !discrete.unified_memory);
        assert_eq!(discrete.tier, GpuTier::Unknown);

        let integrated = profile(0, wgpu::DeviceType::IntegratedGpu);
        assert_eq!(integrated.vendor, GpuVendor::Other);
        assert!(integrated.unified_memory && !integrated.discrete);
    }

    // A program the device refuses outside any error scope leaves the fault
    // a frame then returns, and a later loss does not replace it.
    #[test]
    fn the_first_uncaptured_error_is_the_fault_on_gpu() {
        let Some(gpu) = crate::webgpu::headless_or_skip() else {
            return;
        };
        assert!(gpu.fault.error().is_none());
        let _broken = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("broken"),
                source: wgpu::ShaderSource::Wgsl("not wgsl".into()),
            });
        gpu.device.destroy();
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        let fault = gpu.fault.error();
        assert!(matches!(fault, Some(RenderError::Other(_))), "{fault:?}");
    }

    // A destroyed device reports itself lost, which is what a frame checks.
    #[test]
    fn a_lost_device_says_why_on_gpu() {
        let Some(gpu) = crate::webgpu::headless_or_skip() else {
            return;
        };
        assert!(gpu.fault.error().is_none());
        gpu.device.destroy();
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        let lost = gpu.fault.error();
        assert!(
            matches!(
                lost,
                Some(RenderError::DeviceLost {
                    reason: DeviceLostReason::Removed,
                    ..
                })
            ),
            "{lost:?}"
        );
    }
}
