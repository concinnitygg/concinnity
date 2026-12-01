//! The backend factory: route the assembled inputs to the backend the run
//! renders with. A build compiles in the target's native backend and, with the
//! `vulkan` feature, Vulkan beside it; a browser build compiles WebGPU alone. A
//! platform the build did not compile in, and every platform on a build with no
//! backend, reports `Unsupported`. This is the single construction choke
//! point: the client holds only a `Box<dyn RenderBackend>` and never names a
//! concrete backend context.

use concinnity_core::platform::Platform;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::{backend, backend::init};
use concinnity_engine::window::display_mode::DisplayProbe;

/// The graphics APIs this build can render with, the target's native one
/// first. Empty on a target with no window layer.
pub const COMPILED_PLATFORMS: &[Platform] = &[
    #[cfg(backend_metal)]
    Platform::Metal,
    #[cfg(backend_dx)]
    Platform::DirectX,
    #[cfg(backend_vk)]
    Platform::Vulkan,
    #[cfg(backend_webgpu)]
    Platform::WebGpu,
];

/// Probe a cheap throwaway `platform` device handle to classify the GPU and
/// read what it can run, so the quality ceiling and the capability clamp can
/// shape the render targets and effect pipelines the backend sizes at init. Each backend creates
/// only the handle it needs: Metal the default-device handle, DirectX the
/// adapter it would select (with the device that selection makes), Vulkan a
/// surface-free instance (destroyed immediately). WebGPU creates nothing: it
/// reads the device the page handed over.
///
/// `None` means the machine exposes no GPU `platform` can use, including a
/// platform this build did not compile in. That is a different answer from a
/// GPU this code cannot classify (`GpuProfile::UNKNOWN`): the first can only
/// run headless, the second renders at an unclamped quality.
pub fn probe_device(platform: Platform) -> Option<backend::DeviceProbe> {
    match platform {
        #[cfg(backend_dx)]
        Platform::DirectX => crate::directx::probe_device(),
        #[cfg(backend_vk)]
        Platform::Vulkan => crate::vulkan::probe_device(),
        #[cfg(backend_metal)]
        Platform::Metal => crate::metal::probe_device(),
        #[cfg(backend_webgpu)]
        Platform::WebGpu => crate::webgpu::probe_device(),
        _ => None,
    }
}

/// Read the display a window would open on before any window exists, so the
/// quality preset can decide upscaling from the output size. `None` where the
/// window layer does not read it yet (GLFW).
pub fn probe_display() -> Option<DisplayProbe> {
    #[cfg(all(target_os = "macos", any(backend_metal, backend_vk)))]
    {
        crate::appkit::display_mode::main_display_probe()
    }
    #[cfg(all(target_os = "windows", any(backend_dx, backend_vk)))]
    {
        crate::win32::display_mode::primary_display_probe()
    }
    #[cfg(not(any(
        all(target_os = "macos", any(backend_metal, backend_vk)),
        all(target_os = "windows", any(backend_dx, backend_vk))
    )))]
    {
        None
    }
}

/// Route the assembled `BackendInit` to the backend its `platform` names.
/// Construction inputs are documented on `BackendInit` itself.
///
/// # Errors
///
/// Returns an error if this build has no backend for the platform, the
/// platform draws no scene and the world has one, or that backend fails to
/// initialize.
#[cfg_attr(
    not(any(backend_metal, backend_dx, backend_vk)),
    expect(
        clippy::needless_pass_by_value,
        reason = "a build without a native backend only reads the inputs, if it has a backend at all"
    )
)]
pub fn init_backend(init: init::BackendInit<'_>) -> RenderResult<Box<dyn backend::RenderBackend>> {
    check_scene(init.platform, init.requirements)?;
    match init.platform {
        #[cfg(backend_dx)]
        Platform::DirectX => crate::directx::DxContext::new(init)
            .map(|dx| Box::new(dx) as Box<dyn backend::RenderBackend>),
        #[cfg(backend_vk)]
        Platform::Vulkan => crate::vulkan::VkContext::new(init)
            .map(|vk| Box::new(vk) as Box<dyn backend::RenderBackend>),
        #[cfg(backend_metal)]
        Platform::Metal => crate::metal::MtlContext::new(init)
            .map(|mtl| Box::new(mtl) as Box<dyn backend::RenderBackend>),
        #[cfg(backend_webgpu)]
        Platform::WebGpu => crate::webgpu::WebGpuContext::new(&init)
            .map(|webgpu| Box::new(webgpu) as Box<dyn backend::RenderBackend>),
        _ => Err(RenderError::Unsupported { op: "init_backend" }),
    }
}

// A world with a scene needs a backend that draws one.
fn check_scene(platform: Platform, requirements: init::RenderRequirements) -> RenderResult<()> {
    if requirements.scene && !platform.draws_scenes() {
        return Err(RenderError::Other(format!(
            "the {} backend draws no scene, and this application has one",
            platform.label()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_backend_that_draws_scenes_takes_a_world_with_one() {
        let scene = init::RenderRequirements { scene: true };
        let no_scene = init::RenderRequirements { scene: false };
        assert!(check_scene(Platform::Vulkan, scene).is_ok());
        assert!(check_scene(Platform::WebGpu, no_scene).is_ok());
        let refused = check_scene(Platform::WebGpu, scene).unwrap_err();
        assert!(
            refused
                .to_string()
                .contains("WebGPU backend draws no scene"),
            "{refused}"
        );
    }

    #[test]
    fn the_native_backend_is_listed_first() {
        let native = if cfg!(target_os = "macos") {
            Platform::Metal
        } else if cfg!(target_os = "windows") {
            Platform::DirectX
        } else {
            Platform::Vulkan
        };
        assert_eq!(COMPILED_PLATFORMS.first(), Some(&native));
    }

    #[test]
    fn a_platform_the_build_left_out_probes_no_device() {
        for platform in Platform::ALL {
            if !COMPILED_PLATFORMS.contains(&platform) {
                assert!(probe_device(platform).is_none(), "{platform:?}");
            }
        }
    }

    #[test]
    fn a_platform_the_build_left_out_reports_unsupported() {
        let window = concinnity_engine::components::Window::default();
        for platform in Platform::ALL {
            if !COMPILED_PLATFORMS.contains(&platform) {
                let init = init::BackendInit::minimal(platform, &window, Vec::new());
                assert_eq!(
                    init_backend(init).err(),
                    Some(RenderError::Unsupported { op: "init_backend" }),
                    "{platform:?}"
                );
            }
        }
    }

    #[test]
    fn every_compiled_platform_is_listed_once() {
        for platform in Platform::ALL {
            let listed = COMPILED_PLATFORMS
                .iter()
                .filter(|p| **p == platform)
                .count();
            assert!(listed <= 1, "{platform:?}");
        }
        assert_eq!(
            COMPILED_PLATFORMS.contains(&Platform::Vulkan),
            cfg!(backend_vk)
        );
    }
}
