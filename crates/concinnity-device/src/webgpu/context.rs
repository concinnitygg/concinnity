//! The WebGPU backend as the engine drives it: a frame without a scene,
//! presented to the page's canvas.

use concinnity_core::platform::Platform;
use concinnity_engine::bake::texture::TextureImage;
use concinnity_engine::gfx::mesh_payload::SkinnedVertex;
use concinnity_engine::gfx::render_types::{
    CompositeParams, CompositeView, PostProcessParams, PostProcessTunables, SkinnedDrawObject,
    TextureSlot,
};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::backend::init::BackendInit;
use concinnity_engine::render::backend::{
    BackendProbe, CullReadback, DecalPass, DeviceCapabilities, DrawStreaming, EmitterPass,
    FrameCapture, FrameParams, GeometryBuffers, GeometryEdit, GeometryRebuild, GpuProfile,
    LightTables, PlanetReshape, RenderBackend, SceneHost, SdfVolumeShaders, SkinnedDraws,
    TextureUploads, WindowControl, WorldReload, WorldShaders,
};
use concinnity_engine::render::config::apply::SettingsTarget;
use concinnity_engine::render::output::hdr::HdrOutputMode;
use concinnity_engine::render::scene_state::SceneState;

use super::frame::{Frame, Overlay};
use super::gpu::{CAPABILITIES, DeviceFault};
use super::present::{self, Acquired};
use super::programs::Programs;
use super::window::Canvas;
use super::{Gpu, handoff};

/// The WebGPU backend.
pub(crate) struct WebGpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    fault: DeviceFault,
    // The largest texture the device makes, which bounds the canvas's buffer.
    max_texture: u32,
    canvas: Canvas,
    config: wgpu::SurfaceConfiguration,
    // The drawing buffer size the surface is configured at, once it is.
    configured: Option<(u32, u32)>,
    profile: GpuProfile,
    frame: Frame,
    post: PostProcessParams,
}

impl WebGpuContext {
    /// Start on the device the page handed over.
    ///
    /// # Errors
    ///
    /// Returns an error if no device was handed over, the canvas cannot
    /// present this device or offers no format to present in, or a program
    /// was not shipped.
    pub(crate) fn new(init: &BackendInit<'_>) -> RenderResult<Self> {
        let gpu = handoff::take()
            .ok_or_else(|| RenderError::Other("no WebGPU device was handed over".into()))?;
        let profile = gpu.probe().profile;
        let Gpu {
            adapter,
            device,
            queue,
            fault,
            canvas,
        } = gpu;
        let max_texture = device.limits().max_texture_dimension_2d;
        // Sized for real when the canvas is first laid out.
        let mut config = canvas
            .surface
            .get_default_config(&adapter, 1, 1)
            .ok_or_else(|| RenderError::Other("the canvas cannot present this device".into()))?;
        let formats = canvas.surface.get_capabilities(&adapter).formats;
        config.format = present::output_format(&formats)
            .ok_or_else(|| RenderError::Other("the canvas offers no format".into()))?;

        let programs = Programs::load(
            &device,
            |name| crate::shader::shipped::lookup(Platform::WebGpu, name),
            crate::shader::shipped::refusal(),
        )?;
        let frame = Frame::new(
            &device,
            &queue,
            &programs,
            config.format,
            init.graphics.background.color,
            &init.media.text_atlases,
        );
        Ok(Self {
            device,
            queue,
            fault,
            max_texture,
            canvas,
            config,
            configured: None,
            profile,
            frame,
            post: HdrOutputMode::Sdr.post_process_params(init.graphics.post_process()),
        })
    }

    // Follow the canvas when the page lays it out at another size or moves to a
    // screen with another pixel ratio. False while there is nothing to draw on.
    fn fit_to_canvas(&mut self) -> bool {
        let Some(size) = self.canvas.fit(self.max_texture) else {
            return false;
        };
        if self.configured != Some(size) {
            self.config.width = size.0;
            self.config.height = size.1;
            self.canvas.surface.configure(&self.device, &self.config);
            self.frame.resize(&self.device, size);
            self.configured = Some(size);
        }
        true
    }
}

impl RenderBackend for WebGpuContext {
    fn window(&self) -> &dyn WindowControl {
        &self.canvas
    }

    fn window_mut(&mut self) -> &mut dyn WindowControl {
        &mut self.canvas
    }

    // A browser has no blocking wait; it finishes the submitted work itself.
    fn wait_idle(&self) {}

    fn draw_frame(&mut self, params: FrameParams<'_>) -> RenderResult<()> {
        if let Some(fault) = self.fault.error() {
            return Err(fault);
        }
        if !self.fit_to_canvas() {
            return Ok(());
        }
        let texture = match present::acquired(self.canvas.surface.get_current_texture())? {
            Acquired::Frame(texture) => texture,
            Acquired::Skip => return Ok(()),
            Acquired::Reconfigure => {
                self.canvas.surface.configure(&self.device, &self.config);
                return Err(RenderError::SwapchainOutOfDate);
            }
        };

        let composite = CompositeParams::plain(
            self.post,
            CompositeView {
                near: params.near,
                view_distance: params.view_distance,
                sunlight: params.sunlight,
                exposure: self.post.exposure,
            },
        );
        let overlay = Overlay {
            calls: params.text_calls,
            logical: self.canvas.logical_size(),
        };
        let commands = self.frame.record(
            &self.device,
            &self.queue,
            &texture.texture,
            &composite,
            overlay,
        )?;
        self.queue.submit([commands]);
        self.queue.present(texture);
        Ok(())
    }
}

// The backend draws no scene, so it hosts none.
impl SceneHost for WebGpuContext {
    fn scene(&self) -> Option<&SceneState> {
        None
    }
    fn scene_mut(&mut self) -> Option<&mut SceneState> {
        None
    }
    fn edit_geometry(&mut self, _edit: GeometryEdit<'_>) -> Option<RenderResult<()>> {
        None
    }
}

impl BackendProbe for WebGpuContext {
    fn capabilities(&self) -> DeviceCapabilities {
        CAPABILITIES
    }

    fn gpu_profile(&self) -> GpuProfile {
        self.profile
    }
}

impl SkinnedDraws for WebGpuContext {
    fn upload_skinned(
        &mut self,
        _vertices: &[SkinnedVertex],
        _indices: &[u32],
        _draw_objects: Vec<SkinnedDrawObject>,
    ) -> RenderResult<()> {
        Err(RenderError::Unsupported {
            op: "upload_skinned",
        })
    }
}

impl TextureUploads for WebGpuContext {
    fn evict_texture_slot(&mut self, _slot: TextureSlot) -> RenderResult<()> {
        Err(RenderError::Unsupported {
            op: "evict_texture_slot",
        })
    }
    fn update_texture_slot(
        &mut self,
        _slot: TextureSlot,
        _image: &TextureImage,
    ) -> RenderResult<()> {
        Err(RenderError::Unsupported {
            op: "update_texture_slot",
        })
    }
}

impl DrawStreaming for WebGpuContext {
    fn setup_chunk_streaming(
        &mut self,
        _chunk_vtx_bytes: usize,
        _chunk_idx_bytes: usize,
    ) -> RenderResult<()> {
        Err(RenderError::Unsupported {
            op: "setup_chunk_streaming",
        })
    }
}

impl CullReadback for WebGpuContext {}
impl FrameCapture for WebGpuContext {}
impl GeometryBuffers for WebGpuContext {}
impl GeometryRebuild for WebGpuContext {}
impl PlanetReshape for WebGpuContext {}
impl SettingsTarget for WebGpuContext {
    fn push_post_process(&mut self, tunables: PostProcessTunables) {
        self.post.set_tunables(tunables);
    }
}
impl DecalPass for WebGpuContext {}
impl EmitterPass for WebGpuContext {}
impl LightTables for WebGpuContext {}
impl SdfVolumeShaders for WebGpuContext {}
impl WorldReload for WebGpuContext {}
impl WorldShaders for WebGpuContext {}
