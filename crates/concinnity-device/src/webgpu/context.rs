//! The WebGPU backend as the engine drives it: the world's scene, where it has
//! one, planned by the engine's shared frame planner, composited with the text
//! and UI over it and presented to the page's canvas.

use concinnity_core::math::narrow_f32;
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
use concinnity_engine::render::frame::plan::{FrameDevice, FramePlan, camera_inputs, drive_frame};
use concinnity_engine::render::light::lights::LightData;
use concinnity_engine::render::output::hdr::HdrOutputMode;
use concinnity_engine::render::scene_state::SceneState;

use super::frame::{Frame, Overlay, SCENE_FORMAT, SceneDraw};
use super::gpu::{CAPABILITIES, DeviceFault};
use super::present::{self, Acquired};
use super::programs::Programs;
use super::scene::{
    SceneInit, ScenePlan, ScenePrograms, SceneRenderer, draw_path_for, undrawn_content,
};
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
    // The world's scene, where it has one.
    scene: Option<SceneRenderer>,
}

impl WebGpuContext {
    /// Start on the device the page handed over.
    ///
    /// # Errors
    ///
    /// Returns an error if no device was handed over, the canvas cannot
    /// present this device or offers no format to present in, or a program
    /// was not shipped.
    pub(crate) fn new(mut init: BackendInit<'_>) -> RenderResult<Self> {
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

        let artifact = |name: &str| crate::shader::shipped::lookup(Platform::WebGpu, name);
        let refusal = crate::shader::shipped::refusal();
        let programs = Programs::load(&device, artifact, refusal)?;
        let scene = if init.requirements.scene {
            let programs = ScenePrograms::load(&device, artifact, refusal)?;
            let path = draw_path_for(&canvas.user_agent());
            let undrawn = undrawn_content(&init.fx, init.scene.n_skinned, init.shaders.len());
            let init = SceneInit {
                scene: &mut init.scene,
                textures: init.media.textures,
                light_uniforms: init.light_uniforms,
                local_lights: &init.local_lights,
                spot_shadows: &init.spot_shadows,
                area_lights: &init.area_lights,
                background: init.graphics.background.color,
                environment: init.media.env_map_bytes,
                sky: init.media.env_map_background,
                shadows: init.graphics.shadow_params(),
                undrawn,
            };
            Some(SceneRenderer::new(
                &device,
                &queue,
                init,
                &programs,
                (SCENE_FORMAT, path),
            )?)
        } else {
            None
        };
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
            scene,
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
            if let Some(scene) = self.scene.as_mut() {
                scene.resize(&self.device, &self.queue, size);
            }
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
        // The scene leaves the context for the frame, so the planner can hold
        // its state while the context records.
        let Some(mut scene) = self.scene.take() else {
            return match self.acquire()? {
                Some(texture) => self.present(texture, &params, None),
                None => Ok(()),
            };
        };
        let drawn = drive_frame(
            &mut ScenedFrame {
                context: self,
                scene: &mut scene,
            },
            params,
            concinnity_host::clock::monotonic_micros,
        );
        self.scene = Some(scene);
        drawn
    }
}

impl WebGpuContext {
    // Record, submit and present a frame into `texture`, with `scene` drawn
    // where there is one.
    fn present(
        &mut self,
        texture: wgpu::SurfaceTexture,
        params: &FrameParams<'_>,
        scene: Option<SceneDraw<'_>>,
    ) -> RenderResult<()> {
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
            scene,
        )?;
        self.queue.submit([commands]);
        self.queue.present(texture);
        Ok(())
    }

    // The surface's next texture, or `None` for a frame with nothing to draw on.
    fn acquire(&self) -> RenderResult<Option<wgpu::SurfaceTexture>> {
        match present::acquired(self.canvas.surface.get_current_texture())? {
            Acquired::Frame(texture) => Ok(Some(texture)),
            Acquired::Skip => Ok(None),
            Acquired::Reconfigure => {
                self.canvas.surface.configure(&self.device, &self.config);
                Err(RenderError::SwapchainOutOfDate)
            }
        }
    }
}

// A frame of a world with a scene, the scene held apart from the context.
struct ScenedFrame<'a> {
    context: &'a mut WebGpuContext,
    scene: &'a mut SceneRenderer,
}

impl FrameDevice for ScenedFrame<'_> {
    type Frame = wgpu::SurfaceTexture;

    fn frame_scene(&mut self) -> &mut SceneState {
        self.scene.state_mut()
    }

    fn draws_atmosphere(&self) -> bool {
        false
    }

    fn prepare(&mut self, _: &FrameParams<'_>) -> RenderResult<()> {
        Ok(())
    }

    fn reset_history(&mut self) {}

    fn begin(&mut self, _: &FrameParams<'_>) -> RenderResult<Option<Self::Frame>> {
        self.context.acquire()
    }

    fn plan(&mut self, _: &Self::Frame, params: &FrameParams<'_>) -> RenderResult<FramePlan> {
        let camera = camera_inputs(self.scene.state(), params);
        self.scene.plan(&ScenePlan {
            camera,
            elapsed: narrow_f32(params.elapsed),
            size: [self.context.config.width, self.context.config.height],
            world_hidden: params.world_hidden,
        })
    }

    fn execute(
        &mut self,
        frame: Self::Frame,
        plan: &FramePlan,
        params: &FrameParams<'_>,
    ) -> RenderResult<()> {
        let scene = SceneDraw {
            renderer: self.scene,
            plan,
        };
        self.context.present(frame, params, Some(scene))
    }

    fn finish(&mut self, _: &FramePlan) {}
}

impl SceneHost for WebGpuContext {
    fn scene(&self) -> Option<&SceneState> {
        self.scene.as_ref().map(SceneRenderer::state)
    }
    fn scene_mut(&mut self) -> Option<&mut SceneState> {
        self.scene.as_mut().map(SceneRenderer::state_mut)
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
impl LightTables for WebGpuContext {
    fn spot_slice_count(&self) -> usize {
        self.scene.as_ref().map_or(0, SceneRenderer::spot_count)
    }

    fn rewrite_light_tables(&mut self, data: &LightData) -> RenderResult<()> {
        let queue = &self.queue;
        self.scene
            .as_mut()
            .map_or(Ok(()), |scene| scene.rewrite_lights(queue, data))
    }
}
impl SdfVolumeShaders for WebGpuContext {}
impl WorldReload for WebGpuContext {}
impl WorldShaders for WebGpuContext {}
