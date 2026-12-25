//! One frame without a scene: the HDR scene target cleared to the world's
//! background, composited onto the output, and the text and UI overlay drawn
//! over it.

use std::cell::RefCell;

use concinnity_engine::gfx::render_types::{CompositeParams, TextDrawCall};
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::frame::plan::FramePlan;
use concinnity_engine::render::fullscreen::{self, CompositeEncoder, TextBindCache};

use super::composite::CompositePass;
use super::programs::Programs;
use super::scene::SceneRenderer;
use super::text::{Target, TextPass};

/// The format of the HDR scene target the composite reads.
pub(super) const SCENE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

// The HDR target a frame's scene lands in, at the output's size.
struct SceneTarget {
    view: wgpu::TextureView,
}

impl SceneTarget {
    // A target `size` pixels across.
    fn new(device: &wgpu::Device, size: (u32, u32)) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scene"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SCENE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Self {
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
        }
    }
}

/// What a frame overlays on the composited image: the text and UI calls, and
/// the overlay's size in its logical units.
#[derive(Clone, Copy)]
pub(super) struct Overlay<'a> {
    pub(super) calls: &'a [TextDrawCall],
    pub(super) logical: (f32, f32),
}

/// The passes of a frame without a scene, and what they draw into: the scene
/// target cleared to the world's `background`, composited onto the output, and
/// the overlay drawn over it.
pub(super) struct Frame {
    scene: SceneTarget,
    composite: CompositePass,
    text: TextPass,
    background: [f32; 4],
}

impl Frame {
    /// The passes writing an output of `format`, sampling the glyph and sprite
    /// `atlases` (each one's width, height and RGBA8 texels), with a scene
    /// target sized for real by the first [`resize`](Self::resize).
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        programs: &Programs,
        format: wgpu::TextureFormat,
        background: [f32; 4],
        atlases: &[(u32, u32, Vec<u8>)],
    ) -> Self {
        let scene = SceneTarget::new(device, (1, 1));
        let composite = CompositePass::new(device, queue, programs, format, &scene.view);
        Self {
            scene,
            composite,
            text: TextPass::new(device, queue, programs, format, atlases),
            background,
        }
    }

    /// Size the scene target for an output `size` pixels across.
    pub(super) fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        self.scene = SceneTarget::new(device, size);
        self.composite.set_scene(device, &self.scene.view);
    }

    /// Record a frame onto `output` under `params`, with `overlay` over it:
    /// `scene` drawn into the scene target where there is one, else the
    /// background.
    ///
    /// # Errors
    ///
    /// Returns an error if the overlay cannot be recorded.
    pub(super) fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output: &wgpu::Texture,
        params: &CompositeParams,
        overlay: Overlay<'_>,
        scene: Option<SceneDraw<'_>>,
    ) -> RenderResult<wgpu::CommandBuffer> {
        let target = output.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame"),
        });
        match scene {
            Some(SceneDraw { renderer, plan }) => {
                renderer.record(queue, &mut encoder, &self.scene.view, plan);
            }
            None => self.clear_scene(&mut encoder),
        }
        self.composite.prepare(queue, params);
        self.text
            .prepare(device, queue, overlay.calls, overlay.logical);
        let pass = RefCell::new(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }));
        let passes = OverlaidComposite {
            composite: &self.composite,
            text: &self.text,
            target: Target {
                logical: overlay.logical,
                attach: (output.width(), output.height()),
            },
        };
        let recorded = fullscreen::encode_composite_chain(&passes, &pass, &(), overlay.calls);
        // The pass ends here, before the encoder it records into finishes.
        drop(pass);
        recorded?;
        Ok(encoder.finish())
    }
}

impl Frame {
    // Clear the scene target to the world's background.
    fn clear_scene(&self, encoder: &mut wgpu::CommandEncoder) {
        let [r, g, b, a] = self.background.map(f64::from);
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.scene.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
}

/// A scene a frame draws, and the plan it draws it under.
pub(super) struct SceneDraw<'a> {
    pub(super) renderer: &'a mut SceneRenderer,
    pub(super) plan: &'a FramePlan,
}

// The composite and the overlay over it, in the one pass the shared chain
// records them in. The pass is open before the chain starts and ends when it
// drops, so neither end has anything to do.
struct OverlaidComposite<'a> {
    composite: &'a CompositePass,
    text: &'a TextPass,
    target: Target,
}

impl<'a> CompositeEncoder for OverlaidComposite<'a> {
    type Rec = RefCell<wgpu::RenderPass<'a>>;
    type Args = ();

    fn begin_composite(&self, _pass: &Self::Rec, _args: &()) {}

    fn composite_draw(&self, pass: &Self::Rec, _args: &()) {
        self.composite.draw(&mut pass.borrow_mut());
    }

    fn begin_text(&self, pass: &Self::Rec, _args: &()) -> bool {
        self.text.begin(&mut pass.borrow_mut())
    }

    fn text_draw(
        &self,
        pass: &Self::Rec,
        _args: &(),
        idx: usize,
        call: &TextDrawCall,
        cache: &mut TextBindCache,
    ) -> RenderResult<()> {
        self.text
            .draw(&mut pass.borrow_mut(), idx, call, self.target, cache);
        Ok(())
    }

    fn end_composite(&self, _pass: &Self::Rec, _args: &()) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::webgpu::TestGpu;
    use concinnity_engine::gfx::render_types::{
        ColorGradeParams, CompositeView, PostProcessParams, PostProcessTunables, TextVertex,
    };
    use concinnity_engine::render::output::hdr::HdrOutputMode;

    const OUTPUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
    const SIZE: u32 = 64;
    const SIDE: f32 = SIZE as f32;
    // Bytes to a row of the readback, as a texture copy needs.
    const ROW: u32 = 256;

    const RED: [u8; 3] = [255, 0, 0];
    const GREEN: [u8; 3] = [0, 255, 0];
    const BLUE: [u8; 3] = [0, 0, 255];

    // SDR post-process parameters at `exposure`, with bloom, the vignette, the
    // grade and FXAA off.
    fn sdr(exposure: f32) -> PostProcessParams {
        HdrOutputMode::Sdr.post_process_params(PostProcessTunables {
            bloom_intensity: 0.0,
            bloom_threshold: 1.0,
            bloom_knee: 0.5,
            exposure,
            vignette: 0.0,
            lut_strength: 0.0,
            fxaa: 0.0,
            grade: ColorGradeParams::NEUTRAL,
        })
    }

    // A device, the shipped programs and a `SIZE` square output, with an
    // error scope open over everything the test does with them.
    struct Fixture {
        programs: Programs,
        output: wgpu::Texture,
        errors: Option<wgpu::ErrorScopeGuard>,
        gpu: TestGpu,
    }

    impl Fixture {
        // `None` on a host without Tint or a GPU.
        fn new() -> Option<Self> {
            if !crate::webgpu::compilers_or_skip() {
                return None;
            }
            let gpu = crate::webgpu::headless_or_skip()?;
            let errors = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let programs = Programs::load(&gpu.device, crate::webgpu::shipped_artifact, None)
                .expect("every program was shipped");
            let output = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("output"),
                size: wgpu::Extent3d {
                    width: SIZE,
                    height: SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: OUTPUT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            Some(Self {
                programs,
                output,
                errors: Some(errors),
                gpu,
            })
        }

        // A frame over `background`, sampling `atlases`, at the output's size.
        fn frame(&self, background: [f32; 4], atlases: &[(u32, u32, Vec<u8>)]) -> Frame {
            let mut frame = Frame::new(
                &self.gpu.device,
                &self.gpu.queue,
                &self.programs,
                OUTPUT,
                background,
                atlases,
            );
            frame.resize(&self.gpu.device, (SIZE, SIZE));
            frame
        }

        // The output's pixels after `frame` with `calls` over it, `ROW` bytes
        // to a row.
        fn draw(&self, frame: &mut Frame, calls: &[TextDrawCall]) -> Vec<u8> {
            self.draw_graded(frame, calls, ColorGradeParams::NEUTRAL)
        }

        // As `draw`, with the scene under `grade`.
        fn draw_graded(
            &self,
            frame: &mut Frame,
            calls: &[TextDrawCall],
            grade: ColorGradeParams,
        ) -> Vec<u8> {
            let (device, queue) = (&self.gpu.device, &self.gpu.queue);
            let post = PostProcessParams { grade, ..sdr(1.0) };
            let view = CompositeView {
                near: 0.1,
                view_distance: None,
                sunlight: 0.0,
                exposure: post.exposure,
            };
            let params = CompositeParams::plain(post, view);
            let overlay = Overlay {
                calls,
                logical: (SIDE, SIDE),
            };
            let commands = frame
                .record(device, queue, &self.output, &params, overlay, None)
                .expect("the frame records");
            queue.submit([commands]);
            let encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            crate::webgpu::read_back(
                &self.gpu,
                encoder,
                |encoder, readback| {
                    encoder.copy_texture_to_buffer(
                        self.output.as_image_copy(),
                        wgpu::TexelCopyBufferInfo {
                            buffer: readback,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(ROW),
                                rows_per_image: Some(SIZE),
                            },
                        },
                        self.output.size(),
                    );
                },
                u64::from(ROW * SIZE),
            )
        }

        // Close the error scope and assert nothing went wrong in it.
        fn assert_no_errors(mut self) {
            if let Some(errors) = self.errors.take() {
                let error = pollster::block_on(errors.pop());
                assert!(error.is_none(), "{error:?}");
            }
        }
    }

    fn pixel(pixels: &[u8], x: u32, y: u32) -> [u8; 3] {
        let at = (y * ROW + x * 4) as usize;
        [pixels[at], pixels[at + 1], pixels[at + 2]]
    }

    // A quad from `left` to `right` across the whole height, in `color`, from
    // `atlas`, `mode` as `text.hlsl` reads it with `uv` at every corner.
    struct Quad {
        left: f32,
        right: f32,
        color: [f32; 3],
        uv: [f32; 2],
        mode: f32,
        atlas: usize,
        clip: Option<[f32; 4]>,
    }

    impl Quad {
        // A solid fill from `left` to `right`: a negative u marks one, with
        // its alpha in v.
        fn solid(color: [f32; 3], left: f32, right: f32) -> Self {
            Self {
                left,
                right,
                color,
                uv: [-1.0, 1.0],
                mode: 0.0,
                atlas: 0,
                clip: None,
            }
        }

        // A sprite sampling `atlas`, untinted and opaque.
        fn sprite(atlas: usize, left: f32, right: f32) -> Self {
            Self {
                left,
                right,
                color: [1.0; 3],
                uv: [0.5; 2],
                mode: 1.0,
                atlas,
                clip: None,
            }
        }

        fn call(&self) -> TextDrawCall {
            let corner = |x: f32, y: f32| TextVertex {
                pos: [x, y],
                uv: self.uv,
                color: self.color,
                mode: self.mode,
            };
            TextDrawCall {
                vertices: vec![
                    corner(self.left, 0.0),
                    corner(self.right, 0.0),
                    corner(self.right, SIDE),
                    corner(self.left, SIDE),
                ],
                indices: vec![0, 1, 2, 0, 2, 3],
                atlas_slot: self.atlas,
                clip_rect: self.clip,
                layer: 0,
                rank: 0,
            }
        }
    }

    const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
    const LEFT: u32 = SIZE / 4;
    const RIGHT: u32 = SIZE * 3 / 4;
    const MIDDLE: u32 = SIZE / 2;

    // The composite draws the cleared scene onto the output: a black
    // background stays dark, and a bright one on a resized scene target comes
    // out bright.
    #[test]
    fn a_frame_composites_its_background_onto_the_output_on_gpu() {
        let Some(fixture) = Fixture::new() else {
            return;
        };
        let dark = fixture.draw(&mut fixture.frame(BLACK, &[]), &[]);
        let mut bright = fixture.frame([4.0, 4.0, 4.0, 1.0], &[]);
        bright.resize(&fixture.gpu.device, (SIZE / 2, SIZE / 2));
        let bright = fixture.draw(&mut bright, &[]);
        fixture.assert_no_errors();
        let (dark, bright) = (pixel(&dark, MIDDLE, MIDDLE), pixel(&bright, MIDDLE, MIDDLE));
        assert!(dark.iter().all(|&c| c <= 2), "{dark:?}");
        assert!(bright.iter().all(|&c| c >= 128), "{bright:?}");
    }

    // The color grade moves the scene's color: a warm balance lifts red over
    // blue on a gray scene, and no saturation grays a colored one.
    #[test]
    fn the_composite_grades_the_scene_on_gpu() {
        let Some(fixture) = Fixture::new() else {
            return;
        };
        let mut gray = fixture.frame([0.3, 0.3, 0.3, 1.0], &[]);
        let plain = fixture.draw(&mut gray, &[]);
        let warm = ColorGradeParams {
            balance: [1.25, 1.0, 0.75],
            ..ColorGradeParams::NEUTRAL
        };
        let warm = fixture.draw_graded(&mut gray, &[], warm);
        let mut orange = fixture.frame([0.6, 0.2, 0.05, 1.0], &[]);
        let colorless = ColorGradeParams {
            saturation: 0.0,
            ..ColorGradeParams::NEUTRAL
        };
        let colorless = fixture.draw_graded(&mut orange, &[], colorless);
        fixture.assert_no_errors();
        let [r, g, b] = pixel(&plain, MIDDLE, MIDDLE);
        assert!(r == g && g == b, "{:?}", [r, g, b]);
        let [r, g, b] = pixel(&warm, MIDDLE, MIDDLE);
        assert!(r > g + 4 && g > b + 4, "{:?}", [r, g, b]);
        let [r, g, b] = pixel(&colorless, MIDDLE, MIDDLE);
        assert!(r.abs_diff(g) <= 1 && g.abs_diff(b) <= 1, "{:?}", [r, g, b]);
        assert!(g > 16, "{:?}", [r, g, b]);
    }

    // The overlay draws over the composite in call order, each call under its
    // own clip: a red quad over everything, then a green one clipped to the
    // left half.
    #[test]
    fn the_overlay_draws_its_calls_over_the_composite_under_their_clips_on_gpu() {
        let Some(fixture) = Fixture::new() else {
            return;
        };
        let mut frame = fixture.frame(BLACK, &[(1, 1, vec![255; 4])]);
        let calls = [
            Quad::solid([1.0, 0.0, 0.0], 0.0, SIDE).call(),
            Quad {
                clip: Some([0.0, 0.0, SIDE / 2.0, SIDE]),
                ..Quad::solid([0.0, 1.0, 0.0], 0.0, SIDE)
            }
            .call(),
        ];
        let pixels = fixture.draw(&mut frame, &calls);
        fixture.assert_no_errors();
        assert_eq!(pixel(&pixels, RIGHT, MIDDLE), RED);
        assert_eq!(pixel(&pixels, LEFT, MIDDLE), GREEN);
    }

    // A sprite samples the atlas its call names, and consecutive calls on
    // different atlases each get their own.
    #[test]
    fn each_sprite_samples_its_own_atlas_on_gpu() {
        let Some(fixture) = Fixture::new() else {
            return;
        };
        let atlases = [(1, 1, vec![255, 0, 0, 255]), (1, 1, vec![0, 0, 255, 255])];
        let mut frame = fixture.frame(BLACK, &atlases);
        let calls = [
            Quad::sprite(0, 0.0, SIDE / 2.0).call(),
            Quad::sprite(1, SIDE / 2.0, SIDE).call(),
        ];
        let pixels = fixture.draw(&mut frame, &calls);
        fixture.assert_no_errors();
        assert_eq!(pixel(&pixels, LEFT, MIDDLE), RED);
        assert_eq!(pixel(&pixels, RIGHT, MIDDLE), BLUE);
    }

    // Without an atlas the overlay has nothing to draw with, so its calls
    // leave the composite as it was.
    #[test]
    fn without_an_atlas_the_overlay_draws_nothing_on_gpu() {
        let Some(fixture) = Fixture::new() else {
            return;
        };
        let mut frame = fixture.frame(BLACK, &[]);
        let pixels = fixture.draw(
            &mut frame,
            &[Quad::solid([1.0, 0.0, 0.0], 0.0, SIDE).call()],
        );
        fixture.assert_no_errors();
        assert!(pixel(&pixels, MIDDLE, MIDDLE).iter().all(|&c| c <= 2));
    }

    // An atlas whose texels do not fill it draws blank, and the atlas after it
    // keeps its index.
    #[test]
    fn a_short_atlas_draws_blank_and_keeps_the_next_at_its_index_on_gpu() {
        let Some(fixture) = Fixture::new() else {
            return;
        };
        let atlases = [(2, 2, vec![255; 3]), (1, 1, vec![0, 0, 255, 255])];
        let mut frame = fixture.frame(BLACK, &atlases);
        let calls = [
            Quad::sprite(0, 0.0, SIDE / 2.0).call(),
            Quad::sprite(1, SIDE / 2.0, SIDE).call(),
        ];
        let pixels = fixture.draw(&mut frame, &calls);
        fixture.assert_no_errors();
        assert!(pixel(&pixels, LEFT, MIDDLE).iter().all(|&c| c <= 2));
        assert_eq!(pixel(&pixels, RIGHT, MIDDLE), BLUE);
    }

    // A frame whose geometry outgrows the buffer the last one used draws all
    // of it, each call from its own range: a call scrolled out of its band is
    // skipped, and the distinct call after the many red ones still lands.
    #[test]
    fn a_frame_outgrowing_the_geometry_buffer_draws_each_call_from_its_range_on_gpu() {
        let Some(fixture) = Fixture::new() else {
            return;
        };
        let mut frame = fixture.frame(BLACK, &[(1, 1, vec![255; 4])]);
        fixture.draw(
            &mut frame,
            &[Quad::solid([0.0, 1.0, 0.0], 0.0, SIDE).call()],
        );

        let scrolled_out = Quad {
            clip: Some([SIDE * 4.0, 0.0, 8.0, 8.0]),
            ..Quad::solid([0.0, 1.0, 0.0], 0.0, SIDE)
        };
        let mut calls = vec![scrolled_out.call()];
        // Far past the buffer's starting size.
        calls.extend((0..1000).map(|_| Quad::solid([1.0, 0.0, 0.0], 0.0, SIDE).call()));
        calls.push(Quad::solid([0.0, 0.0, 1.0], SIDE / 2.0, SIDE).call());
        let pixels = fixture.draw(&mut frame, &calls);
        fixture.assert_no_errors();
        assert_eq!(pixel(&pixels, LEFT, MIDDLE), RED);
        assert_eq!(pixel(&pixels, RIGHT, MIDDLE), BLUE);
    }
}
