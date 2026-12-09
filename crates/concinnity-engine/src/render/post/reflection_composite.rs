//! The reflection composite, written once for every backend.
//!
//! A reflection resolve (screen-space or ray-traced) writes reflected radiance
//! and a composite weight; this pass adds it to the scene, which the main pass
//! drew without the environment's reflection it handed over, in two draws:
//!
//! 1. the blur, at a reduced resolution: the reflection weight-averaged over a
//!    cone that widens with surface roughness, the expensive part, run at a
//!    fraction of the pixels;
//! 2. the composite, at full resolution: the sharp reflection lerped against
//!    the upsampled blur by roughness, then added to the scene into the
//!    pass's output, which the rest of the post stack reads as the scene.
//!
//! Behind the ray-traced resolve, the denoiser (see
//! [`super::reflection_denoise`]) first accumulates the reflection over frames,
//! and both draws read that accumulation in its place.
//!
//! The pass does not own the reflection it reads. Either resolve writes one,
//! and which one feeds the composite can change from frame to frame.

use crate::render::backend::error::RenderResult;
use crate::render::render_graph::{
    ClearValue, GpuSpan, PixelFormat, TextureDesc, TextureSize, TextureUsage,
};

use super::device::{
    PostBind, PostBlend, PostDraw, PostExtent, PostLoadOp, PostPassDevice, PostSampler,
    PostTargetState, PostTiming,
};
use super::program::PostProgram;
use super::reflection_denoise::{self, DenoiseInputs, DenoisePipelines, ReflectionDenoiser};
use crate::gfx::render_types::{ReflectionDenoiseParams, ReflectionEnvParams};

/// The per-frame inputs both draws read.
pub struct ReflectionCompositeInputs<'t, D: PostPassDevice + ?Sized> {
    /// The resolve's output: reflected radiance in `.rgb`, composite weight in
    /// `.a`.
    pub reflection: D::TextureRef<'t>,
    /// The scene the reflection is blended over.
    pub scene: D::TextureRef<'t>,
    /// The G-buffer's view normal (`.rgb`) and linear depth (`.a`).
    pub normal_depth: D::TextureRef<'t>,
    /// The G-buffer's surface roughness.
    pub roughness: D::TextureRef<'t>,
    /// The environment prefilter cube the uncovered part of a pixel's
    /// reflection reads, behind the probes.
    pub prefilter: D::TextureRef<'t>,
    /// This frame's environment constants.
    pub env: &'t ReflectionEnvParams,
    /// What the denoiser reads beyond these, behind the ray-traced resolve.
    pub denoise: Option<DenoiseFrame<'t, D>>,
}

/// What the ray-traced resolve hands the denoiser this frame.
pub struct DenoiseFrame<'t, D: PostPassDevice + ?Sized + 't> {
    /// The trace's hits: the reflected surface's distance (`.r`) and how the
    /// texel's look past the authored reach went (`.g`).
    pub hits: D::TextureRef<'t>,
    /// The motion vectors.
    pub velocity: D::TextureRef<'t>,
    /// This frame's constants.
    pub params: &'t ReflectionDenoiseParams,
}

/// An HDR color target at the render resolution divided by `scale` on each
/// axis, rendered to and sampled.
///
/// `scale` is a small power of two, so its reciprocal is exact and the graph's
/// fractional resolve floors to the same size integer division does.
fn shape(scale: u32, usage: TextureUsage) -> TextureDesc {
    let size = TextureSize::DrawableScaled(1.0 / scale.max(1) as f32);
    TextureDesc {
        width: size,
        height: size,
        depth: 1,
        format: PixelFormat::Rgba16Float,
        sample_count: 1,
        array_layers: 1,
        mip_levels: 1,
        usage: TextureUsage::RENDER_TARGET
            .union(TextureUsage::SHADER_READ)
            .union(usage),
        clear: ClearValue::Color([0.0, 0.0, 0.0, 0.0]),
    }
}

/// The output's shape: the scene with reflections, at the render resolution.
/// A copy source as well, for the transparent pass's refraction snapshot of
/// the scene it draws over.
pub fn output_desc() -> TextureDesc {
    shape(1, TextureUsage::TRANSFER_SRC)
}

/// The blur's shape: the render resolution divided by `blur_scale`.
fn blur_desc(blur_scale: u32) -> TextureDesc {
    shape(blur_scale, TextureUsage(0))
}

/// The pipelines, built together. What shader hot reload rebuilds and hands
/// to [`ReflectionCompositePass::swap_pipelines`].
pub struct ReflectionCompositePipelines<Pipeline> {
    /// The roughness blur.
    pub blur: Pipeline,
    /// The composite over the scene.
    pub composite: Pipeline,
    /// The denoiser's draws.
    pub denoise: DenoisePipelines<Pipeline>,
}

/// Build every pipeline on its own, without touching the targets.
///
/// # Errors
///
/// Returns an error if a pipeline fails to build.
pub fn build_pipelines<D: PostPassDevice>(
    device: &D,
) -> RenderResult<ReflectionCompositePipelines<D::Pipeline>> {
    let format = PixelFormat::Rgba16Float;
    Ok(ReflectionCompositePipelines {
        blur: device.create_pipeline(PostProgram::ReflectionBlur, format, PostBlend::Replace)?,
        composite: device.create_pipeline(
            PostProgram::ReflectionComposite,
            format,
            PostBlend::Replace,
        )?,
        denoise: reflection_denoise::build_pipelines(device)?,
    })
}

// The graph labels the targets carry into a backend's own debug naming.
const OUTPUT_LABEL: &str = "reflection_output";
const BLUR_LABEL: &str = "reflection_blur";

/// The blur and composite pipelines, the two targets they write, and the
/// denoiser while a ray-traced resolve feeds the pass.
///
/// Parameterized by the two resource types rather than by the device, for the
/// same reason as the temporal resolve: a backend's device value borrows, and
/// the pass is stored on its context.
pub struct ReflectionCompositePass<Pipeline, Target> {
    pipelines: ReflectionCompositePipelines<Pipeline>,
    output: Target,
    blur: Target,
    blur_scale: u32,
    denoiser: Option<ReflectionDenoiser<Target>>,
}

impl<Pipeline, Target> ReflectionCompositePass<Pipeline, Target> {
    /// Build both pipelines and both targets for a render resolution of
    /// `extent`, with the blur divided by `blur_scale`.
    ///
    /// # Errors
    ///
    /// Returns an error if a pipeline or target cannot be created.
    pub fn new<D>(device: &D, blur_scale: u32, extent: PostExtent) -> RenderResult<Self>
    where
        D: PostPassDevice<Pipeline = Pipeline, Target = Target>,
    {
        let blur_scale = blur_scale.max(1);
        Ok(Self {
            pipelines: build_pipelines(device)?,
            output: device.create_target(OUTPUT_LABEL, &output_desc(), extent)?,
            blur: device.create_target(BLUR_LABEL, &blur_desc(blur_scale), extent)?,
            blur_scale,
            denoiser: None,
        })
    }

    /// The scene with reflections composited in, which the rest of the post
    /// stack reads in place of the resolved scene.
    pub fn output(&self) -> &Target {
        &self.output
    }

    /// The per-axis divisor the blur is sized by.
    pub fn blur_scale(&self) -> u32 {
        self.blur_scale
    }

    /// Recreate both targets for a new render resolution, keeping the old pair
    /// if either fails. The caller has already idled the device.
    ///
    /// # Errors
    ///
    /// Returns an error if either target cannot be created.
    pub fn resize<D>(&mut self, device: &D, extent: PostExtent) -> RenderResult<()>
    where
        D: PostPassDevice<Pipeline = Pipeline, Target = Target>,
    {
        let output = device.create_target(OUTPUT_LABEL, &output_desc(), extent)?;
        let blur = device.create_target(BLUR_LABEL, &blur_desc(self.blur_scale), extent)?;
        if let Some(denoiser) = self.denoiser.as_mut() {
            denoiser.resize(device, extent)?;
        }
        self.output = output;
        self.blur = blur;
        Ok(())
    }

    /// Bring the denoiser in line with the ray-traced resolve: present with
    /// its targets at the render resolution of `extent` divided by
    /// `trace_scale` while one feeds the pass, absent otherwise. Returns the
    /// denoiser it replaced or dropped, so the caller can hold its targets
    /// until no frame in flight samples them.
    ///
    /// # Errors
    ///
    /// Returns an error if a target cannot be created; the old denoiser stays.
    pub fn set_denoise<D>(
        &mut self,
        device: &D,
        trace_scale: Option<u32>,
        extent: PostExtent,
    ) -> RenderResult<Option<ReflectionDenoiser<Target>>>
    where
        D: PostPassDevice<Pipeline = Pipeline, Target = Target>,
    {
        let Some(scale) = trace_scale else {
            return Ok(self.denoiser.take());
        };
        if self
            .denoiser
            .as_ref()
            .is_some_and(|d| d.trace_scale() == scale.max(1))
        {
            return Ok(None);
        }
        let fresh = ReflectionDenoiser::new(device, scale, extent)?;
        Ok(self.denoiser.replace(fresh))
    }

    /// Whether the denoiser is built, so a ray-traced resolve's frame
    /// accumulates.
    pub fn denoises(&self) -> bool {
        self.denoiser.is_some()
    }

    /// Step the denoiser's accumulation to the next frame.
    pub fn advance(&mut self) {
        if let Some(denoiser) = self.denoiser.as_mut() {
            denoiser.advance();
        }
    }

    /// Forget the denoiser's accumulation.
    pub fn reset_history(&mut self) {
        if let Some(denoiser) = self.denoiser.as_mut() {
            denoiser.reset_history();
        }
    }

    /// Whether `blur_scale` sizes the blur differently from the live one.
    pub fn blur_scale_differs(&self, blur_scale: u32) -> bool {
        blur_scale.max(1) != self.blur_scale
    }

    /// Recreate the blur at a new divisor for a render resolution of `extent`,
    /// keeping the old blur if creation fails. Returns the replaced blur when it
    /// was recreated, which is only when [`Self::blur_scale_differs`], so the
    /// caller can hold it until no frame in flight samples it.
    ///
    /// # Errors
    ///
    /// Returns an error if the new blur target cannot be created.
    pub fn set_blur_scale<D>(
        &mut self,
        device: &D,
        blur_scale: u32,
        extent: PostExtent,
    ) -> RenderResult<Option<Target>>
    where
        D: PostPassDevice<Pipeline = Pipeline, Target = Target>,
    {
        if !self.blur_scale_differs(blur_scale) {
            return Ok(None);
        }
        let blur_scale = blur_scale.max(1);
        let blur = device.create_target(BLUR_LABEL, &blur_desc(blur_scale), extent)?;
        self.blur_scale = blur_scale;
        Ok(Some(core::mem::replace(&mut self.blur, blur)))
    }

    /// Swap in freshly built pipelines. Driven by shader hot reload; the caller
    /// has already idled the device.
    pub fn swap_pipelines(&mut self, pipelines: ReflectionCompositePipelines<Pipeline>) {
        self.pipelines = pipelines;
    }

    /// Encode the denoiser when it runs, then the blur, then the composite into
    /// [`Self::output`].
    ///
    /// # Errors
    ///
    /// Returns an error if the device fails to encode a draw.
    pub fn encode<'t, D>(
        &'t self,
        device: &D,
        rec: &D::Recorder,
        inputs: &ReflectionCompositeInputs<'t, D>,
    ) -> RenderResult<()>
    where
        D: PostPassDevice<Pipeline = Pipeline, Target = Target> + 't,
    {
        let first = PostTiming::First(GpuSpan::ReflectionComposite.timing());
        let (reflection, blur_timing) = match (&self.denoiser, &inputs.denoise) {
            (Some(denoiser), Some(frame)) => {
                let accumulated = denoiser.encode(
                    device,
                    rec,
                    &self.pipelines.denoise,
                    &DenoiseInputs {
                        reflection: inputs.reflection,
                        hits: frame.hits,
                        normal_depth: inputs.normal_depth,
                        roughness: inputs.roughness,
                        velocity: frame.velocity,
                        params: frame.params,
                    },
                    first,
                )?;
                (accumulated, PostTiming::None)
            }
            _ => (inputs.reflection, first),
        };
        device.encode(
            rec,
            &PostDraw {
                target: device.target_attachment(&self.blur),
                // Only the composite reads the blur, so the graph does not
                // declare it.
                state: PostTargetState::Pass,
                load: PostLoadOp::DontCare,
                timing: blur_timing,
                pipeline: &self.pipelines.blur,
                binds: &[linear::<D>(reflection), linear::<D>(inputs.roughness)],
                constants: &[],
                label: "reflection blur",
            },
        )?;
        let binds = [
            linear::<D>(reflection),
            linear::<D>(inputs.scene),
            linear::<D>(inputs.normal_depth),
            linear::<D>(inputs.roughness),
            linear::<D>(device.target_ref(&self.blur)),
            PostBind {
                texture: inputs.prefilter,
                sampler: PostSampler::LinearCube,
            },
        ];
        device.encode(
            rec,
            &PostDraw {
                target: device.target_attachment(&self.output),
                // The output is the graph's scene for the passes after it,
                // which this node writes.
                state: PostTargetState::Graph,
                load: PostLoadOp::DontCare,
                timing: PostTiming::Last(GpuSpan::ReflectionComposite.timing()),
                pipeline: &self.pipelines.composite,
                binds: &binds,
                constants: bytemuck::bytes_of(inputs.env),
                label: "reflection composite",
            },
        )
    }
}

fn linear<'t, D: PostPassDevice + ?Sized + 't>(texture: D::TextureRef<'t>) -> PostBind<'t, D> {
    PostBind {
        texture,
        sampler: PostSampler::LinearClamp,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::post::device::resolve_extent;
    use crate::render::post::mock::{MockDevice, MockDraw, MockPipeline, MockTexture};
    use alloc::vec::Vec;

    const EXTENT: PostExtent = PostExtent {
        width: 1280,
        height: 720,
    };

    // Target indices in the order `new` creates them.
    const OUTPUT: usize = 0;
    const BLUR: usize = 1;

    const REFLECTION: MockTexture = MockTexture::External(1);
    const SCENE: MockTexture = MockTexture::External(2);
    const NORMAL_DEPTH: MockTexture = MockTexture::External(3);
    const ROUGHNESS: MockTexture = MockTexture::External(4);

    const HITS: MockTexture = MockTexture::External(5);
    const VELOCITY: MockTexture = MockTexture::External(6);
    const PREFILTER: MockTexture = MockTexture::External(7);
    const ENV: ReflectionEnvParams = ReflectionEnvParams {
        intensity: 1.0,
        tan_half_fov_y: 0.6,
        aspect: 1.5,
        prefilter_mip_count: 6.0,
        pre_exposure: 1.0,
        _pad: 0.0,
        trace_offset: [0.0; 2],
        inv_view: [[0.0; 4]; 4],
        sky_rot: [[0.0; 4]; 3],
        scope: crate::gfx::render_types::ReflectionScopeGpu::FULL,
    };

    fn encode_frame(
        device: &MockDevice,
        pass: &ReflectionCompositePass<MockPipeline, usize>,
    ) -> Vec<MockDraw> {
        encode_with(device, pass, None)
    }

    fn encode_denoised(
        device: &MockDevice,
        pass: &ReflectionCompositePass<MockPipeline, usize>,
    ) -> Vec<MockDraw> {
        let params = ReflectionDenoiseParams {
            history_scale: 1.0,
            ..ReflectionDenoiseParams::default()
        };
        encode_with(
            device,
            pass,
            Some(DenoiseFrame {
                hits: HITS,
                velocity: VELOCITY,
                params: &params,
            }),
        )
    }

    fn encode_with<'t>(
        device: &MockDevice,
        pass: &'t ReflectionCompositePass<MockPipeline, usize>,
        denoise: Option<DenoiseFrame<'t, MockDevice>>,
    ) -> Vec<MockDraw> {
        device.draws.borrow_mut().clear();
        pass.encode(
            device,
            &(),
            &ReflectionCompositeInputs {
                reflection: REFLECTION,
                scene: SCENE,
                normal_depth: NORMAL_DEPTH,
                roughness: ROUGHNESS,
                prefilter: PREFILTER,
                env: &ENV,
                denoise,
            },
        )
        .expect("encode");
        device.draws.borrow().clone()
    }

    // The history-valid flag a denoiser draw's constants carry.
    fn history_valid(draw: &MockDraw) -> f32 {
        let params: ReflectionDenoiseParams = bytemuck::pod_read_unaligned(&draw.constants);
        params.history_valid
    }

    fn sources(draw: &MockDraw) -> Vec<MockTexture> {
        draw.binds.iter().map(|b| b.0).collect()
    }

    #[test]
    fn the_output_is_full_resolution_and_the_blur_is_divided() {
        let device = MockDevice::new();
        ReflectionCompositePass::new(&device, 4, EXTENT).expect("pass");
        let targets = device.targets.borrow();
        assert_eq!(targets.len(), 2);
        assert_eq!(targets[OUTPUT].extent, EXTENT);
        assert_eq!(
            targets[BLUR].extent,
            PostExtent {
                width: 320,
                height: 180
            }
        );
        assert!(output_desc().usage.contains(TextureUsage::TRANSFER_SRC));
        assert!(output_desc().usage.contains(TextureUsage::SHADER_READ));
        assert!(!blur_desc(2).usage.contains(TextureUsage::TRANSFER_SRC));
    }

    #[test]
    fn the_blur_resolution_is_what_integer_division_gives() {
        // The scales an author can pick, against sizes that do not divide.
        for scale in [1, 2, 4] {
            for (w, h) in [(1280, 720), (1921, 1081), (3, 1), (2560, 1439), (1, 1)] {
                let e = resolve_extent(
                    &blur_desc(scale),
                    PostExtent {
                        width: w,
                        height: h,
                    },
                );
                assert_eq!(
                    (e.width, e.height),
                    ((w / scale).max(1), (h / scale).max(1)),
                    "{w}x{h} at 1/{scale}"
                );
            }
        }
    }

    #[test]
    fn a_frame_blurs_then_composites_in_the_shaders_slot_order() {
        let device = MockDevice::new();
        let pass = ReflectionCompositePass::new(&device, 2, EXTENT).expect("pass");
        let draws = encode_frame(&device, &pass);
        assert_eq!(draws.len(), 2);
        let (blur, composite) = (&draws[0], &draws[1]);
        assert_eq!(blur.program, PostProgram::ReflectionBlur);
        assert_eq!(blur.target, MockTexture::Target(BLUR));
        assert_eq!(sources(blur), [REFLECTION, ROUGHNESS]);
        assert_eq!(composite.program, PostProgram::ReflectionComposite);
        assert_eq!(composite.target, MockTexture::Target(OUTPUT));
        assert_eq!(
            sources(composite),
            [
                REFLECTION,
                SCENE,
                NORMAL_DEPTH,
                ROUGHNESS,
                MockTexture::Target(BLUR),
                PREFILTER
            ]
        );
        assert!(blur.constants.is_empty());
        assert_eq!(composite.constants, bytemuck::bytes_of(&ENV));
        for d in &draws {
            assert_eq!(d.load, PostLoadOp::DontCare);
        }
        assert!(blur.binds.iter().all(|b| b.1 == PostSampler::LinearClamp));
        let (cube, screen) = composite.binds.split_last().expect("binds");
        assert!(screen.iter().all(|b| b.1 == PostSampler::LinearClamp));
        assert_eq!(cube.1, PostSampler::LinearCube);
    }

    #[test]
    fn only_the_output_is_the_graphs() {
        let device = MockDevice::new();
        let pass = ReflectionCompositePass::new(&device, 2, EXTENT).expect("pass");
        let draws = encode_frame(&device, &pass);
        assert_eq!(draws[0].state, PostTargetState::Pass);
        assert_eq!(draws[1].state, PostTargetState::Graph);
        let p = build_pipelines(&device).expect("pipelines");
        for pipeline in [p.blur, p.composite, p.denoise.surface, p.denoise.temporal] {
            assert_eq!(pipeline.blend, PostBlend::Replace);
            assert_eq!(pipeline.format, PixelFormat::Rgba16Float);
        }
    }

    #[test]
    fn the_timing_span_covers_both_draws() {
        let device = MockDevice::new();
        let pass = ReflectionCompositePass::new(&device, 2, EXTENT).expect("pass");
        let draws = encode_frame(&device, &pass);
        assert_eq!(
            draws[0].timing,
            PostTiming::First(GpuSpan::ReflectionComposite.timing())
        );
        assert_eq!(
            draws[1].timing,
            PostTiming::Last(GpuSpan::ReflectionComposite.timing())
        );
    }

    #[test]
    fn a_resize_keeps_the_blur_scale() {
        let device = MockDevice::new();
        let mut pass = ReflectionCompositePass::new(&device, 4, EXTENT).expect("pass");
        pass.resize(
            &device,
            PostExtent {
                width: 2560,
                height: 1440,
            },
        )
        .expect("resize");
        assert_eq!(pass.blur_scale(), 4);
        let targets = device.targets.borrow();
        assert_eq!(targets.len(), 4);
        assert_eq!(
            targets[3].extent,
            PostExtent {
                width: 640,
                height: 360
            }
        );
        // The pass reads the targets it created last.
        drop(targets);
        let draws = encode_frame(&device, &pass);
        assert_eq!(draws[1].target, MockTexture::Target(2));
        assert_eq!(sources(&draws[1])[4], MockTexture::Target(3));
    }

    #[test]
    fn a_failed_resize_keeps_both_old_targets() {
        let device = MockDevice::new();
        let mut pass = ReflectionCompositePass::new(&device, 4, EXTENT).expect("pass");
        device.fail_creates_after(1);
        let resized = PostExtent {
            width: 2560,
            height: 1440,
        };
        assert!(pass.resize(&device, resized).is_err());
        let draws = encode_frame(&device, &pass);
        assert_eq!(draws[0].target, MockTexture::Target(BLUR));
        assert_eq!(draws[1].target, MockTexture::Target(OUTPUT));
        assert_eq!(sources(&draws[1])[4], MockTexture::Target(BLUR));
        let targets = device.targets.borrow();
        assert_eq!(targets[OUTPUT].extent, EXTENT);
        assert_eq!(targets[BLUR].extent.width, EXTENT.width / 4);
    }

    #[test]
    fn a_new_blur_scale_recreates_only_the_blur() {
        let device = MockDevice::new();
        let mut pass = ReflectionCompositePass::new(&device, 2, EXTENT).expect("pass");
        assert!(pass.blur_scale_differs(4));
        assert!(
            pass.set_blur_scale(&device, 4, EXTENT)
                .expect("rescale")
                .is_some()
        );
        assert_eq!(pass.blur_scale(), 4);
        let targets = device.targets.borrow();
        assert_eq!(targets.len(), 3);
        assert_eq!(targets[2].label, BLUR_LABEL);
        assert_eq!(
            targets[2].extent,
            PostExtent {
                width: 320,
                height: 180
            }
        );
        drop(targets);
        let draws = encode_frame(&device, &pass);
        assert_eq!(draws[0].target, MockTexture::Target(2));
        assert_eq!(draws[1].target, MockTexture::Target(OUTPUT));
        assert_eq!(sources(&draws[1])[4], MockTexture::Target(2));
    }

    #[test]
    fn the_live_blur_scale_is_a_no_op() {
        let device = MockDevice::new();
        let mut pass = ReflectionCompositePass::new(&device, 2, EXTENT).expect("pass");
        assert!(!pass.blur_scale_differs(2));
        assert!(
            pass.set_blur_scale(&device, 2, EXTENT)
                .expect("rescale")
                .is_none()
        );
        assert_eq!(device.targets.borrow().len(), 2);
    }

    #[test]
    fn a_zero_blur_scale_matches_a_live_full_resolution_blur() {
        let device = MockDevice::new();
        let mut pass = ReflectionCompositePass::new(&device, 1, EXTENT).expect("pass");
        assert!(!pass.blur_scale_differs(0));
        assert!(
            pass.set_blur_scale(&device, 0, EXTENT)
                .expect("rescale")
                .is_none()
        );
        assert!(
            pass.set_blur_scale(&device, 2, EXTENT)
                .expect("rescale")
                .is_some()
        );
        assert!(
            pass.set_blur_scale(&device, 0, EXTENT)
                .expect("rescale")
                .is_some()
        );
        assert_eq!(pass.blur_scale(), 1);
        assert_eq!(
            device.targets.borrow().last().map(|t| t.extent),
            Some(EXTENT)
        );
    }

    #[test]
    fn a_failed_rescale_keeps_the_old_blur_and_scale() {
        let device = MockDevice::new();
        let mut pass = ReflectionCompositePass::new(&device, 2, EXTENT).expect("pass");
        device.fail_creates_after(0);
        assert!(pass.set_blur_scale(&device, 4, EXTENT).is_err());
        assert_eq!(pass.blur_scale(), 2);
        assert!(pass.blur_scale_differs(4));
        let draws = encode_frame(&device, &pass);
        assert_eq!(draws[0].target, MockTexture::Target(BLUR));
        assert_eq!(sources(&draws[1])[4], MockTexture::Target(BLUR));
    }

    #[test]
    fn a_resize_after_a_rescale_keeps_the_new_scale() {
        let device = MockDevice::new();
        let mut pass = ReflectionCompositePass::new(&device, 2, EXTENT).expect("pass");
        pass.set_blur_scale(&device, 4, EXTENT).expect("rescale");
        let resized = PostExtent {
            width: 2560,
            height: 1440,
        };
        pass.resize(&device, resized).expect("resize");
        let targets = device.targets.borrow();
        assert_eq!(
            targets.last().map(|t| t.extent),
            Some(PostExtent {
                width: 640,
                height: 360
            })
        );
    }

    #[test]
    fn a_zero_blur_scale_is_full_resolution() {
        let device = MockDevice::new();
        let pass = ReflectionCompositePass::new(&device, 0, EXTENT).expect("pass");
        assert_eq!(pass.blur_scale(), 1);
        assert_eq!(device.targets.borrow()[BLUR].extent, EXTENT);
    }

    // Target indices `set_denoise` creates after `new`'s two, at 1/2: history
    // and surface for slot 0, then for slot 1.
    const HISTORY_0: usize = 2;
    const SURFACE_0: usize = 3;
    const HISTORY_1: usize = 4;
    const SURFACE_1: usize = 5;

    fn denoised_pass(device: &MockDevice) -> ReflectionCompositePass<MockPipeline, usize> {
        let mut pass = ReflectionCompositePass::new(device, 2, EXTENT).expect("pass");
        assert!(
            pass.set_denoise(device, Some(2), EXTENT)
                .expect("denoise")
                .is_none()
        );
        pass
    }

    #[test]
    fn the_denoiser_targets_take_the_trace_resolution() {
        let device = MockDevice::new();
        denoised_pass(&device);
        let targets = device.targets.borrow();
        assert_eq!(targets.len(), 6);
        for t in &targets[HISTORY_0..] {
            assert_eq!(
                t.extent,
                PostExtent {
                    width: 640,
                    height: 360
                }
            );
        }
    }

    #[test]
    fn a_denoised_frame_accumulates_before_it_blurs() {
        let device = MockDevice::new();
        let pass = denoised_pass(&device);
        let draws = encode_denoised(&device, &pass);
        assert_eq!(draws.len(), 4);
        let (surface, temporal, blur, composite) = (&draws[0], &draws[1], &draws[2], &draws[3]);
        assert_eq!(surface.program, PostProgram::ReflectionSurface);
        assert_eq!(surface.target, MockTexture::Target(SURFACE_0));
        assert_eq!(
            sources(surface),
            [NORMAL_DEPTH, VELOCITY, MockTexture::Target(SURFACE_1)]
        );
        assert_eq!(temporal.program, PostProgram::ReflectionTemporal);
        assert_eq!(temporal.target, MockTexture::Target(HISTORY_0));
        assert_eq!(
            sources(temporal),
            [
                REFLECTION,
                HITS,
                NORMAL_DEPTH,
                VELOCITY,
                MockTexture::Target(HISTORY_1),
                MockTexture::Target(SURFACE_1),
                ROUGHNESS,
            ]
        );
        let accumulated = MockTexture::Target(HISTORY_0);
        assert_eq!(sources(blur), [accumulated, ROUGHNESS]);
        assert_eq!(sources(composite)[0], accumulated);
        assert_eq!(
            surface.timing,
            PostTiming::First(GpuSpan::ReflectionComposite.timing())
        );
        assert_eq!(temporal.timing, PostTiming::None);
        assert_eq!(blur.timing, PostTiming::None);
        for d in [surface, temporal] {
            assert_eq!(d.state, PostTargetState::Pass);
            assert_eq!(d.constants.len(), size_of::<ReflectionDenoiseParams>());
        }
    }

    #[test]
    fn the_history_is_valid_once_a_frame_wrote_it() {
        let device = MockDevice::new();
        let mut pass = denoised_pass(&device);
        assert_eq!(history_valid(&encode_denoised(&device, &pass)[1]), 0.0);
        pass.advance();
        let draws = encode_denoised(&device, &pass);
        assert_eq!(history_valid(&draws[1]), 1.0);
        // The slots swap: this frame writes what the last one read.
        assert_eq!(draws[1].target, MockTexture::Target(HISTORY_1));
        assert_eq!(sources(&draws[1])[4], MockTexture::Target(HISTORY_0));
        pass.reset_history();
        assert_eq!(history_valid(&encode_denoised(&device, &pass)[1]), 0.0);
    }

    #[test]
    fn a_frame_that_skipped_the_denoiser_forgets_its_history() {
        let device = MockDevice::new();
        let mut pass = denoised_pass(&device);
        encode_denoised(&device, &pass);
        pass.advance();
        encode_frame(&device, &pass);
        pass.advance();
        assert_eq!(history_valid(&encode_denoised(&device, &pass)[1]), 0.0);
    }

    #[test]
    fn the_pass_says_whether_it_denoises() {
        let device = MockDevice::new();
        assert!(denoised_pass(&device).denoises());
        assert!(
            !ReflectionCompositePass::new(&device, 2, EXTENT)
                .expect("pass")
                .denoises()
        );
    }

    #[test]
    fn the_denoiser_follows_the_trace_scale() {
        let device = MockDevice::new();
        let mut pass = denoised_pass(&device);
        assert!(
            pass.set_denoise(&device, Some(2), EXTENT)
                .expect("same")
                .is_none()
        );
        assert!(
            pass.set_denoise(&device, Some(1), EXTENT)
                .expect("rescale")
                .is_some()
        );
        assert_eq!(
            device.targets.borrow().last().map(|t| t.extent),
            Some(EXTENT)
        );
        assert!(
            pass.set_denoise(&device, None, EXTENT)
                .expect("drop")
                .is_some()
        );
        // Without the denoiser the frame blurs the reflection as it came.
        assert_eq!(encode_denoised(&device, &pass).len(), 2);
    }
}
