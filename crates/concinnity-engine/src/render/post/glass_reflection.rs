//! The reduced glass reflection's accumulation over frames, written once for
//! every backend.
//!
//! At a reduced trace resolution a pre-pass draws the traced glass into two
//! layers, the nearest surface and the one behind it, each texel tracing one
//! pixel of its block that moves from frame to frame. Glass leaves nothing in
//! the G-buffer and marks itself reactive, so neither the opaque reflection's
//! denoiser nor the temporal resolve averages those pixels. Each layer keeps a
//! history of its own instead: last frame's, reprojected by where the reflected
//! point appears behind the glass and how the glass's own motion moved it, kept
//! where it lay as far from the camera, clamped to this frame's neighborhood and
//! blended with this frame's trace, which takes more the farther it moved.
//! The glass draws upsample the accumulation, and the second layer peels behind
//! the first one's, which carries this frame's distances.

use alloc::vec::Vec;

use crate::gfx::render_types::ReflectionDenoiseParams;
use crate::render::backend::error::RenderResult;
use crate::render::render_graph::PixelFormat;

use super::device::{
    PostBlend, PostDraw, PostExtent, PostLoadOp, PostPassDevice, PostTargetState, PostTiming,
};
use super::history::EncodedRing;
use super::program::PostProgram;
use super::reflection_denoise::{linear, slot, trace_desc};

/// How many surfaces deep the pre-pass keeps the glass reflection.
pub const GLASS_LAYERS: usize = 2;

const LABEL: &str = "glass_reflection_history";

/// What the accumulation reads of one layer this frame beyond its history.
pub struct GlassLayerInputs<'t, D: PostPassDevice + ?Sized + 't> {
    /// The traced reflection (`.rgb`) and the glass's distance from the camera
    /// (`.a`), zero where no glass drew.
    pub reflection: D::TextureRef<'t>,
    /// How far behind the glass each texel's reflection appears (`.r`), and how
    /// far it moved in the world with the glass's own motion (`.gba`).
    pub hits: D::TextureRef<'t>,
    /// This frame's constants (see [`super::reflection_denoise::denoise_params`]).
    pub params: &'t ReflectionDenoiseParams,
}

/// Build the accumulation's pipeline.
///
/// # Errors
///
/// Returns an error if the pipeline fails to build.
pub fn build_pipeline<D: PostPassDevice>(device: &D) -> RenderResult<D::Pipeline> {
    device.create_pipeline(
        PostProgram::ReflectionGlass,
        PixelFormat::Rgba16Float,
        PostBlend::Replace,
    )
}

/// Both layers' accumulations, a pair per ring slot at the trace resolution.
pub struct GlassHistory<Target> {
    slots: Vec<[Target; GLASS_LAYERS]>,
    ring: EncodedRing,
}

impl<Target> GlassHistory<Target> {
    /// Create the accumulations for a render resolution of `extent` and a trace
    /// divided by `trace_scale`, holding no history.
    ///
    /// # Errors
    ///
    /// Returns an error if a target cannot be created.
    pub fn new<D>(device: &D, trace_scale: u32, extent: PostExtent) -> RenderResult<Self>
    where
        D: PostPassDevice<Target = Target>,
    {
        let ring = EncodedRing::ping_pong();
        let desc = trace_desc(trace_scale);
        let layer = || device.create_target(LABEL, &desc, extent);
        let slots = (0..ring.slots())
            .map(|_| Ok([layer()?, layer()?]))
            .collect::<RenderResult<_>>()?;
        Ok(Self { slots, ring })
    }

    /// Both layers of every ring slot, in slot order.
    pub fn slots(&self) -> &[[Target; GLASS_LAYERS]] {
        &self.slots
    }

    /// The ring slot this frame writes and its glass draws read.
    pub fn write_slot(&self) -> usize {
        self.ring.write()
    }

    /// The accumulations this frame writes.
    ///
    /// # Errors
    ///
    /// Returns an error if the ring slot is missing.
    pub fn current(&self) -> RenderResult<&[Target; GLASS_LAYERS]> {
        slot(&self.slots, self.ring.write(), LABEL)
    }

    /// Step to the next frame: what this frame wrote becomes next frame's
    /// history. A frame that drew no reduced glass forgets it.
    pub fn advance(&mut self) {
        self.ring.advance();
    }

    /// Forget the accumulations, so the next frame starts over.
    pub fn reset_history(&mut self) {
        self.ring.invalidate();
    }

    /// Accumulate `layer`, once its pre-pass has drawn and before the next
    /// layer peels behind it.
    ///
    /// # Errors
    ///
    /// Returns an error if a ring slot or the layer is missing, or the device
    /// fails to encode the draw.
    pub fn encode<'t, D>(
        &'t self,
        device: &D,
        rec: &D::Recorder,
        pipeline: &D::Pipeline,
        layer: usize,
        inputs: &GlassLayerInputs<'t, D>,
    ) -> RenderResult<()>
    where
        D: PostPassDevice<Target = Target> + 't,
    {
        let output = slot(self.current()?, layer, LABEL)?;
        let last = slot(&self.slots, self.ring.history(), LABEL)?;
        let history = slot(last, layer, LABEL)?;
        let params = ReflectionDenoiseParams {
            history_valid: f32::from(self.ring.valid()),
            ..*inputs.params
        };
        device.encode(
            rec,
            &PostDraw {
                target: device.target_attachment(output),
                state: PostTargetState::Pass,
                load: PostLoadOp::DontCare,
                timing: PostTiming::None,
                pipeline,
                binds: &[
                    linear::<D>(inputs.reflection),
                    linear::<D>(inputs.hits),
                    linear::<D>(device.target_ref(history)),
                ],
                constants: bytemuck::bytes_of(&params),
                label: "glass reflection temporal",
            },
        )?;
        self.ring.mark_encoded();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::post::mock::{MockDevice, MockDraw, MockTexture};

    const EXTENT: PostExtent = PostExtent {
        width: 1280,
        height: 720,
    };
    const REFLECTION: MockTexture = MockTexture::External(0);
    const HITS: MockTexture = MockTexture::External(1);

    // Encode both layers and return their draws.
    fn encode(device: &MockDevice, history: &GlassHistory<usize>) -> Vec<MockDraw> {
        let pipeline = build_pipeline(device).expect("pipeline");
        let params = ReflectionDenoiseParams {
            trace_divisor: 2.0,
            ..ReflectionDenoiseParams::default()
        };
        let inputs = GlassLayerInputs {
            reflection: REFLECTION,
            hits: HITS,
            params: &params,
        };
        device.draws.borrow_mut().clear();
        for layer in 0..GLASS_LAYERS {
            history
                .encode(device, &(), &pipeline, layer, &inputs)
                .expect("encodes");
        }
        device.draws.borrow().clone()
    }

    fn params(draw: &MockDraw) -> ReflectionDenoiseParams {
        bytemuck::pod_read_unaligned(&draw.constants)
    }

    #[test]
    fn every_slot_holds_both_layers_at_the_trace_resolution() {
        let device = MockDevice::new();
        let history = GlassHistory::new(&device, 4, EXTENT).expect("history");
        assert_eq!(history.slots(), [[0, 1], [2, 3]]);
        for t in device.targets.borrow().iter() {
            assert_eq!((t.extent.width, t.extent.height), (320, 180));
        }
    }

    #[test]
    fn each_layer_accumulates_over_its_own_history() {
        let device = MockDevice::new();
        let mut history = GlassHistory::new(&device, 2, EXTENT).expect("history");
        for (write, read) in [([0, 1], [2, 3]), ([2, 3], [0, 1]), ([0, 1], [2, 3])] {
            assert_eq!(history.current().expect("slot"), &write);
            let draws = encode(&device, &history);
            assert_eq!(draws.len(), GLASS_LAYERS);
            for (layer, draw) in draws.iter().enumerate() {
                assert_eq!(draw.program, PostProgram::ReflectionGlass);
                assert_eq!(draw.target, MockTexture::Target(write[layer]));
                assert_eq!(draw.state, PostTargetState::Pass);
                let binds: Vec<_> = draw.binds.iter().map(|(t, _)| *t).collect();
                assert_eq!(binds, [REFLECTION, HITS, MockTexture::Target(read[layer])]);
                assert_eq!(params(draw).trace_divisor, 2.0);
            }
            history.advance();
        }
    }

    #[test]
    fn the_history_counts_only_after_a_frame_that_wrote_it() {
        let device = MockDevice::new();
        let mut history = GlassHistory::new(&device, 2, EXTENT).expect("history");
        let valid = |history: &GlassHistory<usize>| -> Vec<f32> {
            let draws = encode(&device, history);
            draws.iter().map(|d| params(d).history_valid).collect()
        };
        assert_eq!(valid(&history), [0.0; 2]);
        history.advance();
        assert_eq!(valid(&history), [1.0; 2]);
        history.reset_history();
        assert_eq!(valid(&history), [0.0; 2]);
        history.advance();
        // A frame without reduced glass.
        history.advance();
        assert_eq!(valid(&history), [0.0; 2]);
    }

    #[test]
    fn a_layer_past_the_last_is_an_error() {
        let device = MockDevice::new();
        let history = GlassHistory::new(&device, 2, EXTENT).expect("history");
        let pipeline = build_pipeline(&device).expect("pipeline");
        let inputs = GlassLayerInputs {
            reflection: REFLECTION,
            hits: HITS,
            params: &ReflectionDenoiseParams::default(),
        };
        assert!(
            history
                .encode(&device, &(), &pipeline, GLASS_LAYERS, &inputs)
                .is_err()
        );
    }

    #[test]
    fn a_target_that_cannot_be_created_is_an_error() {
        let device = MockDevice::new();
        device.fail_creates_after(3);
        assert!(GlassHistory::new(&device, 2, EXTENT).is_err());
    }
}
