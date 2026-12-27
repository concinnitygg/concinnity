//! The static transparent producers (glass panes and water surfaces) as the
//! VK and DX backends hold them: each producer's pipeline set over its records,
//! and the whole-pass pipeline choice the encoder makes from them. `P` is the
//! backend's pipeline handle and `R` its per-record GPU state.

use alloc::vec::Vec;
use core::ops::Range;

use crate::render::backend::error::RenderResult;
use crate::render::environment::water::frame::WaterMotion;
use crate::render::transparent::Producer;
use crate::render::uniforms::wake::WaterWakeGpu;
use crate::render::uniforms::{DaylightBlock, WaterParams};

/// A backend record that accepts a water surface's per-frame params into its
/// frame slot's copy.
pub trait WaterParamsSink {
    /// Overwrite frame slot `frame_idx`'s params copy with `params`.
    fn write_water_params(&self, frame_idx: usize, params: &WaterParams);
}

/// What a frame's record draws are picked by: whether the trace is live, and
/// textured, and the planet sky the view is lit by.
#[derive(Clone, Copy)]
pub struct RecordFrame<'a> {
    /// The trace is live this frame.
    pub rt_live: bool,
    /// The trace shades hits from the bindless texture pool.
    pub textured: bool,
    /// The view's planet sky.
    pub daylight: &'a DaylightBlock,
}

/// One drawable record of a static producer: the backend's geometry and params
/// state plus what the pass decides from.
pub struct TransparentRecord<R> {
    /// The backend's buffers and descriptors for this record.
    pub gpu: R,
    /// Whether the record draws.
    pub visible: bool,
    /// World-space center, the back-to-front sort key.
    pub center: [f32; 3],
    /// The planar reflection slot the record samples, or `None` when it keeps
    /// the probe cube.
    pub planar_slot: Option<usize>,
}

/// The base pipeline and the two ray-traced variants one shape draws with. The
/// RT pair is `Some` only when the device can trace and the compile succeeded.
pub struct ShapePipelines<P> {
    /// The probe / planar pipeline.
    pub base: P,
    /// The flat-tint per-pixel trace.
    pub flat_rt: Option<P>,
    /// The trace that shades hits from the bindless texture pool.
    pub textured_rt: Option<P>,
}

impl<P> ShapePipelines<P> {
    /// The pipeline a frame draws with: the textured trace when `rt_live` and
    /// `textured`, the flat trace when `rt_live` alone, else the base.
    ///
    /// The variants are built against different layouts and the encoder binds
    /// one layout for the whole pass, so falling back across them would draw
    /// under an incompatible layout. The pass is gated on
    /// [`TransparentProducers::traces`] for every live producer first, so a
    /// shape is never asked for a variant it lacks.
    ///
    /// # Panics
    ///
    /// Panics if `rt_live` asks for a variant this producer was not built with.
    pub fn pick(&self, rt_live: bool, textured: bool) -> &P {
        match (rt_live, textured) {
            (true, true) => self
                .textured_rt
                .as_ref()
                .expect("rt_textured_ready gated the frame on every producer's textured pipeline"),
            (true, false) => self
                .flat_rt
                .as_ref()
                .expect("rt_pipelines_ready gated the frame on every producer's flat RT pipeline"),
            _ => &self.base,
        }
    }

    /// Whether this shape built the trace variant `textured` names.
    pub fn traces(&self, textured: bool) -> bool {
        if textured {
            self.textured_rt.is_some()
        } else {
            self.flat_rt.is_some()
        }
    }
}

/// How a producer's ray-traced variants build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceBuild {
    /// Build none.
    Skip,
    /// Build them, falling back to the base path when they fail, as at init.
    Try,
    /// Build them or fail, as a rebuild of variants already live does, so a
    /// reload never changes which variants the pass can pick.
    Require,
}

impl TraceBuild {
    /// How a pass builds its variants at init: `Try` when it `can_trace`, else
    /// `Skip`.
    pub fn at_init(can_trace: bool) -> Self {
        if can_trace { Self::Try } else { Self::Skip }
    }

    /// The build that reproduces what is live: `Require` when the variant was
    /// built, `Skip` when it was not.
    pub fn matching(live: bool) -> Self {
        if live { Self::Require } else { Self::Skip }
    }

    /// Run `build` as this mode asks: nothing for `Skip`, the error for
    /// `Require`, and for `Try` a warning naming `what` and `None`.
    ///
    /// # Errors
    ///
    /// Returns the build's error under `Require`.
    pub fn run<T>(
        self,
        what: &str,
        build: impl FnOnce() -> RenderResult<T>,
    ) -> RenderResult<Option<T>> {
        match self {
            Self::Skip => Ok(None),
            Self::Require => build().map(Some),
            Self::Try => Ok(build()
                .inspect_err(|e| {
                    tracing::warn!("{what} failed to build ({e}); using the probe / planar path");
                })
                .ok()),
        }
    }
}

/// One static producer's pipelines: what a shader reload rebuilds.
pub struct ProducerPipelines<P> {
    /// The producer's own shape pipelines.
    pub shape: ShapePipelines<P>,
    /// The glass reflection pre-pass pipeline (flat), built beside the RT pair
    /// for panes; `None` for water, which traces in place.
    pub reflection_flat: Option<P>,
    /// The glass reflection pre-pass pipeline (textured).
    pub reflection_textured: Option<P>,
    /// A planet sea's own shape pipelines, for the water producer's sea
    /// records, without and with the planet's own sky; `None` when no record
    /// is one.
    pub sea: Option<[ShapePipelines<P>; 2]>,
}

impl<P> ProducerPipelines<P> {
    /// Whether every shape built the trace variant `textured` names.
    pub fn traces(&self, textured: bool) -> bool {
        self.shape.traces(textured)
            && self
                .sea
                .as_ref()
                .is_none_or(|pair| pair.iter().all(|s| s.traces(textured)))
    }

    /// The reflection pre-pass pipeline, or `None` when the producer traces in
    /// place.
    pub fn reflection_pipeline(&self, textured: bool) -> Option<&P> {
        if textured {
            self.reflection_textured.as_ref()
        } else {
            self.reflection_flat.as_ref()
        }
    }
}

/// One static producer's pipelines plus its records. `water` is aligned with
/// `records` for the water producer and empty for glass, whose params never
/// change.
pub struct TransparentProducer<P, R> {
    /// The producer's pipelines.
    pub pipelines: ProducerPipelines<P>,
    /// The records, in declaration order.
    pub records: Vec<TransparentRecord<R>>,
    /// Each water record's motion, parallel to `records`.
    pub water: Vec<WaterMotion>,
}

/// One draw of a record: the pipeline and the range of its indices.
pub struct RecordDraw<'a, P> {
    /// The pipeline the draw binds.
    pub pipeline: &'a P,
    /// The record's indices the draw takes.
    pub indices: Range<u32>,
}

impl<P, R> TransparentProducer<P, R> {
    /// The draws record `i`, of `index_count` indices, takes this frame, in
    /// order. A planet sea draws its outer rings lit from the planet's own
    /// sky under `daylight`, then the inner rings the sky cannot reach without
    /// it, so the nearer water draws over the farther; any other record draws
    /// whole with the producer's pipeline.
    pub fn record_draws(
        &self,
        i: usize,
        frame: RecordFrame<'_>,
        index_count: u32,
    ) -> [Option<RecordDraw<'_, P>>; 2] {
        let sea = self.water.get(i).and_then(|w| w.body().sea.as_ref());
        match (&self.pipelines.sea, sea) {
            (Some([lean, daylight]), Some(body)) => {
                let [inner, outer] =
                    crate::render::environment::water::sea::sky_split(body, frame.daylight);
                [(daylight, outer), (lean, inner)].map(|(shape, indices)| {
                    (!indices.is_empty()).then(|| RecordDraw {
                        pipeline: shape.pick(frame.rt_live, frame.textured),
                        indices,
                    })
                })
            }
            _ => [
                Some(RecordDraw {
                    pipeline: self.pipelines.shape.pick(frame.rt_live, frame.textured),
                    indices: 0..index_count,
                }),
                None,
            ],
        }
    }

    /// Whether every record can trace: the producer's and its sea's variant
    /// `textured` names.
    pub fn traces(&self, textured: bool) -> bool {
        self.pipelines.traces(textured)
    }

    /// This producer's reflection pre-pass pipeline, or `None` when it traces in
    /// place.
    pub fn reflection_pipeline(&self, textured: bool) -> Option<&P> {
        self.pipelines.reflection_pipeline(textured)
    }

    /// Whether any record draws.
    pub fn any_visible(&self) -> bool {
        self.records.iter().any(|r| r.visible)
    }

    /// Each water record's motion and whether it draws.
    pub fn surfaces(&self) -> impl Iterator<Item = (&WaterMotion, bool)> {
        self.records
            .iter()
            .zip(&self.water)
            .map(|(r, w)| (w, r.visible))
    }

    /// Whether a visible record holds a planar slot.
    fn planar_slot_live(&self) -> bool {
        self.records
            .iter()
            .any(|r| r.visible && r.planar_slot.is_some())
    }
}

impl<P, R: WaterParamsSink> TransparentProducer<P, R> {
    /// Write each visible water surface's params, advanced to `time` seconds
    /// and seen from `camera`, a planet sea's pointed at `wake`, into its
    /// `frame_idx` copy. `trace` is whether the ray-traced fragment may trace
    /// (see [`WaterParams::set_trace`]).
    pub fn advance_water(
        &self,
        frame_idx: usize,
        time: f64,
        camera: [f32; 3],
        wake: &WaterWakeGpu,
        trace: bool,
    ) {
        for (record, water) in self.records.iter().zip(&self.water) {
            if record.visible {
                let mut params = water.params_with_wake(time, camera, wake);
                params.set_trace(trace);
                record.gpu.write_water_params(frame_idx, &params);
            }
        }
    }
}

/// The two static producers, each `None` when the world declared none of it.
pub struct TransparentProducers<P, R> {
    /// The `GlassPanel` producer.
    pub glass: Option<TransparentProducer<P, R>>,
    /// The `WaterSurface` producer.
    pub water: Option<TransparentProducer<P, R>>,
}

impl<P, R: WaterParamsSink> TransparentProducers<P, R> {
    /// The water producer's [`TransparentProducer::advance_water`], when the
    /// world has water.
    pub fn advance_water(
        &self,
        frame_idx: usize,
        time: f64,
        camera: [f32; 3],
        wake: &WaterWakeGpu,
        trace: bool,
    ) {
        if let Some(water) = &self.water {
            water.advance_water(frame_idx, time, camera, wake, trace);
        }
    }
}

impl<P, R> TransparentProducers<P, R> {
    /// Whether every live producer built the trace variant `textured` names.
    /// All-or-nothing, so the RT choice is per frame rather than per producer.
    pub fn traces(&self, textured: bool) -> bool {
        self.glass.as_ref().is_none_or(|p| p.traces(textured))
            && self.water.as_ref().is_none_or(|p| p.traces(textured))
    }

    /// Whether any record of either producer draws.
    pub fn any_visible(&self) -> bool {
        self.glass
            .as_ref()
            .is_some_and(TransparentProducer::any_visible)
            || self
                .water
                .as_ref()
                .is_some_and(TransparentProducer::any_visible)
    }

    /// Each water surface's motion and whether it draws.
    pub fn water_surfaces(&self) -> impl Iterator<Item = (&WaterMotion, bool)> {
        self.water.iter().flat_map(TransparentProducer::surfaces)
    }

    /// Each water surface's motion, to move.
    pub fn water_motions_mut(&mut self) -> impl Iterator<Item = &mut WaterMotion> {
        self.water.iter_mut().flat_map(|w| w.water.iter_mut())
    }

    /// Whether a visible water surface holds a planar slot, so the mirror
    /// re-render has a consumer even while the trace is live. Glass is not
    /// counted: it takes the trace over the mirror.
    pub fn water_planar_slot_live(&self) -> bool {
        self.water
            .as_ref()
            .is_some_and(TransparentProducer::planar_slot_live)
    }

    /// The record-holding producer `kind` names, or `None` for the mesh
    /// producer or one the world did not declare.
    pub fn producer(&self, kind: Producer) -> Option<&TransparentProducer<P, R>> {
        match kind {
            Producer::Glass => self.glass.as_ref(),
            Producer::Water => self.water.as_ref(),
            Producer::GlassMesh => None,
        }
    }

    /// Record `index` of producer `kind`, if both exist.
    pub fn record(&self, kind: Producer, index: usize) -> Option<&TransparentRecord<R>> {
        self.producer(kind)?.records.get(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::WaterSurface;
    use crate::environment::water::WaterBody;
    use crate::environment::water::sea::{SeaBody, SeaSphere};
    use crate::environment::wind::WindField;
    use concinnity_core::math::SaturatingFrom;
    use core::cell::Cell;

    fn shape(base: u8, flat: Option<u8>, tex: Option<u8>) -> ShapePipelines<u8> {
        ShapePipelines {
            base,
            flat_rt: flat,
            textured_rt: tex,
        }
    }

    fn record(visible: bool, planar_slot: Option<usize>) -> TransparentRecord<Cell<u32>> {
        TransparentRecord {
            gpu: Cell::new(0),
            visible,
            center: [0.0; 3],
            planar_slot,
        }
    }

    fn producer(
        shape: ShapePipelines<u8>,
        records: Vec<TransparentRecord<Cell<u32>>>,
    ) -> TransparentProducer<u8, Cell<u32>> {
        TransparentProducer {
            pipelines: ProducerPipelines {
                shape,
                reflection_flat: None,
                reflection_textured: None,
                sea: None,
            },
            records,
            water: Vec::new(),
        }
    }

    fn body() -> WaterBody {
        WaterBody::resolve(&WaterSurface::default(), &WindField::new(None))
    }

    impl WaterParamsSink for Cell<u32> {
        fn write_water_params(&self, frame_idx: usize, _: &WaterParams) {
            self.set(self.get() + 1 + u32::saturating_from(frame_idx) * 100);
        }
    }

    #[test]
    fn a_trace_build_rebuilds_exactly_what_is_live() {
        use crate::render::backend::error::RenderError;
        let fails = || -> RenderResult<u8> { Err(RenderError::Other("no".into())) };
        assert_eq!(TraceBuild::at_init(true), TraceBuild::Try);
        assert_eq!(TraceBuild::at_init(false), TraceBuild::Skip);
        assert_eq!(TraceBuild::matching(true), TraceBuild::Require);
        assert_eq!(TraceBuild::matching(false), TraceBuild::Skip);
        assert_eq!(TraceBuild::Skip.run("t", || Ok(1)).unwrap(), None);
        assert_eq!(TraceBuild::Try.run("t", || Ok(1)).unwrap(), Some(1));
        assert_eq!(TraceBuild::Try.run("t", fails).unwrap(), None);
        assert_eq!(TraceBuild::Require.run("t", || Ok(1)).unwrap(), Some(1));
        assert!(TraceBuild::Require.run("t", fails).is_err());
    }

    #[test]
    fn pick_takes_the_variant_the_frame_asks_for() {
        let s = shape(1, Some(2), Some(3));
        assert_eq!(*s.pick(false, false), 1);
        assert_eq!(*s.pick(false, true), 1);
        assert_eq!(*s.pick(true, false), 2);
        assert_eq!(*s.pick(true, true), 3);
        assert!(s.traces(false) && s.traces(true));
        assert!(!shape(1, None, Some(3)).traces(false));
    }

    #[test]
    fn a_sea_record_draws_with_the_sea_pipelines() {
        let mut p = producer(shape(1, Some(2), None), vec_of(2));
        let mut sea = body();
        let planet = crate::components::Planet::default().shape();
        sea.sea = Some(SeaBody::new(SeaSphere::new(&planet, 0.0), 1.0));
        p.water = alloc::vec![
            WaterMotion::new(&body(), false),
            WaterMotion::new(&sea, false)
        ];
        p.pipelines.sea = Some([shape(10, Some(20), None), shape(11, Some(21), None)]);
        let frame = |rt_live, daylight| RecordFrame {
            rt_live,
            textured: false,
            daylight,
        };
        let draws = |i, f| -> Vec<(u8, Range<u32>)> {
            p.record_draws(i, f, 600)
                .into_iter()
                .flatten()
                .map(|d| (*d.pipeline, d.indices))
                .collect()
        };
        assert_eq!(draws(0, frame(true, &DaylightBlock::OFF)), [(2, 0..600)]);
        // No planet sky lights the view: the whole sea draws without it.
        let all = sea.sea.as_ref().unwrap().grid.ring_indices(u32::MAX);
        assert_eq!(draws(1, frame(true, &DaylightBlock::OFF)), [(20, 0..all)]);
        assert_eq!(draws(1, frame(false, &DaylightBlock::OFF)), [(10, 0..all)]);
        // A camera high enough for the sky to reach everywhere: all with it.
        let high = DaylightBlock {
            center: [0.0, 0.0, 0.0, 1.0],
            camera_up: [0.0, 1.0, 0.0, 1.0],
            ..DaylightBlock::OFF
        };
        assert_eq!(draws(1, frame(false, &high)), [(11, 0..all)]);
        // The sea's textured variant is missing, so the producer cannot trace
        // textured even though its own shape would not either.
        assert!(p.traces(false));
        assert!(!p.traces(true));
    }

    fn vec_of(n: usize) -> Vec<TransparentRecord<Cell<u32>>> {
        (0..n).map(|_| record(true, None)).collect()
    }

    #[test]
    fn producers_trace_only_when_every_live_one_does() {
        let mut all = TransparentProducers {
            glass: Some(producer(shape(1, Some(2), None), vec_of(1))),
            water: None,
        };
        assert!(all.traces(false));
        assert!(!all.traces(true));
        all.water = Some(producer(shape(1, None, None), vec_of(1)));
        assert!(!all.traces(false));
        let none: TransparentProducers<u8, Cell<u32>> = TransparentProducers {
            glass: None,
            water: None,
        };
        assert!(none.traces(true), "nothing live has nothing to lack");
        assert!(!none.any_visible());
    }

    #[test]
    fn visibility_and_planar_consumers_count_visible_records_only() {
        let all = TransparentProducers {
            glass: Some(producer(
                shape(0, None, None),
                alloc::vec![record(true, Some(0))],
            )),
            water: Some(producer(
                shape(0, None, None),
                alloc::vec![record(false, Some(1)), record(true, None)],
            )),
        };
        assert!(all.any_visible());
        assert!(!all.water_planar_slot_live(), "glass's slot is not counted");
        assert!(all.record(Producer::Water, 1).is_some());
        assert!(all.record(Producer::GlassMesh, 0).is_none());
    }

    #[test]
    fn advance_water_writes_only_visible_surfaces() {
        let mut p = producer(
            shape(0, None, None),
            alloc::vec![record(true, None), record(false, None)],
        );
        p.water = alloc::vec![
            WaterMotion::new(&body(), false),
            WaterMotion::new(&body(), false)
        ];
        p.advance_water(1, 0.5, [0.0; 3], &WaterWakeGpu::default(), true);
        assert_eq!(p.records[0].gpu.get(), 101);
        assert_eq!(p.records[1].gpu.get(), 0);
    }

    // The set-level water walks and advance reach only the water producer's
    // records, each motion paired with its own record's visibility.
    #[test]
    fn the_set_walks_and_advances_only_the_water() {
        let mut water = producer(
            shape(0, None, None),
            alloc::vec![record(true, None), record(false, None)],
        );
        water.water = alloc::vec![
            WaterMotion::new(&body(), false),
            WaterMotion::new(&body(), false)
        ];
        let mut set = TransparentProducers {
            glass: Some(producer(shape(0, None, None), vec_of(1))),
            water: Some(water),
        };
        let visible: Vec<bool> = set.water_surfaces().map(|(_, v)| v).collect();
        assert_eq!(visible, [true, false]);
        assert_eq!(set.water_motions_mut().count(), 2);

        set.advance_water(1, 0.5, [0.0; 3], &WaterWakeGpu::default(), true);
        let water = set.water.as_ref().expect("water");
        assert_eq!(water.records[0].gpu.get(), 101);
        assert_eq!(water.records[1].gpu.get(), 0);
        let glass = set.glass.as_ref().expect("glass");
        assert_eq!(glass.records[0].gpu.get(), 0);

        set.water = None;
        set.advance_water(1, 0.5, [0.0; 3], &WaterWakeGpu::default(), true);
        assert_eq!(set.water_surfaces().count(), 0);
        assert_eq!(set.glass.as_ref().expect("glass").records[0].gpu.get(), 0);
    }

    #[test]
    fn reflection_pipeline_names_the_requested_variant() {
        let mut p = producer(shape(0, None, None), Vec::new());
        assert_eq!(p.reflection_pipeline(false), None);
        p.pipelines.reflection_flat = Some(4);
        p.pipelines.reflection_textured = Some(5);
        assert_eq!(p.reflection_pipeline(false), Some(&4));
        assert_eq!(p.reflection_pipeline(true), Some(&5));
    }
}
