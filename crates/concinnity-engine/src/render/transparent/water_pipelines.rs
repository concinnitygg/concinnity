//! Which pipelines the water producer builds: a rectangle's always, and a
//! planet sea's pair when a surface is one, each with its ray-traced variants
//! as the pass can trace. The backend compiles one shape at a time.

use crate::environment::water::WaterBody;
use crate::render::backend::error::RenderResult;
use crate::render::transparent::producer::{ProducerPipelines, ShapePipelines, TraceBuild};

/// A water shape with programs of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaterShape {
    /// A flat rectangle.
    Rectangle,
    /// A planet sea where the planet's own sky does not reach.
    Sea,
    /// A planet sea lit from the planet's own sky.
    SeaDaylight,
}

/// How each water shape's trace variants build: the rectangle's, and a planet
/// sea's pair when a surface is one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaterTraces {
    rectangle: TraceBuild,
    sea: Option<[TraceBuild; 2]>,
}

impl WaterTraces {
    /// The variants `surfaces` draw with, traced when the pass `can_trace`.
    pub fn at_init(can_trace: bool, surfaces: &[WaterBody]) -> Self {
        let trace = TraceBuild::at_init(can_trace);
        Self {
            rectangle: trace,
            sea: surfaces
                .iter()
                .any(|b| b.sea.is_some())
                .then_some([trace; 2]),
        }
    }

    /// Exactly the variants `live` built.
    pub fn matching<P>(live: &ProducerPipelines<P>) -> Self {
        let traced = |shape: &ShapePipelines<P>| TraceBuild::matching(shape.flat_rt.is_some());
        Self {
            rectangle: traced(&live.shape),
            sea: live.sea.as_ref().map(|pair| pair.each_ref().map(traced)),
        }
    }

    /// The producer's pipelines, each shape's from `build`.
    ///
    /// # Errors
    ///
    /// Returns the first error `build` returns.
    pub fn build<P>(
        self,
        build: impl Fn(WaterShape, TraceBuild) -> RenderResult<ShapePipelines<P>>,
    ) -> RenderResult<ProducerPipelines<P>> {
        Ok(ProducerPipelines {
            shape: build(WaterShape::Rectangle, self.rectangle)?,
            reflection_flat: None,
            reflection_textured: None,
            sea: match self.sea {
                Some([lean, daylight]) => Some([
                    build(WaterShape::Sea, lean)?,
                    build(WaterShape::SeaDaylight, daylight)?,
                ]),
                None => None,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::WaterSurface;
    use crate::environment::water::sea::{SeaBody, SeaSphere};
    use crate::environment::wind::WindField;

    // Pipelines named by what they were built from, tracing unless skipped.
    fn build(traces: WaterTraces) -> ProducerPipelines<(WaterShape, TraceBuild)> {
        let pipelines = traces.build(|shape, trace| {
            Ok(ShapePipelines {
                base: (shape, trace),
                flat_rt: (trace != TraceBuild::Skip).then_some((shape, trace)),
                textured_rt: None,
            })
        });
        pipelines.unwrap()
    }

    #[test]
    fn a_sea_adds_its_pair_and_a_reload_rebuilds_what_is_live() {
        let rectangle = WaterBody::resolve(&WaterSurface::default(), &WindField::new(None));
        let mut sea = rectangle.clone();
        let planet = crate::components::Planet::default().shape();
        sea.sea = Some(SeaBody::new(SeaSphere::new(&planet, 0.0), 1.0));

        let flat = build(WaterTraces::at_init(
            false,
            core::slice::from_ref(&rectangle),
        ));
        assert_eq!(flat.shape.base, (WaterShape::Rectangle, TraceBuild::Skip));
        assert!(flat.sea.is_none());
        assert_eq!(
            WaterTraces::matching(&flat),
            WaterTraces {
                rectangle: TraceBuild::Skip,
                sea: None,
            }
        );

        let traced = build(WaterTraces::at_init(true, &[rectangle, sea]));
        let pair = traced.sea.as_ref().unwrap();
        assert_eq!(pair[0].base, (WaterShape::Sea, TraceBuild::Try));
        assert_eq!(pair[1].base, (WaterShape::SeaDaylight, TraceBuild::Try));
        assert_eq!(
            WaterTraces::matching(&traced),
            WaterTraces {
                rectangle: TraceBuild::Require,
                sea: Some([TraceBuild::Require; 2]),
            }
        );
    }
}
