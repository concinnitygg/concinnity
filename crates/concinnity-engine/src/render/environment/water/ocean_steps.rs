//! The order every backend encodes the ocean simulation in each frame: per
//! simulation, the row transform, the column transform into mip 0, then the
//! reduction down the mips. Each backend places its own barriers between the
//! steps.

use crate::environment::water::ocean::OceanPlan;
use crate::environment::water::ocean::foam::FoamClock;
use crate::render::uniforms::ocean::{OceanFftParams, ocean_mip_groups, ocean_mip_levels};
use core::cell::Cell;
use core::iter::once;

/// The kernels a simulation dispatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OceanKernel {
    /// Evolves the spectrum and transforms its rows.
    Rows,
    /// Transforms the columns into mip 0.
    Columns,
    /// Transforms the columns into mip 0 and steps the foam.
    ColumnsFoam,
    /// Reduces one mip into the next.
    Mip,
}

/// One dispatch of a simulation, or the end of its dispatches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OceanStep {
    /// Evolve the spectrum and transform its rows.
    Rows(OceanFftParams),
    /// Transform the columns into mip 0, stepping the foam when `foam`.
    Columns {
        /// The simulation's constants, as the rows read them.
        params: OceanFftParams,
        /// Whether the simulation whitecaps.
        foam: bool,
    },
    /// Reduce mip `level - 1` into mip `level`.
    Reduce {
        /// The mip written.
        level: u32,
        /// The reduction's constants.
        params: OceanFftParams,
    },
    /// Every mip of the simulation is written.
    Finished {
        /// The simulation's constants.
        params: OceanFftParams,
        /// The last mip written.
        last_mip: u32,
    },
}

impl OceanStep {
    /// The simulation's constants for this step.
    pub fn params(&self) -> &OceanFftParams {
        match self {
            Self::Rows(params)
            | Self::Columns { params, .. }
            | Self::Reduce { params, .. }
            | Self::Finished { params, .. } => params,
        }
    }

    /// The kernel the step dispatches when it differs from the previous
    /// step's, so a backend binds each kernel once in a run of steps.
    pub fn kernel_to_bind(&self) -> Option<OceanKernel> {
        match self {
            Self::Rows(_) => Some(OceanKernel::Rows),
            Self::Columns { foam: false, .. } => Some(OceanKernel::Columns),
            Self::Columns { foam: true, .. } => Some(OceanKernel::ColumnsFoam),
            Self::Reduce { level: 1, .. } => Some(OceanKernel::Mip),
            Self::Reduce { .. } | Self::Finished { .. } => None,
        }
    }

    /// The groups the step dispatches, `None` for [`OceanStep::Finished`].
    pub fn groups(&self) -> Option<[u32; 3]> {
        let [size, _, _, cascades] = self.params().grid;
        match self {
            Self::Rows(_) | Self::Columns { .. } => Some([size, cascades, 1]),
            Self::Reduce { params, .. } => {
                let groups = ocean_mip_groups(params.mip_size);
                Some([groups, groups, cascades])
            }
            Self::Finished { .. } => None,
        }
    }
}

/// The shape of the texture arrays a plan's simulations write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OceanArrayShape {
    /// Texels along each side of a layer.
    pub size: u32,
    /// Layers: every simulation's cascades.
    pub layers: u32,
    /// Mip levels, down to one texel.
    pub mips: u32,
}

impl OceanArrayShape {
    /// One texel and one layer, which a world without simulations binds and
    /// never samples.
    pub const STAND_IN: Self = Self {
        size: 1,
        layers: 1,
        mips: 1,
    };

    /// The arrays `plan` writes, [`OceanArrayShape::STAND_IN`] for a plan
    /// without simulations.
    pub fn of(plan: &OceanPlan) -> Self {
        if plan.is_empty() {
            return Self::STAND_IN;
        }
        let size = plan.quality.size;
        Self {
            size,
            layers: plan.layer_count(),
            mips: ocean_mip_levels(size),
        }
    }
}

/// A plan's simulations and the foam clock they share, which turn each
/// frame's time into the steps a backend encodes.
#[derive(Debug)]
pub struct OceanSchedule {
    plan: OceanPlan,
    shape: OceanArrayShape,
    foam_clock: Cell<FoamClock>,
}

impl OceanSchedule {
    /// The schedule of `plan`, its foam starting from clear water.
    pub fn new(plan: OceanPlan) -> Self {
        Self {
            shape: OceanArrayShape::of(&plan),
            plan,
            foam_clock: Cell::new(FoamClock::default()),
        }
    }

    /// The simulations it runs.
    pub fn plan(&self) -> &OceanPlan {
        &self.plan
    }

    /// The shape of the arrays its simulations write.
    pub fn array_shape(&self) -> OceanArrayShape {
        self.shape
    }

    /// The frame's steps at `time` seconds into the world, in order. Advances
    /// the foam clock once per call.
    pub fn steps(&self, time: f64) -> impl Iterator<Item = OceanStep> + '_ {
        let mut clock = self.foam_clock.get();
        let keep = clock.advance(time);
        self.foam_clock.set(clock);
        let mips = self.shape.mips;
        self.plan.simulations.iter().flat_map(move |sim| {
            let params = OceanFftParams::simulate(sim, time, keep);
            let foam = sim.foam.is_some();
            let reduce = (1..mips).map(move |level| OceanStep::Reduce {
                level,
                params: params.reduce(level),
            });
            let last_mip = mips - 1;
            once(OceanStep::Rows(params))
                .chain(once(OceanStep::Columns { params, foam }))
                .chain(reduce)
                .chain(once(OceanStep::Finished { params, last_mip }))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment::water::ocean::cascades::Cascades;
    use crate::environment::water::ocean::foam::{FoamCalibration, foam_keep};
    use crate::environment::water::ocean::{OceanQuality, OceanSea, OceanSimulation};
    use alloc::vec;
    use alloc::vec::Vec;

    // Two seas laid out one after the other, the second whitecapping.
    fn schedule() -> OceanSchedule {
        let sim = |wind_speed, first_layer, whitecaps: bool| {
            let sea = OceanSea {
                wind_speed,
                direction: [1.0, 0.0],
                fetch: 1.0e5,
            };
            let cascades = Cascades::new(56.0, OceanQuality::FULL);
            OceanSimulation {
                foam: whitecaps.then(|| FoamCalibration::new(&sea, &cascades)),
                sea,
                cascades,
                first_layer,
                longest_wave: 168.0,
            }
        };
        let mut plan = OceanPlan::new(OceanQuality::FULL);
        plan.simulations = vec![sim(6.0, 0, false), sim(12.0, 3, true)];
        OceanSchedule::new(plan)
    }

    #[test]
    fn each_simulation_runs_rows_columns_then_every_mip() {
        let steps: Vec<_> = schedule().steps(1.0).collect();
        // Rows, columns, eight reductions down from 256 texels, finished.
        assert_eq!(steps.len(), 2 * 11);
        for (sim, steps) in steps.chunks(11).enumerate() {
            let first = steps[0].params().grid;
            assert_eq!(first, [256, 8, 3 * u32::try_from(sim).unwrap(), 3]);
            assert!(matches!(steps[0], OceanStep::Rows(_)));
            assert_eq!(steps[0].groups(), Some([256, 3, 1]));
            assert!(
                matches!(steps[1], OceanStep::Columns { foam, .. } if foam == (sim == 1)),
                "{:?}",
                steps[1]
            );
            assert_eq!(steps[1].groups(), Some([256, 3, 1]));
            for (level, step) in (1..).zip(&steps[2..10]) {
                let OceanStep::Reduce { level: l, params } = step else {
                    panic!("{step:?}");
                };
                assert_eq!(*l, level);
                assert_eq!(params.mip_size, 256 >> level);
                assert_eq!(params.grid, first);
            }
            assert_eq!(steps[2].groups(), Some([16, 16, 3]));
            assert_eq!(steps[9].groups(), Some([1, 1, 3]));
            assert!(matches!(steps[10], OceanStep::Finished { last_mip: 8, .. }));
            assert_eq!(steps[10].groups(), None);
        }
    }

    #[test]
    fn each_kernel_binds_once_per_run_of_its_steps() {
        let kernels: Vec<_> = schedule()
            .steps(1.0)
            .filter_map(|step| step.kernel_to_bind())
            .collect();
        use OceanKernel::*;
        assert_eq!(kernels, [Rows, Columns, Mip, Rows, ColumnsFoam, Mip]);
    }

    #[test]
    fn the_arrays_hold_every_cascade_down_to_one_texel() {
        let s = schedule();
        let shape = OceanArrayShape {
            size: 256,
            layers: 6,
            mips: 9,
        };
        assert_eq!(s.array_shape(), shape);
        assert_eq!(OceanArrayShape::of(s.plan()), shape);
        let empty = OceanArrayShape::of(&OceanPlan::new(OceanQuality::FULL));
        assert_eq!(empty, OceanArrayShape::STAND_IN);
    }

    #[test]
    fn the_foam_clock_advances_once_a_frame() {
        let s = schedule();
        let keep = |time| {
            let keeps: Vec<_> = s.steps(time).map(|step| step.params().foam_keep).collect();
            assert!(keeps.iter().all(|k| *k == keeps[0]));
            keeps[0]
        };
        // The first frame and a frame back in time restart from clear water.
        assert_eq!(keep(1.0), 0.0);
        assert_eq!(keep(1.5), foam_keep(0.5));
        assert_eq!(keep(1.0), 0.0);
    }
}
