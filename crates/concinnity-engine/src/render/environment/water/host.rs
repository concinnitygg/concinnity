//! The per-frame water decisions every backend makes the same way: carrying
//! the surfaces and the wake through a rebase, running the wake over a sea,
//! and whether the ocean simulation has a reader this frame. A backend lends
//! its surfaces, its oceans' facts and its wake through [`WaterHost`]; the
//! decisions live here once.

use crate::environment::planet::Rebase;
use crate::environment::water::stir::WaterStir;
use crate::render::environment::water::frame::WaterMotion;
use crate::render::environment::water::wake::WakeHistory;

/// What a backend's simulated oceans report.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OceanFacts {
    /// A planet sea runs a wake.
    pub wakes: bool,
    /// The longest simulated wave, `None` without a simulated ocean.
    pub longest_wave: Option<f32>,
}

/// A backend that draws water surfaces over simulated oceans.
pub trait WaterHost {
    /// Each water surface's motion and whether it draws.
    fn water_surfaces(&self) -> impl Iterator<Item = (&WaterMotion, bool)>;

    /// Each water surface's motion, to move.
    fn water_motions_mut(&mut self) -> impl Iterator<Item = &mut WaterMotion>;

    /// The simulated oceans' facts, `None` when the backend built none.
    fn ocean_facts(&self) -> Option<OceanFacts>;

    /// The wake the surfaces draw with.
    fn wake_mut(&mut self) -> &mut WakeHistory;

    /// Carry the water surfaces and the wake into the frame the world moved
    /// to.
    fn rebase_water(&mut self, rebase: &Rebase) {
        for motion in self.water_motions_mut() {
            motion.rebase(rebase);
        }
        self.wake_mut().rebase(rebase);
    }

    /// Advance the wake to this frame when a sea runs one and the `WaterSim`
    /// node runs this frame (`simulated`), so the node and the draws read the
    /// same frame of it; otherwise the draws read no wake. The first surface
    /// with a sea under `camera` anchors it.
    fn prepare_water_wake(
        &mut self,
        camera: [f32; 3],
        time: f64,
        simulated: bool,
        stirs: &[WaterStir],
    ) {
        let wakes = simulated && self.ocean_facts().is_some_and(|o| o.wakes);
        let sea = self
            .water_surfaces()
            .find_map(|(motion, _)| motion.sea_datum(camera));
        self.wake_mut()
            .prepare(sea.filter(|_| wakes), camera, time, stirs);
    }

    /// The longest simulated wave when a visible surface samples a simulated
    /// ocean, so `WaterSim` has a reader this frame.
    fn water_sim_wave(&self) -> Option<f32> {
        self.ocean_facts().and_then(|o| o.longest_wave).filter(|_| {
            self.water_surfaces()
                .any(|(motion, visible)| visible && motion.body().ocean.is_some())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::WaterSurface;
    use crate::environment::water::WaterBody;
    use crate::environment::wind::WindField;
    use alloc::vec;
    use alloc::vec::Vec;

    struct Host {
        surfaces: Vec<(WaterMotion, bool)>,
        ocean: Option<OceanFacts>,
        wake: WakeHistory,
    }

    impl WaterHost for Host {
        fn water_surfaces(&self) -> impl Iterator<Item = (&WaterMotion, bool)> {
            self.surfaces.iter().map(|(m, v)| (m, *v))
        }

        fn water_motions_mut(&mut self) -> impl Iterator<Item = &mut WaterMotion> {
            self.surfaces.iter_mut().map(|(m, _)| m)
        }

        fn ocean_facts(&self) -> Option<OceanFacts> {
            self.ocean
        }

        fn wake_mut(&mut self) -> &mut WakeHistory {
            &mut self.wake
        }
    }

    fn rectangle() -> WaterMotion {
        let body = WaterBody::resolve(&WaterSurface::default(), &WindField::new(None));
        WaterMotion::new(&body, false)
    }

    fn host(surfaces: Vec<(WaterMotion, bool)>, ocean: Option<OceanFacts>) -> Host {
        Host {
            surfaces,
            ocean,
            wake: WakeHistory::default(),
        }
    }

    const OCEAN: OceanFacts = OceanFacts {
        wakes: true,
        longest_wave: Some(40.0),
    };

    #[test]
    fn the_simulation_has_no_reader_without_an_ocean_surface() {
        // A plain rectangle samples no simulated ocean, visible or not.
        assert_eq!(
            host(vec![(rectangle(), true)], Some(OCEAN)).water_sim_wave(),
            None
        );
        assert_eq!(host(vec![], Some(OCEAN)).water_sim_wave(), None);
        assert_eq!(host(vec![(rectangle(), true)], None).water_sim_wave(), None);
    }

    #[test]
    fn no_sea_runs_no_wake() {
        let mut h = host(vec![(rectangle(), true)], Some(OCEAN));
        h.prepare_water_wake([0.0; 3], 1.0, true, &[]);
        assert!(h.wake.frame().is_none());
    }

    fn ocean() -> WaterMotion {
        use crate::environment::water::ocean::cascades::Cascades;
        use crate::environment::water::ocean::grid::OceanGrid;
        use crate::environment::water::ocean::{BodyOcean, OceanQuality};
        let mut body = WaterBody::resolve(&WaterSurface::default(), &WindField::new(None));
        body.ocean = Some(BodyOcean {
            simulation: 0,
            cascades: Cascades::new(56.0, OceanQuality::FULL),
            first_layer: 0,
            grid: OceanGrid::new(56.0, [600.0, 600.0]),
        });
        WaterMotion::new(&body, false)
    }

    fn sea() -> WaterMotion {
        use crate::environment::water::sea::{SeaBody, SeaSphere};
        let mut body = WaterBody::resolve(&WaterSurface::default(), &WindField::new(None));
        let planet = crate::components::Planet::default().shape();
        body.sea = Some(SeaBody::new(SeaSphere::new(&planet, 0.0), 1.0));
        WaterMotion::new(&body, false)
    }

    #[test]
    fn a_visible_ocean_surface_reads_the_simulation() {
        let wave = |visible| host(vec![(rectangle(), true), (ocean(), visible)], Some(OCEAN));
        assert_eq!(wave(true).water_sim_wave(), Some(40.0));
        assert_eq!(wave(false).water_sim_wave(), None);
    }

    // A body moving through the water, its single piece at `x`.
    fn stir(x: f32) -> WaterStir {
        use crate::environment::water::stir::{MAX_STIR_PIECES, StirPiece};
        let mut pieces = [StirPiece::default(); MAX_STIR_PIECES];
        pieces[0] = StirPiece {
            at: [x, 0.0, 0.0],
            radius: 0.6,
            volume: 0.3,
            ..StirPiece::default()
        };
        WaterStir {
            entity: crate::ecs::Entity::dangling(),
            up: [0.0, 1.0, 0.0],
            velocity: [1.0, 0.0, 0.0],
            pieces,
            count: 1,
        }
    }

    // Two frames of a body moving over a sea; whether the second ran the wake.
    fn wakes_after(h: &mut Host, simulated: bool) -> bool {
        let camera = [0.0, 5.0, 0.0];
        h.prepare_water_wake(camera, 1.0, simulated, &[stir(0.0)]);
        h.prepare_water_wake(camera, 1.0 + 1.0 / 60.0, simulated, &[stir(0.2)]);
        let ran = h.wake.frame().is_some();
        if ran {
            // The kernels were encoded, as the `WaterSim` node marks them.
            h.wake.ran();
        }
        ran
    }

    #[test]
    fn the_wake_runs_only_over_a_sea_on_a_simulated_frame_of_a_waking_ocean() {
        let calm = OceanFacts {
            wakes: false,
            ..OCEAN
        };
        assert!(wakes_after(
            &mut host(vec![(sea(), true)], Some(OCEAN)),
            true
        ));
        assert!(!wakes_after(
            &mut host(vec![(sea(), true)], Some(OCEAN)),
            false
        ));
        assert!(!wakes_after(
            &mut host(vec![(sea(), true)], Some(calm)),
            true
        ));
        assert!(!wakes_after(
            &mut host(vec![(rectangle(), true)], Some(OCEAN)),
            true
        ));
    }

    #[test]
    fn a_rebase_carries_the_wake() {
        use crate::render::uniforms::wake::WAKE_CARRIED;
        let carried = |rebased: bool| {
            let mut h = host(vec![(sea(), true)], Some(OCEAN));
            assert!(wakes_after(&mut h, true));
            if rebased {
                h.rebase_water(&Rebase {
                    translation: [1.0, 0.0, 0.0],
                    ..Rebase::IDENTITY
                });
            }
            h.prepare_water_wake([0.0, 5.0, 0.0], 1.0 + 2.0 / 60.0, true, &[stir(0.4)]);
            h.wake.frame().expect("the wake runs").params.grid[3] & WAKE_CARRIED != 0
        };
        assert!(carried(true));
        assert!(!carried(false));
    }

    #[test]
    fn a_rebase_reaches_every_surface() {
        let mut h = host(vec![(sea(), true), (sea(), false)], None);
        let camera = [0.0, 50.0, 0.0];
        let datum = |h: &Host| -> Vec<_> {
            h.surfaces
                .iter()
                .map(|(m, _)| m.sea_datum(camera))
                .collect()
        };
        let before = datum(&h);
        h.rebase_water(&Rebase {
            translation: [0.0, 100.0, 0.0],
            ..Rebase::IDENTITY
        });
        let after = datum(&h);
        assert!(
            before.iter().zip(&after).all(|(b, a)| b != a),
            "{before:?} {after:?}"
        );
    }
}
