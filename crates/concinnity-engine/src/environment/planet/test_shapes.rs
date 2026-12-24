// The planets the crate's tests stand on. A test after another one states only
// what differs.

use super::{Continents, PlanetShape};

/// A 50 km planet of rolling hills, whose top is the frame's origin.
pub(crate) const ROLLING_PLANET: PlanetShape = PlanetShape {
    center: [0.0, -50_000.0, 0.0],
    radius: 50_000.0,
    amplitude: 40.0,
    feature_size: 2_000.0,
    octaves: 8,
    seed: 4,
    continents: Continents::NONE,
    edits: None,
};

/// A smooth 5 km planet, small enough that its ground curves within a few
/// hundred meters, whose top is the frame's origin.
pub(crate) const SMOOTH_PLANET: PlanetShape = PlanetShape {
    center: [0.0, -5_000.0, 0.0],
    radius: 5_000.0,
    amplitude: 0.0,
    feature_size: 100.0,
    octaves: 1,
    seed: 0,
    continents: Continents::NONE,
    edits: None,
};
