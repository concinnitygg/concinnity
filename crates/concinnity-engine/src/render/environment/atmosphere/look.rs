//! The sky's look given as plain colors, turned into the air's coefficients.

use concinnity_core::math::{exp, ln};

/// Earth's Rayleigh scattering per kilometer at the ground.
pub(super) const EARTH_RAYLEIGH: [f32; 3] = [0.005_802, 0.013_558, 0.0331];

/// Earth's Mie scattering per kilometer at the ground, alike in every color.
pub(super) const EARTH_MIE: f32 = 0.003_996;

/// Kilometers of ground-level air a `sunset_color` is the sunlight's color
/// behind: about what the sun shines through from a few degrees up.
const SUNSET_PATH_KM: f32 = 60.0;

/// The least of a sunset color's channels kept, as a share of its
/// strongest: bounds the absorption a channel near zero asks for, so the
/// midday sky keeps its own color.
const SUNSET_FLOOR: f32 = 0.05;

/// Rayleigh scattering for a sky of `color`: Earth's in strength, split
/// between the channels as the color is.
pub(super) fn rayleigh_scattering(color: [f32; 3]) -> [f32; 3] {
    color.map(|c| c * EARTH_RAYLEIGH[2])
}

/// Mie scattering for a haze of `color`.
pub(super) fn mie_scattering(color: [f32; 3]) -> [f32; 3] {
    color.map(|c| c * EARTH_MIE)
}

/// The color Earth's air leaves the low sun.
pub(super) fn earth_sunset() -> [f32; 3] {
    EARTH_RAYLEIGH.map(|c| exp(-(c - EARTH_RAYLEIGH[0]) * SUNSET_PATH_KM))
}

/// The absorption that, on top of `scattering`, leaves sunlight `sunset` in
/// color after `SUNSET_PATH_KM` of air: the least that does, so one channel
/// has none.
pub(super) fn rayleigh_absorption(scattering: [f32; 3], sunset: [f32; 3]) -> [f32; 3] {
    let strongest = sunset[0].max(sunset[1]).max(sunset[2]);
    if strongest <= 0.0 {
        return [0.0; 3];
    }
    // What each channel loses per kilometer beyond the strongest one.
    let loss = sunset.map(|c| -ln((c / strongest).max(SUNSET_FLOOR)) / SUNSET_PATH_KM);
    let base = (0..3).fold(0.0_f32, |m, i| m.max(scattering[i] - loss[i]));
    core::array::from_fn(|i| (loss[i] + base - scattering[i]).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Earth's sky and sunset colors give back Earth's air, with no
    // absorption.
    #[test]
    fn earths_colors_are_earths_air() {
        let sky = EARTH_RAYLEIGH.map(|c| c / EARTH_RAYLEIGH[2]);
        let scattering = rayleigh_scattering(sky);
        for i in 0..3 {
            assert!((scattering[i] - EARTH_RAYLEIGH[i]).abs() < 1e-7);
        }
        for a in rayleigh_absorption(scattering, earth_sunset()) {
            assert!(a.abs() < 1e-6, "{a}");
        }
    }

    // Under a violet sky a warm sunset still takes green and blue out of the
    // low sun faster than red, which scattering alone would not.
    #[test]
    fn a_sunset_color_sets_what_the_low_sun_loses() {
        let scattering = rayleigh_scattering([0.17, 0.09, 0.6]);
        let sunset = [1.0, 0.5, 0.1];
        let absorption = rayleigh_absorption(scattering, sunset);
        let left: [f32; 3] =
            core::array::from_fn(|i| exp(-(scattering[i] + absorption[i]) * SUNSET_PATH_KM));
        for i in 1..3 {
            assert!((left[i] / left[0] - sunset[i]).abs() < 1e-3, "{i}");
        }
        assert!(absorption.iter().any(|&a| a < 1e-7));
        assert!(absorption.iter().all(|&a| a >= 0.0));
    }

    #[test]
    fn a_black_sunset_absorbs_nothing() {
        assert_eq!(rayleigh_absorption(EARTH_RAYLEIGH, [0.0; 3]), [0.0; 3]);
    }
}
