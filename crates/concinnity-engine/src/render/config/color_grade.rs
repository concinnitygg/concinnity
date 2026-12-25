// Color grade schema.

use crate::gfx::color::luminance;
use crate::gfx::render_types::ColorGradeParams;
use concinnity_core::math::exp2;

/// The look of the whole picture: how vivid, how contrasty and how warm its
/// colors are. The `color_grade` section of
/// [`GraphicsConfig`](#graphicsconfig); left unset, the picture is unchanged.
///
/// A low warm sun wants a positive `warmth` and a little more `contrast`; a
/// muted evening wants a `saturation` under 1 and a negative `warmth`. The
/// grade is applied to the lit scene ahead of the tone curve, so it shows on
/// standard and HDR output alike, and a [`ColorLut`](#colorlut) then grades
/// its result.
///
/// ```rust
/// # use concinnity_engine::components::{ColorGradeOverrides, GraphicsConfig};
/// GraphicsConfig {
///     color_grade: ColorGradeOverrides {
///         saturation: Some(1.1),
///         contrast: Some(1.1),
///         warmth: Some(0.4),
///     },
///     ..Default::default()
/// };
/// ```
#[derive(
    Debug,
    Clone,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
)]
#[asset(section)]
#[serde(default)]
pub struct ColorGrade {
    /// How vivid colors are. 1 leaves them as lit, 0 is black and white, and
    /// 2 doubles each color's distance from gray.
    #[asset(default = 1.0, min = 0.0, max = 2.0, apply = live)]
    pub saturation: f32,
    /// How far tones spread around middle gray. 1 leaves them as lit; above
    /// it darks get darker and lights lighter, below it the picture flattens.
    #[asset(default = 1.0, min = 0.5, max = 2.0, apply = live)]
    pub contrast: f32,
    /// The color balance, from -1 (cool, toward blue) to 1 (warm, toward
    /// orange). 0 leaves white as white. White keeps its brightness at any
    /// value.
    #[asset(min = -1.0, max = 1.0, apply = live)]
    pub warmth: f32,
}

// Stops the red gain rises and the blue gain falls at a `warmth` of 1.
const WARMTH_STOPS: f32 = 0.4;

impl ColorGrade {
    /// The grade as the composite applies it, each value clamped to its range.
    pub fn params(&self) -> ColorGradeParams {
        ColorGradeParams {
            saturation: self.saturation.clamp(0.0, 2.0),
            contrast: self.contrast.clamp(0.5, 2.0),
            balance: white_balance(self.warmth.clamp(-1.0, 1.0)),
        }
    }
}

// The linear red, green and blue gains of `warmth`, scaled so white keeps its
// luminance. Exactly 1 each at 0.
fn white_balance(warmth: f32) -> [f32; 3] {
    let red = exp2(WARMTH_STOPS * warmth);
    let blue = exp2(-WARMTH_STOPS * warmth);
    let white = 1.0 + luminance([red - 1.0, 0.0, blue - 1.0]);
    [red / white, 1.0 / white, blue / white]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_resolve_to_the_neutral_grade() {
        assert_eq!(ColorGrade::default().params(), ColorGradeParams::NEUTRAL);
    }

    #[test]
    fn warmth_trades_blue_for_red_and_keeps_whites_luminance() {
        let warm = ColorGrade {
            warmth: 1.0,
            ..Default::default()
        }
        .params()
        .balance;
        assert!(warm[0] > warm[1] && warm[1] > warm[2], "{warm:?}");
        assert!((luminance(warm) - 1.0).abs() < 1e-6);
        let cool = ColorGrade {
            warmth: -1.0,
            ..Default::default()
        }
        .params()
        .balance;
        assert!(cool[0] < cool[1] && cool[1] < cool[2], "{cool:?}");
        assert!((luminance(cool) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn out_of_range_values_are_clamped() {
        let over = ColorGrade {
            saturation: 9.0,
            contrast: 0.0,
            warmth: 5.0,
        }
        .params();
        let edge = ColorGrade {
            saturation: 2.0,
            contrast: 0.5,
            warmth: 1.0,
        }
        .params();
        assert_eq!(over, edge);
    }
}
