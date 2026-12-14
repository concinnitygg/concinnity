//! The frame a screen that stands on its own draws: overlay text alone, over a
//! hidden world.

use crate::gfx::view_modes::{ShowFlags, ViewMode};
use crate::render::backend::FrameParams;

/// The frame drawing `text_calls` alone over a hidden world, `elapsed`
/// seconds into the screen.
pub fn frame_params(
    text_calls: &[crate::gfx::render_types::TextDrawCall],
    elapsed: f64,
) -> FrameParams<'_> {
    FrameParams {
        input_sampled_us: None,
        elapsed,
        water_time: 0.0,
        fov_y_radians: 1.0,
        near: 0.1,
        view_distance: None,
        cam_pos: [0.0, 0.0, 0.0],
        ground: None,
        text_calls,
        lines: &[],
        world_hidden: true,
        view_mode: ViewMode::default(),
        show: ShowFlags::default(),
        sky_rot: crate::environment::sky::SkyOrientation::IDENTITY_ROWS,
        history_reset: false,
        rebase: None,
        grass_benders: &[],
        water_stirs: &[],
        particle_bursts: &[],
        atmosphere: None,
        daylight: &crate::render::uniforms::DaylightBlock::OFF,
        sunlight: 1.0,
        level_surfaces: crate::render::post::reflection_layer::NO_LEVEL_SURFACES,
        ground_bound: crate::render::post::ground_bound::NO_GROUND_BOUND,
        prop_probe: None,
        capture: None,
    }
}
