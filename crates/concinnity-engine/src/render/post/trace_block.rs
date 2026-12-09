//! The G-buffer pixel a reduced-resolution reflection texel traces from.
//!
//! At a reduced trace resolution a texel stands for a block of pixels and
//! traces from one of them. Always the same one would alias a reflection finer
//! than the block into bands, so the traced pixel walks the block from frame to
//! frame and the temporal passes average it. The trace, its denoiser, the
//! glass pre-pass and both upsamples read the one offset decided here.

use crate::gfx::render_types::RtParams;

/// Where in its block every texel traces this frame: the offset in pixels, y
/// down, from the block's center to the center of the traced pixel.
///
/// `frame` is the frame's index while a temporal resolve averages the frames,
/// and `None` without one, which holds the offset still. A whole-resolution
/// trace has one pixel to a block and no offset.
///
/// Every run of `divisor * divisor` frames visits each pixel once, coarse steps
/// first. Each run starts one pixel further on, so a texel that takes part of
/// its reflection only every fourth frame still visits its whole block.
pub fn block_offset(divisor: u32, frame: Option<u32>) -> [f32; 2] {
    if divisor <= 1 {
        return [0.0; 2];
    }
    let Some(frame) = frame else {
        return [-0.5; 2];
    };
    let mut turn = frame.wrapping_add(frame / (divisor * divisor));
    let (mut x, mut y) = (0, 0);
    let mut step = divisor / 2;
    while step > 0 {
        let (low, high) = (turn & 1, (turn >> 1) & 1);
        x += (low ^ high) * step;
        y += low * step;
        turn >>= 2;
        step /= 2;
    }
    let center = (divisor - 1) as f32 / 2.0;
    [x as f32 - center, y as f32 - center]
}

/// `params` as the glass shading reads them: the reduced trace's only while the
/// pre-pass fills its layers this frame (`prepass`), and otherwise those of
/// glass that traces in place at whole resolution.
pub fn glass_params(params: &RtParams, prepass: bool) -> RtParams {
    if prepass {
        return *params;
    }
    RtParams {
        trace_divisor: 1.0,
        trace_offset: [0.0; 2],
        ..*params
    }
}

/// The viewport origin, in texels with y down, at which the reduced glass
/// pre-pass rasterizes each texel's center through the pixel `params` traces
/// from.
pub fn prepass_origin(params: &RtParams) -> [f32; 2] {
    let [x, y] = params.trace_offset;
    let divisor = params.trace_divisor.max(1.0);
    [-x / divisor, -y / divisor]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment::sky::SkyOrientation;
    use crate::render::post::ground_bound::NO_GROUND_BOUND;
    use crate::render::post::reflection_layer::NO_LEVEL_SURFACES;
    use crate::render::post::rt_reflections::{RtParamsInputs, RtReflectionSettings};
    use crate::transform::IDENTITY;
    use alloc::collections::BTreeSet;

    fn inputs(trace_offset: [f32; 2]) -> RtParamsInputs {
        RtParamsInputs {
            fov_y_radians: 1.0,
            aspect: 1.0,
            view: IDENTITY,
            cam_pos: [0.0; 3],
            sun_dir: [0.0, 1.0, 0.0],
            sun_color: [1.0; 3],
            prefilter_mip_count: 0.0,
            sky_rot: SkyOrientation::IDENTITY_ROWS,
            pre_exposure: 1.0,
            screen_levels: 0,
            level: NO_LEVEL_SURFACES,
            ground: NO_GROUND_BOUND,
            sky_listed: false,
            frame: 0,
            sky_turns: false,
            trace_offset,
        }
    }

    // The offset as whole pixels from the block's first, as the bits of each so
    // that a set can hold it.
    fn pixel(divisor: u32, frame: u32) -> [u32; 2] {
        let center = (divisor - 1) as f32 / 2.0;
        let [x, y] = block_offset(divisor, Some(frame)).map(|o| o + center);
        assert_eq!((x.fract(), y.fract()), (0.0, 0.0), "a pixel's center");
        assert!((0.0..divisor as f32).contains(&x) && (0.0..divisor as f32).contains(&y));
        [x, y].map(f32::to_bits)
    }

    #[test]
    fn a_whole_resolution_trace_has_no_offset() {
        for frame in [None, Some(0), Some(7), Some(u32::MAX)] {
            assert_eq!(block_offset(1, frame), [0.0; 2]);
            assert_eq!(block_offset(0, frame), [0.0; 2]);
        }
    }

    #[test]
    fn the_offset_holds_still_without_a_temporal_resolve() {
        assert_eq!(block_offset(2, None), [-0.5; 2]);
        assert_eq!(block_offset(4, None), [-0.5; 2]);
    }

    #[test]
    fn every_run_visits_each_pixel_of_the_block_once() {
        for divisor in [2, 4] {
            let len = divisor * divisor;
            for run in 0..len {
                let seen: BTreeSet<_> = (run * len..(run + 1) * len)
                    .map(|frame| pixel(divisor, frame))
                    .collect();
                assert_eq!(seen.len(), len as usize, "1/{divisor}, run {run}");
            }
        }
    }

    // A mirror's sky marches on one frame in four.
    #[test]
    fn every_fourth_frame_still_visits_the_whole_block() {
        for divisor in [2, 4] {
            let len = divisor * divisor;
            for turn in 0..4 {
                let seen: BTreeSet<_> = (0..len).map(|i| pixel(divisor, turn + 4 * i)).collect();
                assert_eq!(seen.len(), len as usize, "1/{divisor}, turn {turn}");
            }
        }
    }

    // A texel's center, less the viewport's origin, scaled to pixels is the
    // traced pixel's center.
    #[test]
    fn the_prepass_rasterizes_the_traced_pixel() {
        for divisor in [1, 2, 4] {
            for frame in 0..16 {
                let offset = block_offset(divisor, Some(frame));
                let params = RtReflectionSettings {
                    divisor,
                    ..RtReflectionSettings::resolve(1.0, 40.0)
                }
                .params(inputs(offset));
                let origin = prepass_origin(&params);
                for axis in 0..2 {
                    let texel = 3.0;
                    let sampled = (texel + 0.5 - origin[axis]) * divisor as f32;
                    let center = (texel + 0.5) * divisor as f32;
                    assert_eq!(sampled, center + offset[axis], "1/{divisor}");
                    assert_eq!(sampled.fract(), 0.5, "a pixel's center");
                }
            }
        }
    }

    #[test]
    fn glass_without_a_prepass_traces_in_place() {
        let reduced = RtReflectionSettings {
            divisor: 2,
            ..RtReflectionSettings::resolve(1.0, 40.0)
        }
        .params(inputs([-0.5, 0.5]));
        let kept = glass_params(&reduced, true);
        assert_eq!(bytemuck::bytes_of(&kept), bytemuck::bytes_of(&reduced));

        let in_place = glass_params(&reduced, false);
        assert_eq!(in_place.trace_divisor, 1.0);
        assert_eq!(in_place.trace_offset, [0.0; 2]);
        assert_eq!(prepass_origin(&in_place), [0.0; 2]);
        assert_eq!(in_place.intensity, reduced.intensity);
    }

    #[test]
    fn the_last_frame_index_stays_in_the_block() {
        pixel(2, u32::MAX);
        pixel(4, u32::MAX);
    }
}
