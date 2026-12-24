// Frame samples for the report's tests.

use super::sample::{FrameSample, MAX_SYSTEM_TIMINGS};
use crate::profile::{FrameSpans, MAX_PASS_TIMINGS};
use crate::render::view::ViewFacts;
use concinnity_core::fanout::FanOutTiming;

// A sample with the fields a test cares about and zeroes elsewhere.
pub(super) fn sample(run_seconds: f32, phase: Option<u32>, frame_us: u32) -> FrameSample {
    FrameSample {
        run_seconds,
        phase,
        frame_us,
        run_step_us: frame_us,
        rebased: false,
        shown_step_us: frame_us,
        shown_us: frame_us,
        gpu_frame_us: frame_us / 2,
        gpu_overlap_us: 0,
        gpu_gap_beside_async_us: 0,
        input_latency_us: 0,
        gpu_wait_us: 100,
        render_cpu_us: 0,
        extract_us: 0,
        replay_us: 0,
        submit_present_us: 0,
        spans: FrameSpans::default(),
        recording_fan_out: FanOutTiming::default(),
        packing_fan_out: FanOutTiming::default(),
        pass_record_us: [0; MAX_PASS_TIMINGS],
        draw_calls: 50,
        objects: 400,
        vram_bytes: 1 << 20,
        pass_us: [0; MAX_PASS_TIMINGS],
        async_pass_mask: 0,
        system_us: [0; MAX_SYSTEM_TIMINGS],
        system_fan_out: [FanOutTiming::default(); MAX_SYSTEM_TIMINGS],
        view: ViewFacts::default(),
        relevance_off: 0,
    }
}
