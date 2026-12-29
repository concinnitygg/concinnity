//! Pipelined frame driver: simulation and rendering on separate threads. The
//! main thread keeps everything the OS and GPU pin to it -- the event pumps
//! (which run inside `draw_frame` / `window_closed` / `pump_events`), the backend,
//! frame submission, and swapchain recreation -- while a "sim" thread owns the
//! Runtime (pacer, fixed-tick clock, `World::step`) and produces `RenderSnapshots`.
//!
//! Each step waits for the render half's go-ahead, which carries the input it
//! reads (`frame_gate`). While frames wait on the GPU, the render half reserves
//! the frame's GPU slot before sampling that input, so GPU and vsync
//! backpressure land in the sim's wait for the go-ahead -- where the fixed-tick
//! accumulator counts it as ordinary frame time -- and the step simulates right
//! before its frame is recorded rather than a GPU wait ahead of it. While they
//! do not, the next step goes as soon as a snapshot arrives and overlaps that
//! frame's submission.
//!
//! The snapshot channel is a rendezvous (bound 0): exactly one frame is in
//! flight, and every snapshot is consumed exactly once in order (the contract
//! the model-push dedupe and the slot-allocation ops rely on). The feedback
//! channel returns render stats, op-replay results, and the consumed snapshot
//! for buffer reuse.

use concinnity_engine::ecs::Parked;
use concinnity_engine::ecs::StepResult;
use concinnity_engine::render::backend::RenderBackend;
use concinnity_engine::render::frame::feedback::FrameFeedback;
use concinnity_engine::render::frame::snapshot::RenderSnapshot;
use concinnity_host::clock::Instant;
use concinnity_host::thread::{asset_id, set_current_thread_role};
use std::sync::mpsc::{Receiver, Sender};
use std::thread::JoinHandle;

use crate::app::budget::main_thread_role;
use crate::app::frame_gate::FrameGo;
use crate::app::runtime::Runtime;
use crate::render::system::submit::submit;
use concinnity_engine::render::frame::submit::{FramePolicy, GoTiming};
use concinnity_engine::shutdown::ShutdownToken;
use concinnity_host::clock::micros_since;

// The channel pair, published (parked, so the per-step take never re-boxes)
// before the world moves to the simulation thread. Present exactly when frames
// are pipelined: GraphicsSystem's step extracts and sends the snapshot through
// it instead of submitting against a parked backend (which the render half
// owns), and applies the render half's feedback. Absent in serial execution.
pub(crate) type PipelinedFrames = Parked<PipelineChannels>;

pub(crate) struct PipelineChannels {
    pub(crate) snapshot_tx: std::sync::mpsc::SyncSender<RenderSnapshot>,
    pub(crate) feedback_rx: Receiver<FrameFeedback>,
}

// Drive a started Runtime with pipelined frames: the sim runs on its own thread
// and the render half here. A headless world falls back to the serial loop, and a
// sim panic is re-raised here.
pub(crate) fn run_pipelined(mut runtime: Runtime) {
    let Some(mut backend) = runtime.take_render_backend() else {
        crate::app::runloop::run_loop(&mut runtime, false, |_| {});
        return;
    };
    let role = main_thread_role(runtime.world());
    set_current_thread_role(role);
    let shutdown = runtime.shutdown_token();
    let (snapshot_tx, snapshot_rx) = std::sync::mpsc::sync_channel::<RenderSnapshot>(0);
    let (feedback_tx, feedback_rx) = std::sync::mpsc::channel::<FrameFeedback>();
    let (go, gate) = crate::app::frame_gate::frame_gate();
    runtime.gate_steps_on(gate);
    runtime
        .world_mut()
        .insert_resource(PipelinedFrames::new(PipelineChannels {
            snapshot_tx,
            feedback_rx,
        }));

    let sim_shutdown = shutdown.clone();
    // A system names assets through its thread's tables.
    let tables = asset_id::current_tables();
    let sim = std::thread::Builder::new()
        .name("sim".to_string())
        .spawn(move || {
            set_current_thread_role(role);
            asset_id::adopt_tables(tables);
            loop {
                if sim_shutdown.is_canceled() {
                    return;
                }
                match runtime.world_step() {
                    StepResult::Continue => {}
                    StepResult::Stop | StepResult::Done => return,
                }
            }
            // The Runtime (with the channel ends inside its world) drops here,
            // which unblocks the render half's receive with Disconnected.
        })
        .expect("failed to spawn the sim thread");

    let ends = RenderEnds {
        go,
        snapshot_rx,
        feedback_tx,
    };
    let rendered = render_half(backend.as_mut(), &ends, &shutdown);
    // What the run actually drew, which `--limit-frames N` only requested: a pixel A/B
    // of a temporal world is a comparison of the frame it stopped on, so the
    // capture harness reads this back and refuses a run that stopped elsewhere.
    tracing::info!("pipeline: {} frame(s) submitted", rendered.submitted);
    if let Err(payload) = join_sim(sim, ends, &shutdown) {
        // The crash hook already wrote the report on the sim thread; exit
        // through the same unwind a serial panic takes.
        std::panic::resume_unwind(payload);
    }
    // The submit stop paths that can wait already did; a sim-initiated stop
    // leaves in-flight frames to drain here. Never after a device loss: that
    // queue can no longer signal.
    if !rendered.device_lost {
        backend.wait_idle();
        backend.finish_captures();
    }
}

// The render half's ends of its channels to the sim. Dropping them is what
// wakes a sim blocked on its go-ahead or its snapshot send, so the render half
// only borrows them and `join_sim` gives them up.
struct RenderEnds {
    go: FrameGo,
    snapshot_rx: Receiver<RenderSnapshot>,
    feedback_tx: Sender<FrameFeedback>,
}

// Make the stop mutual, whatever ended the render half: the sim exits at its
// next token check, and closing the render half's ends errors a go-ahead wait
// or snapshot send it is blocked in, so the join cannot hang.
fn join_sim(
    sim: JoinHandle<()>,
    ends: RenderEnds,
    shutdown: &ShutdownToken,
) -> std::thread::Result<()> {
    shutdown.cancel();
    drop(ends);
    sim.join()
}

// Drive frames until a stop or a closed channel. A GPU-bound frame reserves its
// slot and samples input before the sim steps; otherwise the next step overlaps
// the submit. Returns whether the stop was a device loss, and the frame count.
#[expect(
    clippy::let_underscore_must_use,
    reason = "a send fails only once the sim has stopped, with nothing left to tell"
)]
fn render_half(
    backend: &mut dyn RenderBackend,
    ends: &RenderEnds,
    shutdown: &ShutdownToken,
) -> RenderHalfOutcome {
    let mut policy = FramePolicy::default();
    let mut timing = GoTiming::default();
    let mut submitted = 0u64;
    // The step's go-ahead already went, ahead of its snapshot.
    let mut went = false;
    loop {
        if shutdown.is_canceled() {
            return RenderHalfOutcome::stopped(submitted);
        }
        let mut prepare_us = 0;
        if !went {
            let prepared = Instant::now();
            backend.prepare_frame();
            prepare_us = micros_since(prepared);
            if !let_step_go(&ends.go, backend) {
                return RenderHalfOutcome::stopped(submitted);
            }
        }
        let Some(mut snapshot) = wait_for_snapshot(&ends.snapshot_rx, shutdown) else {
            return RenderHalfOutcome::stopped(submitted);
        };
        // A loop that is not waiting on the GPU has no wait to move: the next
        // step goes now and overlaps this frame's submit. A simulation already
        // gone ends the loop at the next snapshot wait.
        went = !timing.just_in_time() && let_step_go(&ends.go, backend);

        let outcome = submit(&mut policy, &mut snapshot, backend);
        submitted += 1;
        let stop = outcome.result != StepResult::Continue;
        let device_lost = outcome.device_lost().is_some();
        let mut render_stats = outcome.render_stats.unwrap_or_default();
        render_stats.gpu_wait_us = render_stats.gpu_wait_us.saturating_add(prepare_us);
        timing.record(render_stats.gpu_wait_us);
        let feedback = FrameFeedback {
            render_stats,
            replay: outcome.replay,
            recycled: snapshot,
            stop,
            skipped: outcome.skipped,
        };
        let _ = ends.feedback_tx.send(feedback);
        if stop {
            return RenderHalfOutcome {
                device_lost,
                submitted,
            };
        }
    }
}

// Pump the window's pending events, sample the input they produced, and let
// the simulation step on it. False once the simulation is gone.
fn let_step_go(go: &FrameGo, backend: &mut dyn RenderBackend) -> bool {
    backend.pump_events();
    let input = backend.window_mut().sample_input();
    go.send(input, concinnity_host::clock::monotonic_micros())
}

// What the render half did, read by the caller after the loop ends.
struct RenderHalfOutcome {
    // The stop was a device loss: nothing may wait on that queue on the way out.
    device_lost: bool,
    // Frames handed to the backend, which the frame cap makes exact.
    submitted: u64,
}

impl RenderHalfOutcome {
    // Ended by a shutdown or a closed channel rather than by a failed frame.
    fn stopped(submitted: u64) -> Self {
        Self {
            device_lost: false,
            submitted,
        }
    }
}

// Wait for the next snapshot, or `None` once the sim side closed the channel
// or a shutdown was asked for. On macOS the wait is sliced so the Cocoa run
// loop keeps draining while the simulation runs long (the window stays
// responsive); elsewhere the event pumps live inside the draw itself, so a
// plain blocking receive is right.
#[cfg(target_os = "macos")]
fn wait_for_snapshot(
    rx: &Receiver<RenderSnapshot>,
    shutdown: &ShutdownToken,
) -> Option<RenderSnapshot> {
    use std::sync::mpsc::RecvTimeoutError;
    loop {
        crate::app::runloop::drain_cocoa_events();
        match rx.recv_timeout(std::time::Duration::from_millis(2)) {
            Ok(snapshot) => return Some(snapshot),
            Err(RecvTimeoutError::Timeout) if !shutdown.is_canceled() => {}
            Err(_) => return None,
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn wait_for_snapshot(
    rx: &Receiver<RenderSnapshot>,
    _shutdown: &ShutdownToken,
) -> Option<RenderSnapshot> {
    rx.recv().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::render::backend::error::{DeviceLostReason, RenderError};
    use concinnity_engine::render::backend::recording::{Call, recording_backend};

    // The input a go-ahead carries is sampled after the window's events are
    // pumped, so it never misses events that arrived since the last draw.
    #[test]
    fn the_go_ahead_pumps_events_before_sampling_input() {
        let (state, mut backend) = recording_backend();
        let (go, gate) = crate::app::frame_gate::frame_gate();
        assert!(let_step_go(&go, &mut backend));
        assert!(gate.wait().is_some());
        let calls = &state.lock().calls;
        let pumped = calls.iter().position(|c| matches!(c, Call::PumpEvents));
        let sampled = calls.iter().position(|c| matches!(c, Call::TakeInput));
        assert!(
            pumped.is_some() && pumped < sampled,
            "pump before sample: {calls:?}"
        );
    }

    // The render half's ends over a snapshot channel with room for `queued`
    // snapshots, all sent before it runs, and the gate it lets steps through.
    fn ends_with(queued: usize) -> (RenderEnds, crate::app::frame_gate::FrameGate) {
        let (go, gate) = crate::app::frame_gate::frame_gate();
        let (snapshot_tx, snapshot_rx) = std::sync::mpsc::sync_channel(queued);
        for _ in 0..queued {
            snapshot_tx
                .send(RenderSnapshot::default())
                .expect("room for it");
        }
        let (feedback_tx, _feedback_rx) = std::sync::mpsc::channel();
        let ends = RenderEnds {
            go,
            snapshot_rx,
            feedback_tx,
        };
        (ends, gate)
    }

    // A shutdown asked for before the loop starts prepares no frame at all.
    #[test]
    fn a_canceled_run_stops_before_preparing_a_frame() {
        let (state, mut backend) = recording_backend();
        let (ends, _gate) = ends_with(0);
        let shutdown = ShutdownToken::new();
        shutdown.cancel();
        let outcome = render_half(&mut backend, &ends, &shutdown);
        assert_eq!(outcome.submitted, 0);
        assert!(!outcome.device_lost);
        assert!(state.lock().calls.is_empty());
    }

    // A simulation that is gone, whether it stopped taking go-aheads or stopped
    // sending snapshots, ends the render half without a submit.
    #[test]
    fn a_departed_simulation_ends_the_render_half() {
        let (_state, mut backend) = recording_backend();
        let (ends, gate) = ends_with(0);
        drop(gate);
        let outcome = render_half(&mut backend, &ends, &ShutdownToken::new());
        assert_eq!(outcome.submitted, 0);

        let (_state, mut backend) = recording_backend();
        let (ends, _gate) = ends_with(0);
        let outcome = render_half(&mut backend, &ends, &ShutdownToken::new());
        assert_eq!(outcome.submitted, 0);
        assert!(!outcome.device_lost);
    }

    // A frame that loses the device stops the loop on that frame and says so,
    // so the caller never waits on a queue that can no longer signal.
    #[test]
    fn a_device_lost_on_submit_stops_on_that_frame() {
        let (state, mut backend) = recording_backend();
        state.lock().fail_draw = Some(RenderError::DeviceLost {
            reason: DeviceLostReason::Removed,
            detail: "unplugged".to_string(),
        });
        let (ends, _gate) = ends_with(2);
        let outcome = render_half(&mut backend, &ends, &ShutdownToken::new());
        assert_eq!(outcome.submitted, 1);
        assert!(outcome.device_lost);
        assert_eq!(state.lock().draw_frames(), 1);
    }

    // A sim blocked on its go-ahead or on its snapshot send ends once the
    // render half stops, so closing the window never hangs the join.
    #[test]
    fn joining_the_sim_wakes_it_from_either_blocking_wait() {
        for blocked_on_send in [false, true] {
            let (go, gate) = crate::app::frame_gate::frame_gate();
            let (snapshot_tx, snapshot_rx) = std::sync::mpsc::sync_channel(0);
            let (feedback_tx, _feedback_rx) = std::sync::mpsc::channel();
            let sim = std::thread::spawn(move || {
                if blocked_on_send {
                    assert!(snapshot_tx.send(RenderSnapshot::default()).is_err());
                } else {
                    assert!(gate.wait().is_none());
                }
            });
            let ends = RenderEnds {
                go,
                snapshot_rx,
                feedback_tx,
            };
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let joined = join_sim(sim, ends, &ShutdownToken::new());
                assert!(done_tx.send(joined.is_ok()).is_ok());
            });
            let joined = done_rx.recv_timeout(std::time::Duration::from_secs(10));
            assert_eq!(joined, Ok(true), "blocked on send: {blocked_on_send}");
        }
    }
}
