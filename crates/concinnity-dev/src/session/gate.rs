//! The gate an in-process session's run loop waits at, so frames draw only
//! when the driver asks for them.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use concinnity_engine::ecs::World;

use crate::frame_hook::FrameHook;

#[derive(Default)]
struct State {
    // Frames asked for and not yet let through.
    demand: u64,
    // Calls in flight, during which frames draw freely so their jobs run.
    open: usize,
    // How often the run loop reached the gate, and how often it went on. A
    // frame let through as the n-th has finished once the loop reaches the
    // gate an (n+1)-th time.
    reached: u64,
    passed: u64,
    // The session is over: nothing waits at the gate again.
    ended: bool,
}

/// Holds the run loop before each frame until the driver wants one.
#[derive(Default)]
pub(crate) struct FrameGate {
    state: Mutex<State>,
    changed: Condvar,
}

/// Frames draw freely for as long as this lives.
pub(crate) struct Open<'a>(&'a FrameGate);

impl Drop for Open<'_> {
    fn drop(&mut self) {
        self.0.lock().open -= 1;
        self.0.changed.notify_all();
    }
}

impl FrameGate {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    // Wait on the gate's state until `done` holds or `deadline` passes.
    fn wait_until(
        &self,
        deadline: Option<Instant>,
        mut done: impl FnMut(&State) -> bool,
    ) -> MutexGuard<'_, State> {
        let mut state = self.lock();
        while !done(&state) {
            state = match deadline {
                None => self
                    .changed
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner),
                Some(deadline) => {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        break;
                    }
                    self.changed
                        .wait_timeout(state, left)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0
                }
            };
        }
        state
    }

    /// The run loop, before a frame: wait until a frame is asked for, a call is
    /// in flight, or the session is over.
    pub(crate) fn pass(&self) {
        {
            let mut state = self.lock();
            state.reached += 1;
        }
        self.changed.notify_all();
        let mut state = self.wait_until(None, |state| {
            state.ended || state.open > 0 || state.demand > 0
        });
        state.demand = state.demand.saturating_sub(1);
        state.passed += 1;
    }

    /// Wait until the run loop first reaches the gate, which is once the app
    /// has started. False when the session ended first.
    pub(crate) fn ready(&self) -> bool {
        self.wait_until(None, |state| state.ended || state.reached > 0)
            .reached
            > 0
    }

    /// Let frames draw freely while the returned guard lives.
    pub(crate) fn open(&self) -> Open<'_> {
        self.lock().open += 1;
        self.changed.notify_all();
        Open(self)
    }

    /// Ask for `count` more frames and wait until they have finished, failing
    /// when the session ends or `timeout` passes first. Frames asked for
    /// before these draw first, so the wait covers every frame still owed.
    pub(crate) fn draw(&self, count: u64, timeout: Duration) -> Result<(), String> {
        let target = {
            let mut state = self.lock();
            state.demand += count;
            state.passed + state.demand
        };
        self.changed.notify_all();
        let state = self.wait_until(Some(Instant::now() + timeout), |state| {
            state.ended || state.reached > target
        });
        if state.reached > target {
            Ok(())
        } else if state.ended {
            Err("the app stopped running".into())
        } else {
            Err(format!("{count} frames did not draw within {timeout:?}"))
        }
    }

    /// Let frames draw freely until the session ends, failing when `timeout`
    /// passes first.
    pub(crate) fn until_ended(&self, timeout: Duration) -> Result<(), String> {
        let _drawing = self.open();
        if self
            .wait_until(Some(Instant::now() + timeout), |state| state.ended)
            .ended
        {
            Ok(())
        } else {
            Err(format!("the app was still running after {timeout:?}"))
        }
    }

    /// Whether the session is over.
    pub(crate) fn ended(&self) -> bool {
        self.lock().ended
    }

    /// End the session: the run loop no longer waits, and the driver's waits
    /// return.
    pub(crate) fn end(&self) {
        self.lock().ended = true;
        self.changed.notify_all();
    }
}

/// The gate as the last of a session's frame hooks.
pub(crate) struct GateHook(pub(crate) std::sync::Arc<FrameGate>);

impl FrameHook for GateHook {
    fn tick(&mut self, _world: &mut World) {
        self.0.pass();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    const LONG: Duration = Duration::from_secs(10);

    // Stand in for the run loop: pass the gate and count each frame after it,
    // until the gate ends.
    fn run_loop(gate: &Arc<FrameGate>, drawn: &Arc<AtomicU64>) -> std::thread::JoinHandle<()> {
        let gate = Arc::clone(gate);
        let drawn = Arc::clone(drawn);
        std::thread::spawn(move || {
            loop {
                gate.pass();
                if gate.lock().ended {
                    break;
                }
                drawn.fetch_add(1, Ordering::SeqCst);
            }
        })
    }

    #[test]
    fn frames_draw_only_when_asked_for_and_are_finished_when_the_draw_returns() {
        let gate = Arc::new(FrameGate::default());
        let drawn = Arc::new(AtomicU64::new(0));
        let main = run_loop(&gate, &drawn);

        assert!(gate.ready());
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(drawn.load(Ordering::SeqCst), 0, "nothing asked for yet");

        gate.draw(3, LONG).expect("three frames");
        assert_eq!(drawn.load(Ordering::SeqCst), 3);
        gate.draw(2, LONG).expect("two more");
        assert_eq!(drawn.load(Ordering::SeqCst), 5);

        gate.end();
        main.join().expect("the loop ends with the gate");
    }

    #[test]
    fn an_open_call_lets_frames_draw_until_it_closes() {
        let gate = Arc::new(FrameGate::default());
        let drawn = Arc::new(AtomicU64::new(0));
        let main = run_loop(&gate, &drawn);
        assert!(gate.ready());

        {
            let _call = gate.open();
            let started = drawn.load(Ordering::SeqCst);
            let deadline = Instant::now() + LONG;
            while drawn.load(Ordering::SeqCst) < started + 3 {
                assert!(Instant::now() < deadline, "frames drew while open");
                std::thread::yield_now();
            }
        }
        // At most the frame already let through finishes after the close.
        let closed = drawn.load(Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(20));
        assert!(drawn.load(Ordering::SeqCst) <= closed + 1);

        gate.end();
        main.join().expect("the loop ends with the gate");
    }

    #[test]
    fn draws_asked_for_at_once_each_wait_for_every_frame_owed() {
        let gate = Arc::new(FrameGate::default());
        let drawn = Arc::new(AtomicU64::new(0));
        let main = run_loop(&gate, &drawn);
        assert!(gate.ready());

        let at_return: Vec<u64> = std::thread::scope(|scope| {
            let mut draws = Vec::new();
            for _ in 0..4 {
                draws.push(scope.spawn(|| {
                    gate.draw(1, LONG).expect("a frame");
                    drawn.load(Ordering::SeqCst)
                }));
            }
            draws.into_iter().map(|d| d.join().expect("draw")).collect()
        });
        assert_eq!(drawn.load(Ordering::SeqCst), 4, "one frame per request");
        assert!(at_return.contains(&4), "the last waiter saw all four");

        gate.end();
        main.join().expect("the loop ends with the gate");
    }

    #[test]
    fn a_draw_finishes_while_a_call_holds_the_gate_open() {
        let gate = Arc::new(FrameGate::default());
        let drawn = Arc::new(AtomicU64::new(0));
        let main = run_loop(&gate, &drawn);
        assert!(gate.ready());

        let call = gate.open();
        gate.draw(2, LONG).expect("frames drew beside the call");
        drop(call);

        gate.end();
        main.join().expect("the loop ends with the gate");
    }

    #[test]
    fn ending_releases_a_waiting_run_loop_and_a_waiting_ready() {
        let gate = Arc::new(FrameGate::default());
        let waiting = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || gate.ready())
        };
        std::thread::sleep(Duration::from_millis(20));
        gate.end();
        assert!(!waiting.join().expect("ready returned"));

        let gate = Arc::new(FrameGate::default());
        let parked = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || gate.pass())
        };
        assert!(gate.ready(), "the loop reached the gate");
        gate.end();
        parked.join().expect("the pass returned");
    }

    #[test]
    fn until_ended_draws_frames_and_times_out_while_the_app_runs() {
        let gate = Arc::new(FrameGate::default());
        let drawn = Arc::new(AtomicU64::new(0));
        let main = run_loop(&gate, &drawn);
        assert!(gate.ready());

        let running = gate.until_ended(Duration::from_millis(30)).unwrap_err();
        assert!(running.contains("still running"), "{running}");
        assert!(
            drawn.load(Ordering::SeqCst) > 0,
            "frames drew while waiting"
        );

        gate.end();
        assert_eq!(gate.until_ended(LONG), Ok(()));
        main.join().expect("the loop ends with the gate");
    }

    #[test]
    fn a_draw_with_no_run_loop_times_out_and_an_ended_one_says_so() {
        let gate = FrameGate::default();
        let timed_out = gate.draw(2, Duration::from_millis(10)).unwrap_err();
        assert!(timed_out.contains("within"), "{timed_out}");

        gate.end();
        assert_eq!(
            gate.draw(1, LONG),
            Err("the app stopped running".to_string())
        );
        assert!(!gate.ready(), "the app never started");
    }
}
