//! The gate an in-process session's run loop waits at, so frames draw only
//! when the driver asks for them.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use concinnity_engine::ecs::World;
use concinnity_engine::shutdown::ShutdownToken;

use super::spec::SessionEnd;
use crate::frame_hook::FrameHook;

// How often a run loop waiting at the gate looks for a shutdown.
const SHUTDOWN_POLL: Duration = Duration::from_millis(100);

#[derive(Default)]
struct State {
    // Frames asked for and not yet let through.
    demand: u64,
    // Calls in flight, during which frames draw freely so their jobs run.
    open: usize,
    // Frames draw without being asked for, for the session's whole life.
    free: bool,
    // How often the run loop reached the gate, and how often it went on. A
    // frame let through as the n-th has finished once the loop reaches the
    // gate an (n+1)-th time.
    reached: u64,
    passed: u64,
    // The session is over: nothing waits at the gate again.
    ended: bool,
    // The driver ended it, while the app was still meant to run.
    closed: bool,
    // How the app ended, once it has.
    end: Option<SessionEnd>,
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
    /// A gate that never holds the run loop, so frames draw as a run's do.
    pub(crate) fn free() -> Self {
        let gate = Self::default();
        gate.lock().free = true;
        gate
    }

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
    /// in flight, the session is over, or the app is told to shut down.
    pub(crate) fn pass(&self, shutdown: &ShutdownToken) {
        {
            let mut state = self.lock();
            state.reached += 1;
        }
        self.changed.notify_all();
        // Ctrl+C cancels the token and notifies nobody, so a waiting loop looks.
        let go = |state: &State| {
            state.ended
                || state.free
                || state.open > 0
                || state.demand > 0
                || shutdown.is_canceled()
        };
        let mut state = loop {
            let state = self.wait_until(Some(Instant::now() + SHUTDOWN_POLL), go);
            if go(&state) {
                break state;
            }
        };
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

    /// How many frames have finished.
    pub(crate) fn drawn(&self) -> u64 {
        self.lock().reached.saturating_sub(1)
    }

    /// How the app ended, once it has.
    pub(crate) fn end_reason(&self) -> Option<SessionEnd> {
        self.lock().end.clone()
    }

    /// The app has ended, as `end`: what [`end`](Self::end) does, with the
    /// reason in place before any wait returns.
    pub(crate) fn finish(&self, end: SessionEnd) {
        {
            let mut state = self.lock();
            state.ended = true;
            state.end = Some(end);
        }
        self.changed.notify_all();
    }

    /// Whether the session is over.
    pub(crate) fn ended(&self) -> bool {
        self.lock().ended
    }

    /// Whether the driver closed the session.
    pub(crate) fn closed(&self) -> bool {
        self.lock().closed
    }

    /// The driver is done with an app that was still meant to run: what
    /// [`end`](Self::end) does, with the session closed.
    pub(crate) fn close(&self) {
        {
            let mut state = self.lock();
            state.ended = true;
            state.closed = true;
        }
        self.changed.notify_all();
    }

    /// End the session: the run loop no longer waits, and the driver's waits
    /// return.
    pub(crate) fn end(&self) {
        self.lock().ended = true;
        self.changed.notify_all();
    }
}

/// The gate as the last of a session's frame hooks.
pub(crate) struct GateHook {
    pub(crate) gate: std::sync::Arc<FrameGate>,
    pub(crate) shutdown: ShutdownToken,
}

impl FrameHook for GateHook {
    fn tick(&mut self, _world: &mut World) {
        self.gate.pass(&self.shutdown);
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
                gate.pass(&ShutdownToken::new());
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
    fn a_free_gate_draws_unasked_and_a_draw_on_it_still_waits() {
        let gate = Arc::new(FrameGate::free());
        let drawn = Arc::new(AtomicU64::new(0));
        let main = run_loop(&gate, &drawn);
        assert!(gate.ready());

        let deadline = Instant::now() + LONG;
        while drawn.load(Ordering::SeqCst) < 3 {
            assert!(Instant::now() < deadline, "frames drew unasked");
            std::thread::yield_now();
        }
        let before = drawn.load(Ordering::SeqCst);
        gate.draw(2, LONG).expect("two frames");
        assert!(drawn.load(Ordering::SeqCst) >= before + 2);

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
            std::thread::spawn(move || gate.pass(&ShutdownToken::new()))
        };
        assert!(gate.ready(), "the loop reached the gate");
        gate.end();
        parked.join().expect("the pass returned");
    }

    #[test]
    fn a_canceled_app_leaves_the_gate() {
        let gate = Arc::new(FrameGate::default());
        let shutdown = ShutdownToken::new();
        let parked = {
            let (gate, shutdown) = (Arc::clone(&gate), shutdown.clone());
            std::thread::spawn(move || gate.pass(&shutdown))
        };
        assert!(gate.ready());
        shutdown.cancel();
        parked.join().expect("the pass returned");
        assert!(!gate.ended());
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

    #[test]
    fn a_finished_app_releases_a_wait_with_its_reason_in_place() {
        let gate = Arc::new(FrameGate::default());
        let waiting = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || (gate.draw(1, LONG), gate.end_reason()))
        };
        gate.finish(SessionEnd::WindowClosed);
        let (drawn, end) = waiting.join().expect("the draw returned");
        assert!(drawn.is_err());
        assert_eq!(end, Some(SessionEnd::WindowClosed));
        assert_eq!(gate.drawn(), 0);
    }
}
