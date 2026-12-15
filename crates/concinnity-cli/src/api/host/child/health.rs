//! Whether a session's child is well, and how a stop is carried through, both
//! read against a clock the caller passes in.

use std::time::{Duration, Instant};

use serde::Serialize;

// How long a child may go without a heartbeat, or a session it plays without a
// new frame, before it is not responding.
pub(in crate::api::host) const SILENCE: Duration = Duration::from_secs(5);

// How long a stop waits for the session to end when asked, then once its
// input is closed, before it is killed.
const ASKED: Duration = Duration::from_secs(10);
const INPUT_CLOSED: Duration = Duration::from_secs(5);

/// Where a session stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::api::host) enum State {
    /// Its child is cooking and opening it.
    Starting,
    Running,
    /// Its child stopped saying it is alive, or a session it plays stopped
    /// drawing.
    NotResponding,
    /// A stop is under way.
    Stopping,
    /// It ended, by itself or when asked.
    Ended,
    /// Its child exited without ending it.
    Crashed,
}

/// A live child's heartbeats and frames.
#[derive(Debug, Clone)]
pub(in crate::api::host) struct Health {
    // Whether its frames draw freely, so a stall in them is one in the app.
    plays: bool,
    opened: bool,
    stopping: bool,
    beat: Instant,
    frame: u64,
    moved: Instant,
}

impl Health {
    pub(in crate::api::host) fn new(plays: bool, now: Instant) -> Self {
        Self {
            plays,
            opened: false,
            stopping: false,
            beat: now,
            frame: 0,
            moved: now,
        }
    }

    /// The session drew its first frame.
    pub(in crate::api::host) fn opened(&mut self, now: Instant) {
        self.opened = true;
        self.beat = now;
        self.moved = now;
    }

    /// The child said it is alive, with `frame` frames drawn.
    pub(in crate::api::host) fn beat(&mut self, frame: u64, now: Instant) {
        self.beat = now;
        self.drew(frame, now);
    }

    /// The session has drawn `frame` frames.
    pub(in crate::api::host) fn drew(&mut self, frame: u64, now: Instant) {
        if frame > self.frame {
            self.frame = frame;
            self.moved = now;
        }
    }

    pub(in crate::api::host) fn stopping(&mut self) {
        self.stopping = true;
    }

    /// Whether a stop is under way.
    pub(in crate::api::host) fn is_stopping(&self) -> bool {
        self.stopping
    }

    pub(in crate::api::host) fn frame(&self) -> u64 {
        self.frame
    }

    /// Where the live session stands at `now`.
    pub(in crate::api::host) fn state(&self, now: Instant) -> State {
        let silent = |since: Instant| now.saturating_duration_since(since) >= SILENCE;
        if self.stopping {
            State::Stopping
        } else if !self.opened {
            State::Starting
        } else if silent(self.beat) || (self.plays && silent(self.moved)) {
            State::NotResponding
        } else {
            State::Running
        }
    }
}

/// What a stop does next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::api::host) enum Step {
    /// Close the child's input, which its watchdog takes as the server gone.
    CloseInput,
    Kill,
}

/// A stop under way: asked of the session, then its input closed, then killed.
#[derive(Debug, Clone)]
pub(in crate::api::host) struct Stop {
    asked: Instant,
    input_closed: Option<Instant>,
    killed: bool,
}

impl Stop {
    pub(in crate::api::host) fn asked(now: Instant) -> Self {
        Self {
            asked: now,
            input_closed: None,
            killed: false,
        }
    }

    /// The step due at `now`, each given once.
    pub(in crate::api::host) fn due(&mut self, now: Instant) -> Option<Step> {
        match self.input_closed {
            None if now.saturating_duration_since(self.asked) >= ASKED => {
                self.input_closed = Some(now);
                Some(Step::CloseInput)
            }
            Some(closed)
                if !self.killed && now.saturating_duration_since(closed) >= INPUT_CLOSED =>
            {
                self.killed = true;
                Some(Step::Kill)
            }
            _ => None,
        }
    }

    /// How far the stop had to go: `close`, `input` or `kill`.
    pub(in crate::api::host) fn how(&self) -> &'static str {
        match (self.input_closed, self.killed) {
            (_, true) => "kill",
            (Some(_), false) => "input",
            (None, false) => "close",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(start: Instant, seconds: u64) -> Instant {
        start + Duration::from_secs(seconds)
    }

    #[test]
    fn a_session_starts_then_runs_while_it_beats() {
        let start = Instant::now();
        let mut health = Health::new(false, start);
        assert_eq!(
            health.state(at(start, 60)),
            State::Starting,
            "a cook takes long"
        );
        health.opened(at(start, 60));
        health.beat(1, at(start, 61));
        assert_eq!(health.state(at(start, 65)), State::Running);
        assert_eq!(health.frame(), 1);
    }

    #[test]
    fn a_child_that_stops_beating_is_not_responding_until_it_beats_again() {
        let start = Instant::now();
        let mut health = Health::new(false, start);
        health.opened(start);
        assert_eq!(health.state(at(start, 4)), State::Running);
        assert_eq!(health.state(at(start, 5)), State::NotResponding);
        health.beat(0, at(start, 6));
        assert_eq!(
            health.state(at(start, 6)),
            State::Running,
            "a gated session idles"
        );
    }

    #[test]
    fn a_played_session_that_stops_drawing_is_not_responding() {
        let start = Instant::now();
        let mut health = Health::new(true, start);
        health.opened(start);
        health.beat(10, at(start, 1));
        health.beat(10, at(start, 4));
        assert_eq!(health.state(at(start, 5)), State::Running);
        health.beat(10, at(start, 6));
        assert_eq!(health.state(at(start, 6)), State::NotResponding);
        health.drew(11, at(start, 7));
        assert_eq!(health.state(at(start, 7)), State::Running);
    }

    #[test]
    fn a_stop_is_stopping_whatever_else_holds() {
        let start = Instant::now();
        let mut health = Health::new(true, start);
        health.stopping();
        assert_eq!(health.state(at(start, 30)), State::Stopping);
    }

    #[test]
    fn a_stop_closes_the_input_after_ten_seconds_then_kills_five_later() {
        let start = Instant::now();
        let mut stop = Stop::asked(start);
        assert_eq!(stop.how(), "close");
        assert_eq!(stop.due(at(start, 9)), None);
        assert_eq!(stop.due(at(start, 10)), Some(Step::CloseInput));
        assert_eq!(stop.due(at(start, 11)), None, "once");
        assert_eq!(stop.how(), "input");
        assert_eq!(stop.due(at(start, 14)), None);
        assert_eq!(stop.due(at(start, 15)), Some(Step::Kill));
        assert_eq!(stop.due(at(start, 60)), None);
        assert_eq!(stop.how(), "kill");
    }
}
