//! The open session as the host carries it: its child from the start of its
//! open, through the calls forwarded to it and any stop, to its end.

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::time::{Duration, Instant};

use concinnity_engine::protocol::SimTiming;
use serde_json::{Map, Value, json};

use super::child::health::{State, Step, Stop};
use super::child::{STOPPED, Supervised};
use super::running::STEP_BATCH;
use super::tools::Asked;
use super::{Call, Pace, Past, closed, doing, ended, errors_json, subject};
use crate::api::verbs::play;
use crate::session::FRAME_TIMEOUT;
use crate::status::Reporter;

/// How long a child whose session ended has to exit before it is killed.
pub(super) const LEAVING: Duration = Duration::from_secs(5);

// How many lines of a crashed child's stderr a report keeps.
const STDERR_TAIL: usize = 50;

// What a call is told while a stop is under way.
const STOPPING: &str = "the session is stopping";

// What a restart is told once a close calls it off.
const RESTART_STOPPED: &str = "the restart was stopped; call session-open to start another";

/// The session in a child, from its start to its end.
pub(super) struct Live {
    child: Supervised,
    asked: Asked,
    // The status run of the open, which the session's end closes.
    status: Reporter,
    // What the session opened on, once its first frame has drawn.
    fields: Option<Value>,
    // The call that opened it, answered once it has drawn.
    opening: Option<Call>,
    // Calls made while it opens, forwarded once it has.
    held: VecDeque<Call>,
    stopping: Option<Stopping>,
    // The state and the limits that hold it the feed was last told.
    told: (State, Vec<String>),
}

// A stop under way, and the calls waiting on it.
struct Stopping {
    stop: Stop,
    // Each answered with how the session ended.
    waiting: Vec<Call>,
    // A restart, which opens the session again once it has stopped.
    reopen: Option<Call>,
}

/// What became of the live session.
pub(super) enum Settled {
    /// It goes on: whether its state or what caps it changed, and the calls
    /// held while it opened, to forward now.
    Live { told: bool, released: Vec<Call> },
    /// It is over, as `finish` reports.
    Over(Ending),
}

/// A session that is over.
pub(super) struct Over {
    pub(super) child: Supervised,
    pub(super) outcome: Outcome,
    /// A restart to open now.
    pub(super) reopen: Option<Call>,
}

/// What a session that is over leaves to report.
pub(super) enum Outcome {
    /// Kept until a close reads it.
    Kept(Past),
    /// Reported to the calls that stopped it, as this report.
    Reported(Value),
    /// Nothing: it never opened, and the last report stays.
    Failed,
}

impl Live {
    pub(super) fn new(child: Supervised, asked: Asked, opening: Call, status: Reporter) -> Self {
        Self {
            child,
            asked,
            status,
            fields: None,
            opening: Some(opening),
            held: VecDeque::new(),
            stopping: None,
            told: (State::Starting, Vec::new()),
        }
    }

    /// Whether its open has not yet been answered.
    pub(super) fn opening(&self) -> bool {
        self.opening.is_some()
    }

    pub(super) fn already_open(&self) -> String {
        let on = self
            .fields
            .as_ref()
            .and_then(|fields| fields["world"].as_str())
            .map_or_else(
                || self.asked.spec.project.display().to_string(),
                str::to_string,
            );
        format!("a session is already open on {on}; call session-close first")
    }

    /// Hand `call` to the child, once it has opened. A step of `frames`, like
    /// a play, has the time of each batch it draws in.
    pub(super) fn forward(&mut self, call: Call, frames: Option<u64>, now: Instant) {
        if self.stopping.is_some() {
            return call.answer(Err(STOPPING.to_string()));
        }
        if self.fields.is_none() {
            return self.held.push_back(call);
        }
        let rate = self.asked.spec.launch.fixed_frame_rate;
        let timeout = time_for(&call.name, &call.arguments, frames, rate);
        let deadline = now.checked_add(timeout).unwrap_or(now + FRAME_TIMEOUT);
        let Call {
            name,
            arguments,
            reply,
            ..
        } = call;
        self.child.call(&name, arguments, reply, deadline);
    }

    /// Stop the session, answering `call` once it has. A restart under way is
    /// called off.
    pub(super) fn close(&mut self, call: Call, now: Instant) {
        self.stop(now);
        if let Some(stopping) = &mut self.stopping {
            stopping.waiting.push(call);
            if let Some(restart) = stopping.reopen.take() {
                restart.answer(Err(RESTART_STOPPED.to_string()));
            }
        }
    }

    /// Stop the session, then open it again, answering `call` as an open does.
    pub(super) fn restart(&mut self, call: Call, now: Instant) {
        if self.stopping.is_some() {
            return call.answer(Err(STOPPING.to_string()));
        }
        self.stop(now);
        if let Some(stopping) = &mut self.stopping {
            stopping.reopen = Some(call);
        }
    }

    /// Ask the session to close, unless a stop is already under way.
    pub(super) fn stop(&mut self, now: Instant) {
        if self.stopping.is_none() {
            self.child.ask_close();
            self.stopping = Some(Stopping {
                stop: Stop::asked(now),
                waiting: Vec::new(),
                reopen: None,
            });
        }
    }

    /// Fail the calls held while the session opens.
    pub(super) fn fail_held(&mut self, error: &str) {
        for call in self.held.drain(..) {
            call.answer(Err(error.to_string()));
        }
    }

    /// The session as `session-status` reports it at `now`.
    pub(super) fn status(&self, now: Instant) -> Value {
        let spec = &self.asked.spec;
        let pace = Pace::of(spec);
        let mut status = self.fields.clone().unwrap_or_else(|| {
            let mut status = json!({
                "play": pace != Pace::Gated,
                "bench": pace == Pace::Bench,
            });
            self.asked.tell(&mut status);
            status
        });
        status["open"] = json!(true);
        status["state"] = json!(self.child.state(now));
        status["pid"] = json!(self.child.pid());
        if self.fields.is_some() {
            status["frame"] = json!(self.child.frame());
            status["errors"] = errors_json(&self.child.errors());
            status["capped"] = json!(self.child.capped());
        }
        status
    }

    /// Carry the session along at `now`: hand out its open, finish it once it
    /// is over, and take the next step of a stop.
    pub(super) fn settle(&mut self, now: Instant) -> Settled {
        self.child.expire(now);
        let mut released = Vec::new();
        let mut failed = None;
        if self.fields.is_none()
            && let Some(opened) = self.child.take_opened()
        {
            match opened {
                Ok(fields) => released = self.opened(fields),
                Err(e) => failed = Some(e),
            }
        }
        if let Some(over) = self.over(failed) {
            return Settled::Over(over);
        }
        if let Some(stopping) = &mut self.stopping {
            match stopping.stop.due(now) {
                Some(Step::CloseInput) => self.child.close_input(),
                Some(Step::Kill) => self.child.kill(),
                None => {}
            }
        }
        let tell = (self.child.state(now), self.child.capped());
        let told = self.told != tell;
        self.told = tell;
        Settled::Live { told, released }
    }

    // The session drew its first frame: answer the open with what it opened
    // on, and hand back the calls held meanwhile.
    fn opened(&mut self, mut fields: Value) -> Vec<Call> {
        self.asked.tell(&mut fields);
        self.status.done(&doing(&self.asked));
        if let Some(opening) = self.opening.take() {
            opening.answer(Ok(fields.clone()));
        }
        self.fields = Some(fields);
        self.held.drain(..).collect()
    }

    // How the session ended, once it has: its child said, or exited, or the
    // open failed with `failed`.
    fn over(&self, failed: Option<String>) -> Option<Ending> {
        if let Some(ended) = self.child.ended() {
            return Some(Ending::Past(Past {
                asked: Box::new(self.asked.clone()),
                end: ended.end,
                errors: ended.errors,
                crashed: false,
                exit: None,
                stderr: Vec::new(),
            }));
        }
        if let Some(error) = failed {
            return Some(Ending::Failed(error));
        }
        let exit = self.child.exit()?;
        let crashed = self.child.crashed();
        let end = if crashed {
            format!("the app crashed: {}", exit.reason())
        } else {
            STOPPED.to_string()
        };
        Some(Ending::Past(Past {
            asked: Box::new(self.asked.clone()),
            end,
            errors: self.child.errors(),
            crashed,
            exit: Some(exit),
            stderr: self.child.stderr_tail(STDERR_TAIL),
        }))
    }

    /// Answer every call still waiting on the session with how it ended.
    pub(super) fn finish(mut self, ending: Ending) -> Over {
        let (error, report) = match &ending {
            Ending::Past(past) => {
                let error = if self.opening.is_some() {
                    match past.exit {
                        Some(exit) if past.crashed => {
                            format!("the session crashed while opening: {}", exit.reason())
                        }
                        Some(_) => "the session was stopped before it opened".to_string(),
                        None => ended(&past.end),
                    }
                } else {
                    ended(&past.end)
                };
                (error, past.report())
            }
            Ending::Failed(error) => (error.clone(), closed(error, &[])),
        };
        if let Some(opening) = self.opening.take() {
            self.status.failed(&error);
            opening.answer(Err(error.clone()));
        } else if let Ending::Past(past) = &ending {
            // The line that says it plays would otherwise stay the latest.
            if past.crashed {
                self.status.failed(&past.end);
            } else {
                self.status
                    .done(&format!("Stopped {}", subject(&self.asked)));
            }
        }
        self.fail_held(&error);
        let stopping = self.stopping.take();
        let how = stopping.as_ref().map(|stopping| stopping.stop.how());
        let (waiting, reopen) = stopping.map_or((Vec::new(), None), |s| (s.waiting, s.reopen));
        let reported = !waiting.is_empty() || reopen.is_some();
        let mut report = report;
        if let Some(how) = how {
            report["stop"] = json!(how);
        }
        for call in waiting {
            call.answer(Ok(report.clone()));
        }
        let outcome = match ending {
            _ if reported => Outcome::Reported(report),
            Ending::Past(past) => Outcome::Kept(past),
            Ending::Failed(_) => Outcome::Failed,
        };
        Over {
            child: self.child,
            outcome,
            reopen,
        }
    }
}

/// How a session ended.
pub(super) enum Ending {
    /// It ran, and this is its report.
    Past(Past),
    /// Its open failed, and why.
    Failed(String),
}

// How long the verb `name` has to answer in a session that steps `rate` frames
// a second: a whole time limit for each batch of the frames it draws, whether
// it is a step of `frames` or plays for a while.
fn time_for(
    name: &str,
    arguments: &Map<String, Value>,
    frames: Option<u64>,
    rate: Option<NonZeroU32>,
) -> Duration {
    let rate = rate.unwrap_or(SimTiming::TICK_RATE);
    let played = || (name == play::PLAY).then(|| play::frames(arguments, rate));
    let batches = frames
        .or_else(played)
        .map_or(1, |frames| frames.div_ceil(STEP_BATCH).max(1));
    FRAME_TIMEOUT.saturating_mul(u32::try_from(batches).unwrap_or(u32::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_play_has_the_time_of_a_step_of_as_many_frames() {
        let time = |name, asked: Value, frames, rate| {
            time_for(
                name,
                asked.as_object().unwrap(),
                frames,
                NonZeroU32::new(rate),
            )
        };
        let step = |frames| time("session-step", json!({}), Some(frames), 60);
        let play = |seconds, rate| time("play", json!({ "seconds": seconds }), None, rate);
        assert_eq!(play(30.0, 60), step(1800));
        assert_eq!(play(30.0, 120), step(3600));
        assert!(step(1800) > step(60));
        assert_eq!(play(0.1, 60), FRAME_TIMEOUT);
        // What the verb refuses is given no more than its longest play.
        assert_eq!(play(1e30, 60), step(1800));
        assert_eq!(
            time("state", json!({ "seconds": 30.0 }), None, 60),
            FRAME_TIMEOUT
        );
    }
}
