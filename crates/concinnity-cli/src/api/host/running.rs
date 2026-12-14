//! The host while a session is open: the thread that drives it, reading calls
//! off the host's queue until the session is closed or ends by itself.

use std::sync::mpsc::Receiver;

use serde_json::{Value, json};

use super::tools::{self, SessionCall};
use super::{Call, Event, Opened, ended, errors_json};
use crate::session::Driver;
use crate::status::Reporter;

// Frames asked of the driver at once. Each batch has the driver's whole time
// limit, so a long step is bounded by its slowest batch and not its length.
const STEP_BATCH: u64 = 60;

// What a call is told once the app has stopped with no end to report.
pub(super) const PANICKED: &str = "the app panicked, and the server is ending";

/// Why the driving thread is done with the session.
pub(super) enum Done {
    /// This call asked for it to be closed.
    Close(Call),
    /// The client that spawned the server is gone.
    Hangup,
    /// The app ended by itself, before this call when there is one.
    Ended(Option<Call>),
}

/// One open session, driven from the host's queue.
pub(super) struct Running<'a> {
    driver: &'a Driver,
    opened: &'a Opened,
    events: &'a mut Receiver<Event>,
}

impl<'a> Running<'a> {
    pub(super) fn new(
        driver: &'a Driver,
        opened: &'a Opened,
        events: &'a mut Receiver<Event>,
    ) -> Self {
        Self {
            driver,
            opened,
            events,
        }
    }

    /// Draw the first frame, report it to `status` and answer the call that
    /// opened the session, then answer calls until one closes it or it ends.
    pub(super) fn drive(self, opening: &mut Option<Call>, status: &Reporter) -> Done {
        let drew = self
            .explain(self.driver.frames(1).map(|()| self.opened.fields()))
            .inspect(|_| status.done(&self.opened.doing()))
            .inspect_err(|e| status.failed(e));
        if let Some(opening) = opening.take() {
            opening.answer(drew);
        }
        loop {
            let event = self.events.recv();
            let over = self.driver.stopped();
            match event {
                Ok(Event::Hangup) | Err(_) => return Done::Hangup,
                // The app panicked, which ends the host too once this returns.
                Ok(Event::Call(call)) if over && self.driver.end().is_none() => {
                    call.answer(Err(PANICKED.to_string()));
                    return Done::Ended(None);
                }
                Ok(Event::Call(call)) if over => return Done::Ended(Some(call)),
                Ok(Event::Ended) if over => return Done::Ended(None),
                Ok(Event::Ended) => {}
                Ok(Event::Call(call)) => {
                    if let Some(close) = self.answer(call) {
                        return Done::Close(close);
                    }
                }
            }
        }
    }

    // Answer one call, or hand back one that closes the session.
    fn answer(&self, mut call: Call) -> Option<Call> {
        let arguments = std::mem::take(&mut call.arguments);
        let Some(tool) = tools::find(&call.name) else {
            let reply = self.driver.call_with(&call.name, arguments);
            call.answer(self.explain(reply));
            return None;
        };
        let reply = match (tool.arguments(arguments), tool.run) {
            (Err(e), _) => Err(e),
            (Ok(_), SessionCall::Close) => return Some(call),
            (Ok(_), SessionCall::Open) => Err(format!(
                "a session is already open on {}; call session-close first",
                self.opened.world.display()
            )),
            (Ok(_), SessionCall::Status) => Ok(self.status()),
            (Ok(args), SessionCall::Step) => tools::frames(args).and_then(|count| self.step(count)),
        };
        call.answer(self.explain(reply));
        None
    }

    fn step(&self, count: u64) -> Result<Value, String> {
        let mut left = count;
        while left > 0 {
            let batch = left.min(STEP_BATCH);
            self.driver.frames(batch)?;
            left -= batch;
        }
        Ok(json!({ "frames": count, "frame": self.driver.frames_drawn() }))
    }

    fn status(&self) -> Value {
        let mut status = self.opened.fields();
        status["open"] = json!(true);
        status["frame"] = json!(self.driver.frames_drawn());
        status["errors"] = errors_json(&self.driver.errors());
        status
    }

    // A call that failed because the app ended under it says how it ended.
    fn explain(&self, reply: Result<Value, String>) -> Result<Value, String> {
        reply.map_err(|e| match self.driver.end() {
            Some(end) => ended(&end),
            None if self.driver.stopped() => PANICKED.to_string(),
            None => e,
        })
    }
}
