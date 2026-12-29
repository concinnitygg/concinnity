//! A session's child while its app runs: the thread that drives it, reading
//! the server's calls off a queue until the session is closed or ends by
//! itself.

use std::sync::mpsc::Receiver;

use serde_json::{Value, json};

use super::tools::{self, SessionCall};
use super::{Call, Event, Opened, ended, errors_json};
use crate::session::Driver;

// Frames asked of the driver at once. Each batch has the driver's whole time
// limit, so a long step is bounded by its slowest batch and not its length.
pub(super) const STEP_BATCH: u64 = 60;

// What a call is told once the app has stopped with no end to report.
pub(super) const PANICKED: &str = "the app panicked";

/// Why the driving thread is done with the session.
pub(super) enum Done {
    /// This call asked for it to be closed.
    Close(Call),
    /// The server is gone.
    Hangup,
    /// The app ended by itself, before this call when there is one.
    Ended(Option<Call>),
}

// What became of one call.
enum Answered {
    Yes,
    Close(Call),
    Ended(Call),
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

    /// Draw the first frame, and answer with the session's fields once it has
    /// finished.
    pub(super) fn first_frame(&self) -> Result<Value, String> {
        self.explain(self.driver.frames(1).map(|()| self.opened.fields()))
    }

    /// Answer calls until one closes the session or it ends.
    pub(super) fn serve(self) -> Done {
        loop {
            let event = self.events.recv();
            let over = self.driver.stopped();
            match event {
                Ok(Event::Hangup) | Err(_) => return Done::Hangup,
                Ok(Event::Call(call)) if over => return Done::Ended(Some(call)),
                Ok(Event::Wake) if over => return Done::Ended(None),
                Ok(Event::Wake) => {}
                Ok(Event::Call(call)) => match self.answer(call) {
                    Answered::Yes => {}
                    Answered::Close(call) => return Done::Close(call),
                    Answered::Ended(call) => return Done::Ended(Some(call)),
                },
            }
        }
    }

    // Answer one call, or hand back one that closes the session or failed as
    // the app ended under it.
    fn answer(&self, mut call: Call) -> Answered {
        let arguments = std::mem::take(&mut call.arguments);
        let Some(tool) = tools::find(&call.name) else {
            let reply = self.driver.call_with(&call.name, arguments);
            return self.reply(call, reply);
        };
        let reply = match (tool.arguments(arguments), tool.run) {
            (Err(e), _) => Err(e),
            (Ok(_), SessionCall::Close) => return Answered::Close(call),
            (Ok(_), SessionCall::Open | SessionCall::Restart) => {
                Err(format!("{}: the server answers it", tool.name))
            }
            (Ok(_), SessionCall::Status) => Ok(self.status()),
            (Ok(args), SessionCall::Step) => tools::frames(args).and_then(|count| self.step(count)),
        };
        self.reply(call, reply)
    }

    // Answer `call` with `reply`, unless it failed as the app ended, which the
    // call is told once the end is known.
    fn reply(&self, call: Call, reply: Result<Value, String>) -> Answered {
        if reply.is_err() && self.driver.stopped() {
            return Answered::Ended(call);
        }
        call.answer(reply);
        Answered::Yes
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
            Some(end) => ended(&end.to_string()),
            None if self.driver.stopped() => PANICKED.to_string(),
            None => e,
        })
    }
}
