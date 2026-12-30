//! What the server tells the UI as it happens: the session opening and closing,
//! the log, the status of long tasks, and changes to the settings and the
//! projects. Each event goes to
//! every subscriber, numbered in the order it was published, and the most
//! recent are kept for one that subscribes later.
//!
//!   event    the events, as each subscriber reads them

mod event;

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

pub use event::Event;
pub(crate) use event::now;

use crate::status::Reporter;

// How many events a new subscriber is handed first, and at most how many bytes
// they hold.
const BACKLOG: usize = 1000;
const BACKLOG_BYTES: usize = 4 << 20;

// How many events wait for a subscriber before it is dropped as too slow.
const QUEUE: usize = 1024;

/// One event, as JSON.
pub type Text = Arc<str>;

/// The events, handed to everything that subscribed. Copies share them.
#[derive(Clone, Default)]
pub struct Feed(Arc<Mutex<Hub>>);

#[derive(Default)]
struct Hub {
    backlog: VecDeque<Text>,
    backlog_bytes: usize,
    // Each under the number its subscription carries.
    subscribers: Vec<(u64, SyncSender<Text>)>,
    subscribed: u64,
    published: u64,
    // The number of the last event that reported state the page also reads.
    state: u64,
    // The number of the last run status lines were reported for.
    runs: u64,
}

// An event as a subscriber reads it: its number, then its own fields.
#[derive(serde::Serialize)]
struct Numbered<'e, 'a> {
    seq: u64,
    #[serde(flatten)]
    event: &'e Event<'a>,
}

/// What a subscriber is handed: the events kept from before, then each new one.
pub struct Subscription {
    /// Its number, which [`Feed::unsubscribe`] takes.
    pub id: u64,
    /// The events kept from before, oldest first.
    pub backlog: Vec<Text>,
    /// Each new one.
    pub events: Receiver<Text>,
}

impl Feed {
    /// Hand `event` to every subscriber. One that has fallen too far behind is
    /// dropped, and finds its events end.
    pub fn publish(&self, event: &Event<'_>) {
        // Numbered under the lock, so subscribers read the numbers in order.
        let mut hub = self.lock();
        let seq = hub.published + 1;
        let text: Text = match serde_json::to_string(&Numbered { seq, event }) {
            Ok(text) => text.into(),
            // An event is plain data; it cannot fail to serialize.
            Err(_) => return,
        };
        hub.published = seq;
        if event.reports_state() {
            hub.state = seq;
        }
        hub.keep(Arc::clone(&text));
        hub.subscribers.retain(
            |(_, subscriber)| match subscriber.try_send(Arc::clone(&text)) {
                Ok(()) => true,
                Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => false,
            },
        );
    }

    /// The events kept so far, and each one published from now on.
    pub fn subscribe(&self) -> Subscription {
        let (sender, events) = sync_channel(QUEUE);
        let mut hub = self.lock();
        hub.subscribed += 1;
        let id = hub.subscribed;
        hub.subscribers.push((id, sender));
        Subscription {
            id,
            backlog: hub.backlog.iter().cloned().collect(),
            events,
        }
    }

    /// End the subscription numbered `id`: its events end after those already
    /// waiting for it.
    pub fn unsubscribe(&self, id: u64) {
        self.lock().subscribers.retain(|(kept, _)| *kept != id);
    }

    /// The number of the last event that reported the session, the settings,
    /// the projects or the export. Those read after this are at least as new as every event
    /// numbered up to it.
    pub(crate) fn state_seq(&self) -> u64 {
        self.lock().state
    }

    /// A reporter whose lines this feed carries as the status of a new run.
    pub(crate) fn reporter(&self) -> Reporter {
        self.numbered_reporter().1
    }

    /// [`reporter`](Self::reporter), with the number of the run its lines carry.
    pub(crate) fn numbered_reporter(&self) -> (u64, Reporter) {
        let run = {
            let mut hub = self.lock();
            hub.runs += 1;
            hub.runs
        };
        let feed = self.clone();
        let reporter = Reporter::new(move |status| {
            feed.publish(&Event::Status {
                run,
                line: status.line,
                progress: status.progress,
                state: status.state,
                at: now(),
            });
        });
        (run, reporter)
    }

    fn lock(&self) -> MutexGuard<'_, Hub> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Hub {
    // Keep `text` for later subscribers, letting the oldest go past either cap.
    fn keep(&mut self, text: Text) {
        self.backlog_bytes += text.len();
        self.backlog.push_back(text);
        while self.backlog.len() > BACKLOG || self.backlog_bytes > BACKLOG_BYTES {
            let Some(oldest) = self.backlog.pop_front() else {
                break;
            };
            self.backlog_bytes -= oldest.len();
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    fn settings(port: u16) -> Event<'static> {
        Event::Settings {
            values: json!({ "port": port }),
        }
    }

    fn port(text: &Text) -> Value {
        serde_json::from_str::<Value>(text).unwrap()["values"]["port"].clone()
    }

    #[test]
    fn a_subscriber_gets_what_was_kept_and_then_each_new_event() {
        let feed = Feed::default();
        feed.publish(&settings(1));
        let subscription = feed.subscribe();
        feed.publish(&settings(2));
        let kept: Vec<Value> = subscription.backlog.iter().map(port).collect();
        assert_eq!(kept, [json!(1)]);
        assert_eq!(port(&subscription.events.try_recv().unwrap()), json!(2));
        assert!(subscription.events.try_recv().is_err());
    }

    #[test]
    fn only_the_most_recent_events_are_kept() {
        let feed = Feed::default();
        for n in 0..=BACKLOG {
            feed.publish(&settings(u16::try_from(n).unwrap()));
        }
        let backlog = feed.subscribe().backlog;
        assert_eq!(backlog.len(), BACKLOG);
        assert_eq!(port(&backlog[0]), json!(1));
    }

    #[test]
    fn the_kept_events_fit_in_their_bytes() {
        let feed = Feed::default();
        let large = |n: u8| Event::Settings {
            values: json!({ "port": n, "pad": "x".repeat(BACKLOG_BYTES / 3) }),
        };
        for n in 0..4 {
            feed.publish(&large(n));
        }
        let backlog = feed.subscribe().backlog;
        let ports: Vec<Value> = backlog.iter().map(port).collect();
        assert_eq!(ports, [json!(2), json!(3)]);
        assert_eq!(
            feed.lock().backlog_bytes,
            backlog.iter().map(|text| text.len()).sum::<usize>()
        );
        feed.publish(&Event::Settings {
            values: json!("x".repeat(BACKLOG_BYTES)),
        });
        assert!(feed.subscribe().backlog.is_empty(), "too large to keep");
    }

    #[test]
    fn a_subscriber_that_falls_behind_or_leaves_is_dropped() {
        let feed = Feed::default();
        let slow = feed.subscribe();
        let gone = feed.subscribe();
        drop(gone.events);
        for _ in 0..=QUEUE {
            feed.publish(&settings(0));
        }
        assert!(feed.lock().subscribers.is_empty());
        let mut received = 0;
        while slow.events.recv().is_ok() {
            received += 1;
        }
        assert_eq!(received, QUEUE, "its events end once it is dropped");
    }

    #[test]
    fn events_are_numbered_in_the_order_they_are_published() {
        let feed = Feed::default();
        feed.publish(&settings(1));
        feed.publish(&settings(2));
        let backlog = feed.subscribe().backlog;
        let numbers: Vec<Value> = backlog
            .iter()
            .map(|text| serde_json::from_str::<Value>(text).unwrap()["seq"].clone())
            .collect();
        assert_eq!(numbers, [json!(1), json!(2)]);
        let first: Value = serde_json::from_str(&backlog[0]).unwrap();
        assert_eq!(first["kind"], "settings");
    }

    #[test]
    fn each_reporter_is_a_run_of_its_own() {
        let feed = Feed::default();
        let first = feed.reporter();
        let second = feed.reporter();
        first.running("Downloading", None);
        second.done("Installed");
        first.failed("Offline");
        let runs: Vec<(Value, Value)> = feed
            .subscribe()
            .backlog
            .iter()
            .map(|text| {
                let event: Value = serde_json::from_str(text).unwrap();
                (event["run"].clone(), event["state"].clone())
            })
            .collect();
        assert_eq!(
            runs,
            [
                (json!(1), json!("running")),
                (json!(2), json!("done")),
                (json!(1), json!("failed")),
            ]
        );
        assert_eq!(feed.state_seq(), 0, "status is not state the page reads");
    }

    // Log lines leave the state's number alone, so a read of the state is not
    // made again for them.
    #[test]
    fn only_state_events_move_the_state_number() {
        let feed = Feed::default();
        assert_eq!(feed.state_seq(), 0);
        feed.publish(&settings(1));
        assert_eq!(feed.state_seq(), 1);
        feed.publish(&Event::Log {
            level: "INFO",
            target: "t",
            message: "m",
            at: 0,
        });
        assert_eq!(feed.state_seq(), 1);
        let status = json!({ "open": false });
        feed.publish(&Event::Session { status: &status });
        assert_eq!(feed.state_seq(), 3);
        feed.publish(&Event::Projects { folders: &[] });
        assert_eq!(feed.state_seq(), 4);
    }
}
