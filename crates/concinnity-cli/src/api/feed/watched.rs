//! An executor that reports to the feed every call it carries out, and every
//! client that greets it, before handing them on.

use std::time::Instant;

use serde_json::{Map, Value};

use super::super::transport::server::{Executor, Reply};
use super::{Event, Feed, Source, now};

/// `execute`, with each call reported as made by `source`.
pub(in crate::api) struct Watched<E> {
    execute: E,
    source: Source,
    feed: Feed,
}

impl<E> Watched<E> {
    pub(in crate::api) fn new(execute: E, source: Source, feed: Feed) -> Self {
        Self {
            execute,
            source,
            feed,
        }
    }
}

impl<E: Executor> Executor for Watched<E> {
    fn call(&self, name: &str, arguments: Map<String, Value>, reply: Reply) {
        let id = self.feed.next_call();
        self.feed.publish(&Event::Call {
            id,
            source: self.source,
            name,
            arguments: &arguments,
            at: now(),
        });
        let feed = self.feed.clone();
        let started = Instant::now();
        let reported = Reply::new(move |result| {
            feed.publish(&Event::answer(id, &result, started.elapsed()));
            reply.send(result);
        });
        self.execute.call(name, arguments, reported);
    }

    fn initialized(&self, client: &Value) {
        self.feed.publish(&Event::Client {
            name: client["name"].as_str().unwrap_or("an unnamed client"),
            version: client["version"].as_str().unwrap_or_default(),
            at: now(),
        });
        self.execute.initialized(client);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;

    use serde_json::json;

    use super::*;
    use crate::api::transport::tools::text_result;

    struct Echo;

    impl Executor for Echo {
        fn call(&self, name: &str, _arguments: Map<String, Value>, reply: Reply) {
            reply.send(text_result(
                &json!({ "ok": true, "name": name }).to_string(),
                false,
            ));
        }
    }

    fn events(feed: &Feed) -> Vec<Value> {
        let subscription = feed.subscribe();
        subscription
            .backlog
            .iter()
            .map(|text| serde_json::from_str(text).unwrap())
            .collect()
    }

    #[test]
    fn a_call_is_reported_when_made_and_when_answered() {
        let feed = Feed::default();
        let watched = Watched::new(Echo, Source::Ui, feed.clone());
        let (sender, replies) = channel();
        let mut arguments = Map::new();
        arguments.insert("frames".to_string(), json!(2));
        watched.call(
            "session-step",
            arguments,
            Reply::new(move |result| sender.send(result).unwrap()),
        );

        assert_eq!(replies.recv().unwrap()["isError"], json!(false));
        let [call, answer] = events(&feed).try_into().unwrap();
        assert_eq!(
            (
                &call["kind"],
                &call["source"],
                &call["name"],
                &call["arguments"]
            ),
            (
                &json!("call"),
                &json!("ui"),
                &json!("session-step"),
                &json!({ "frames": 2 })
            )
        );
        assert_eq!(answer["kind"], "answer");
        assert_eq!(answer["id"], call["id"]);
        assert_eq!(answer["reply"]["name"], "session-step");
    }

    #[test]
    fn a_client_that_greets_is_reported() {
        let feed = Feed::default();
        let watched = Watched::new(Echo, Source::Mcp, feed.clone());
        watched.initialized(&json!({ "name": "claude-code", "version": "2.1" }));
        watched.initialized(&Value::Null);
        let [named, unnamed] = events(&feed).try_into().unwrap();
        assert_eq!(
            (&named["name"], &named["version"]),
            (&json!("claude-code"), &json!("2.1"))
        );
        assert_eq!(unnamed["name"], "an unnamed client");
    }
}
