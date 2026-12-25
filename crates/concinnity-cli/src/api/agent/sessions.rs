//! The host's sessions as the prompt's agents and the page's application cards
//! reach them: the calls the page itself makes, with each
//! answer read back.

use std::sync::Arc;
use std::sync::mpsc::channel;

use serde_json::{Map, Value};

use crate::api::transport::server::{Executor, Reply};

/// Calls the host's tools as the page does, or to open a worker's look.
#[derive(Clone)]
pub(in crate::api) struct Sessions {
    page: Arc<dyn Executor + Send + Sync>,
    look: Arc<dyn Executor + Send + Sync>,
}

impl Sessions {
    /// The host as `page` calls it, and as `look` does, whose sessions it
    /// reports as a look's.
    pub(in crate::api) fn new(
        page: impl Executor + Send + Sync + 'static,
        look: impl Executor + Send + Sync + 'static,
    ) -> Self {
        Self {
            page: Arc::new(page),
            look: Arc::new(look),
        }
    }

    /// A host that is gone, so every call fails.
    #[cfg(test)]
    pub(in crate::api) fn none() -> Self {
        struct Gone;
        impl Executor for Gone {
            fn call(&self, _: &str, _: Map<String, Value>, _: Reply) {}
        }
        Self::new(Gone, Gone)
    }

    /// A host with no session open, and none it opens.
    #[cfg(test)]
    pub(in crate::api) fn idle() -> Self {
        Self::saying(serde_json::json!({ "open": false }))
    }

    /// A host whose `session-status` is `status`, and which opens no session.
    #[cfg(test)]
    pub(in crate::api) fn saying(status: Value) -> Self {
        #[derive(Clone)]
        struct Saying(Value);
        impl Executor for Saying {
            fn call(&self, name: &str, _: Map<String, Value>, reply: Reply) {
                let answer = match name {
                    "session-status" => Ok(self.0.clone()),
                    _ => Err("no session opens here".to_string()),
                };
                reply.send(crate::api::transport::tools::call_result(answer));
            }
        }
        Self::new(Saying(status.clone()), Saying(status))
    }

    /// Call `name` with `arguments` and hand what it answers to `then`, on the
    /// thread that answers.
    pub(super) fn send(
        &self,
        name: &str,
        arguments: Value,
        then: impl FnOnce(Result<Value, String>) + Send + 'static,
    ) {
        call(self.page.as_ref(), name, arguments, then);
    }

    /// Call `name` with `arguments` and wait for its reply fields.
    ///
    /// # Errors
    ///
    /// Why the call failed, or that the host is gone.
    pub(in crate::api) fn ask(&self, name: &str, arguments: Value) -> Result<Value, String> {
        ask(self.page.as_ref(), name, arguments)
    }

    /// Open the session `arguments` ask for as a look's.
    ///
    /// # Errors
    ///
    /// Why it did not open, or that the host is gone.
    pub(super) fn open_look(&self, arguments: Value) -> Result<Value, String> {
        ask(self.look.as_ref(), "session-open", arguments)
    }
}

fn call(
    on: &dyn Executor,
    name: &str,
    arguments: Value,
    then: impl FnOnce(Result<Value, String>) + Send + 'static,
) {
    let arguments = match arguments {
        Value::Object(fields) => fields,
        _ => Map::new(),
    };
    on.call(
        name,
        arguments,
        Reply::new(move |result| then(answer(&result))),
    );
}

fn ask(on: &dyn Executor, name: &str, arguments: Value) -> Result<Value, String> {
    let (sender, answer) = channel();
    call(on, name, arguments, move |reply| drop(sender.send(reply)));
    answer
        .recv()
        .unwrap_or_else(|_| Err("the server is stopping".to_string()))
}

// The fields of a `tools/call` result, or why the call failed.
fn answer(result: &Value) -> Result<Value, String> {
    let text = result["content"][0]["text"].as_str().unwrap_or_default();
    let fields: Value = serde_json::from_str(text).unwrap_or(Value::Null);
    if result["isError"] == true {
        Err(fields["error"].as_str().unwrap_or(text).to_string())
    } else {
        Ok(fields)
    }
}
