//! The MCP server core: the methods this server answers, and what each answers
//! with.
//!
//! `initialize`, `tools/list` and `ping` are answered at once, from what the
//! server was built with. A `tools/call` is handed to the injected executor
//! with the reply to answer it through, so a call that takes a while holds up
//! no other message.

use serde_json::{Map, Value, json};

use super::jsonrpc::{self, INVALID_PARAMS, Incoming, METHOD_NOT_FOUND};
use super::tools;

/// The protocol revision this server speaks, used when the client offers none.
const PROTOCOL_VERSION: &str = "2025-06-18";

/// Revisions this server also answers, kept because a client that offers one of
/// them is told its own version back rather than being asked to downgrade.
const SUPPORTED: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];

const SERVER_NAME: &str = "concinnity";

/// A method failure: the JSON-RPC code and the message to report.
type Failure = (i64, String);

/// Where the result of one `tools/call` goes: back to the client that asked, on
/// the transport it asked over.
pub(in crate::api) struct Reply(Box<dyn FnOnce(Value) + Send>);

impl Reply {
    pub(in crate::api) fn new(send: impl FnOnce(Value) + Send + 'static) -> Self {
        Self(Box::new(send))
    }

    /// Answer with a `tools/call` result.
    pub(in crate::api) fn send(self, result: Value) {
        (self.0)(result);
    }
}

/// How one `tools/call` is carried out, once the server has checked that the
/// tool exists and its arguments are an object.
pub(in crate::api) trait Executor {
    /// Answer through `reply`, now or later, with the call's result, failures
    /// included: a rejected call is an error result, never a protocol error.
    fn call(&self, name: &str, arguments: Map<String, Value>, reply: Reply);

    /// A client introduced itself with `initialize`, naming itself in `client`.
    fn initialized(&self, _client: &Value) {}
}

/// Methods a server answers beside the protocol's own, each at once.
pub(in crate::api) trait Methods {
    /// The result of `method`, why it failed, or `None` when there is no such
    /// method.
    fn answer(&self, method: &str, params: &Value) -> Option<Result<Value, String>>;
}

/// The protocol, over the tools it was built with.
pub(in crate::api) struct Server<E> {
    tools: Vec<Value>,
    execute: E,
    methods: Option<Box<dyn Methods + Send + Sync>>,
}

impl<E: Executor> Server<E> {
    /// A server listing `tools`, each a `tools/list` entry, and handing calls
    /// to them to `execute`.
    pub(in crate::api) fn new(tools: Vec<Value>, execute: E) -> Self {
        Self {
            tools,
            execute,
            methods: None,
        }
    }

    /// This server, also answering `methods`.
    pub(in crate::api) fn with_methods(
        mut self,
        methods: impl Methods + Send + Sync + 'static,
    ) -> Self {
        self.methods = Some(Box::new(methods));
        self
    }

    /// Answer one message through `respond`, which is handed `None` when the
    /// sender expects no reply.
    pub(super) fn handle(
        &self,
        message: &str,
        respond: impl FnOnce(Option<Value>) + Send + 'static,
    ) {
        let (id, method, params) = match jsonrpc::parse(message) {
            Incoming::Call { id, method, params } => (id, method, params),
            Incoming::Invalid { id, code, message } => {
                return respond(Some(jsonrpc::error(&id, code, &message)));
            }
            Incoming::Silent => return respond(None),
        };
        let answered = match method.as_str() {
            "initialize" => {
                self.execute.initialized(&params["clientInfo"]);
                Ok(initialize(&params))
            }
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": self.tools })),
            "tools/call" => match self.requested(&params) {
                Ok((name, arguments)) => {
                    let reply =
                        Reply::new(move |result| respond(Some(jsonrpc::result(&id, result))));
                    return self.execute.call(name, arguments, reply);
                }
                Err(failure) => Err(failure),
            },
            other => match self.methods.as_ref().and_then(|m| m.answer(other, &params)) {
                Some(answered) => answered.map_err(|e| (INVALID_PARAMS, e)),
                None => Err((METHOD_NOT_FOUND, format!("unknown method: {other}"))),
            },
        };
        respond(Some(match answered {
            Ok(result) => jsonrpc::result(&id, result),
            Err((code, message)) => jsonrpc::error(&id, code, &message),
        }));
    }

    // The tool a `tools/call` names and the arguments it carries.
    fn requested<'a>(&self, params: &'a Value) -> Result<(&'a str, Map<String, Value>), Failure> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (INVALID_PARAMS, "tools/call needs a tool name".to_string()))?;
        if !self.tools.iter().any(|tool| tool["name"] == name) {
            return Err((INVALID_PARAMS, format!("unknown tool: {name}")));
        }
        let arguments = params.get("arguments").cloned().unwrap_or(Value::Null);
        let arguments = tools::arguments(arguments).map_err(|e| (INVALID_PARAMS, e))?;
        Ok((name, arguments))
    }
}

fn initialize(params: &Value) -> Value {
    let offered = params.get("protocolVersion").and_then(Value::as_str);
    let version = offered
        .filter(|v| SUPPORTED.contains(v))
        .unwrap_or(PROTOCOL_VERSION);
    json!({
        "protocolVersion": version,
        "capabilities": { "tools": {} },
        "serverInfo": { "name": SERVER_NAME, "version": env!("CARGO_PKG_VERSION") },
    })
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    // An executor that records every call it is handed and answers with a
    // fixed result, so a test can assert what reached it without a transport.
    struct Fake {
        seen: RefCell<Vec<Value>>,
        result: Value,
    }

    impl Fake {
        fn answering(result: Value) -> Self {
            Self {
                seen: RefCell::new(Vec::new()),
                result,
            }
        }
    }

    impl Executor for &Fake {
        fn call(&self, name: &str, arguments: Map<String, Value>, reply: Reply) {
            self.seen.borrow_mut().push(json!({
                "name": name,
                "arguments": Value::Object(arguments),
            }));
            reply.send(self.result.clone());
        }
    }

    // A server whose calls all succeed, for the paths a call never reaches.
    struct Always;

    impl Executor for Always {
        fn call(&self, _name: &str, _arguments: Map<String, Value>, reply: Reply) {
            reply.send(tools::text_result(r#"{"ok":true}"#, false));
        }
    }

    fn listed() -> Vec<Value> {
        ["ping", "state", "decal-remove"]
            .map(|name| json!({ "name": name }))
            .to_vec()
    }

    fn serving<E: Executor>(execute: E) -> Server<E> {
        Server::new(listed(), execute)
    }

    fn ok_server() -> Server<Always> {
        serving(Always)
    }

    // What a message is answered with, `None` for one that expects no reply.
    fn reply_to<E: Executor>(server: &Server<E>, message: &str) -> Option<Value> {
        let (tx, rx) = std::sync::mpsc::channel();
        server.handle(message, move |reply| tx.send(reply).expect("one answer"));
        rx.try_recv().expect("every message is settled")
    }

    fn answer<E: Executor>(server: &Server<E>, message: &str) -> Value {
        reply_to(server, message).expect("a call is always answered")
    }

    #[test]
    fn initialize_reports_tools_and_this_server() {
        let reply = answer(
            &ok_server(),
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#,
        );
        let result = &reply["result"];
        assert_eq!(result["protocolVersion"], PROTOCOL_VERSION);
        assert_eq!(result["capabilities"]["tools"], json!({}));
        assert_eq!(result["serverInfo"]["name"], SERVER_NAME);
        assert_eq!(result["serverInfo"]["version"], env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn initialize_echoes_an_older_version_the_server_still_speaks() {
        let reply = answer(
            &ok_server(),
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#,
        );
        assert_eq!(reply["result"]["protocolVersion"], "2024-11-05");
    }

    #[test]
    fn initialize_falls_back_when_the_offered_version_is_unknown() {
        for params in [r#"{"protocolVersion":"1999-01-01"}"#, "{}"] {
            let line =
                format!(r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{params}}}"#);
            let reply = answer(&ok_server(), &line);
            assert_eq!(reply["result"]["protocolVersion"], PROTOCOL_VERSION);
        }
    }

    #[test]
    fn the_initialized_notification_is_not_answered() {
        assert!(
            reply_to(
                &ok_server(),
                r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#
            )
            .is_none()
        );
    }

    #[test]
    fn ping_answers_an_empty_result() {
        let reply = answer(&ok_server(), r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#);
        assert_eq!(reply["id"], json!(2));
        assert_eq!(reply["result"], json!({}));
    }

    #[test]
    fn tools_list_is_what_the_server_was_built_with() {
        let reply = answer(
            &ok_server(),
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#,
        );
        assert_eq!(reply["result"]["tools"], json!(listed()));
    }

    // An executor that answers after it returned leaves the server free, and
    // the answer still carries its own call's id.
    #[test]
    fn a_call_answered_later_holds_up_no_other_message() {
        struct Later(std::sync::mpsc::Sender<Reply>);
        impl Executor for Later {
            fn call(&self, _name: &str, _arguments: Map<String, Value>, reply: Reply) {
                self.0.send(reply).expect("the test holds the replies");
            }
        }
        let (held_tx, held) = std::sync::mpsc::channel();
        let (tx, rx) = std::sync::mpsc::channel();
        let server = serving(Later(held_tx));
        server.handle(
            r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"state"}}"#,
            move |reply| tx.send(reply).expect("one answer"),
        );
        assert!(rx.try_recv().is_err(), "the call is still running");
        let ping = answer(&server, r#"{"jsonrpc":"2.0","id":9,"method":"ping"}"#);
        assert_eq!(ping["id"], json!(9));

        held.recv().expect("the call").send(json!({ "done": true }));
        let reply = rx.recv().expect("an answer").expect("a response");
        assert_eq!(
            (&reply["id"], &reply["result"]["done"]),
            (&json!(8), &json!(true))
        );
    }

    #[test]
    fn a_tool_call_forwards_the_verb_and_its_arguments() {
        let fake = Fake::answering(tools::text_result(r#"{"ok":true,"id":4}"#, false));
        let reply = answer(
            &serving(&fake),
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"decal-remove","arguments":{"id":4}}}"#,
        );

        assert_eq!(
            fake.seen.borrow()[0],
            json!({ "name": "decal-remove", "arguments": { "id": 4 } })
        );
        assert_eq!(reply["result"]["isError"], json!(false));
        assert_eq!(
            reply["result"]["content"][0]["text"],
            r#"{"ok":true,"id":4}"#
        );
    }

    #[test]
    fn a_tool_call_without_arguments_carries_an_empty_object() {
        let fake = Fake::answering(tools::text_result(r#"{"ok":true}"#, false));
        answer(
            &serving(&fake),
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"ping"}}"#,
        );
        assert_eq!(
            fake.seen.borrow()[0],
            json!({ "name": "ping", "arguments": {} })
        );
    }

    #[test]
    fn an_executor_failure_is_an_error_result_not_a_protocol_error() {
        let fake = Fake::answering(tools::text_result("cannot connect", true));
        let reply = answer(
            &serving(&fake),
            r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"state"}}"#,
        );
        assert!(reply.get("error").is_none());
        assert_eq!(reply["result"]["isError"], json!(true));
        assert_eq!(reply["result"]["content"][0]["text"], "cannot connect");
    }

    #[test]
    fn an_unknown_tool_never_reaches_the_executor() {
        let fake = Fake::answering(tools::text_result(r#"{"ok":true}"#, false));
        let reply = answer(
            &serving(&fake),
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"launch"}}"#,
        );
        assert_eq!(reply["error"]["code"], json!(INVALID_PARAMS));
        assert!(fake.seen.borrow().is_empty());
    }

    #[test]
    fn malformed_call_params_are_still_answered() {
        for params in ["{}", r#"{"name":"ping","arguments":[1]}"#, r#"{"name":7}"#] {
            let line =
                format!(r#"{{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{params}}}"#);
            let reply = answer(&ok_server(), &line);
            assert_eq!(reply["id"], json!(11), "{params}");
            assert_eq!(reply["error"]["code"], json!(INVALID_PARAMS), "{params}");
        }
    }

    #[test]
    fn an_unknown_method_answers_with_the_same_id() {
        let reply = answer(
            &ok_server(),
            r#"{"jsonrpc":"2.0","id":"abc","method":"resources/list"}"#,
        );
        assert_eq!(reply["id"], json!("abc"));
        assert_eq!(reply["error"]["code"], json!(METHOD_NOT_FOUND));
    }

    struct Echo;

    impl Methods for Echo {
        fn answer(&self, method: &str, params: &Value) -> Option<Result<Value, String>> {
            match method {
                "echo" => Some(Ok(params.clone())),
                "refuse" => Some(Err("refused".to_string())),
                _ => None,
            }
        }
    }

    #[test]
    fn added_methods_are_answered_and_others_are_still_unknown() {
        let server = ok_server().with_methods(Echo);
        let echoed = answer(
            &server,
            r#"{"jsonrpc":"2.0","id":1,"method":"echo","params":{"a":1}}"#,
        );
        assert_eq!(echoed["result"], json!({ "a": 1 }));
        let refused = answer(&server, r#"{"jsonrpc":"2.0","id":2,"method":"refuse"}"#);
        assert_eq!(refused["error"]["code"], json!(INVALID_PARAMS));
        assert_eq!(refused["error"]["message"], "refused");
        let unknown = answer(&server, r#"{"jsonrpc":"2.0","id":3,"method":"other"}"#);
        assert_eq!(unknown["error"]["code"], json!(METHOD_NOT_FOUND));
        let ping = answer(&server, r#"{"jsonrpc":"2.0","id":4,"method":"ping"}"#);
        assert_eq!(ping["result"], json!({}));
    }

    #[test]
    fn initialize_tells_the_executor_who_the_client_is() {
        struct Greeted(RefCell<Vec<Value>>);
        impl Executor for &Greeted {
            fn call(&self, _name: &str, _arguments: Map<String, Value>, _reply: Reply) {}
            fn initialized(&self, client: &Value) {
                self.0.borrow_mut().push(client.clone());
            }
        }
        let greeted = Greeted(RefCell::new(Vec::new()));
        answer(
            &serving(&greeted),
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"claude"}}}"#,
        );
        assert_eq!(*greeted.0.borrow(), [json!({ "name": "claude" })]);
    }

    #[test]
    fn unreadable_messages_answer_only_when_there_is_an_id() {
        assert!(reply_to(&ok_server(), "{not json at all").is_some());
        assert!(reply_to(&ok_server(), r#"{"jsonrpc":"2.0"}"#).is_none());
    }
}
