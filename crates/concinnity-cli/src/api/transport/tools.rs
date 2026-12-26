//! Tools as MCP renders them: a declaration as its `tools/list` entry, and a
//! call's arguments and result.
//!
//! Nothing here restates a tool: the name, the description, the read-only hint,
//! and the input schema all come from its declaration.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Map, Value, json};

use crate::api::verb::Tool;

/// One tool as its `tools/list` entry.
pub(crate) fn descriptor<R>(tool: &Tool<R>) -> Value {
    let mut entry = json!({
        "name": tool.name,
        "description": tool.description,
        "inputSchema": tool.schema(),
    });
    if tool.access.is_read_only() {
        entry["annotations"] = json!({ "readOnlyHint": true });
    }
    entry
}

/// The arguments one call carries, rejecting any shape a verb cannot take.
pub(super) fn arguments(value: Value) -> Result<Map<String, Value>, String> {
    match value {
        Value::Null => Ok(Map::new()),
        Value::Object(map) => Ok(map),
        _ => Err("arguments must be an object".to_string()),
    }
}

/// The result of a call: its reply fields after the flag that says it was
/// accepted, or why it failed.
pub(in crate::api) fn call_result(reply: Result<Value, String>) -> Value {
    match reply {
        Ok(fields) => {
            let mut reply = Map::new();
            reply.insert("ok".to_string(), Value::Bool(true));
            if let Value::Object(fields) = fields {
                reply.extend(fields);
            }
            text_result(&Value::Object(reply).to_string(), false)
        }
        Err(error) => error_result(&error, Value::Null),
    }
}

/// The result of a failed call: why, then `fields` a client can act on.
pub(in crate::api) fn error_result(error: &str, fields: Value) -> Value {
    let mut reply = Map::new();
    reply.insert("ok".to_string(), Value::Bool(false));
    reply.insert("error".to_string(), Value::String(error.to_string()));
    if let Value::Object(fields) = fields {
        reply.extend(fields);
    }
    text_result(&Value::Object(reply).to_string(), true)
}

/// The result of a call that answers in pictures: `text`, then each of
/// `pictures`, each a file's bytes.
pub(in crate::api) fn picture_result(text: &str, pictures: &[Vec<u8>]) -> Value {
    let mut result = text_result(text, false);
    if let Some(content) = result["content"].as_array_mut() {
        content.extend(pictures.iter().map(|picture| {
            let kind = picture_type(picture).unwrap_or("image/png");
            json!({ "type": "image", "data": BASE64.encode(picture), "mimeType": kind })
        }));
    }
    result
}

/// The media type of the picture a file starting with `head` is, when it is one
/// that agents can be shown.
pub(in crate::api) fn picture_type(head: &[u8]) -> Option<&'static str> {
    match head {
        [0x89, b'P', b'N', b'G', ..] => Some("image/png"),
        [0xff, 0xd8, 0xff, ..] => Some("image/jpeg"),
        [b'G', b'I', b'F', b'8', ..] => Some("image/gif"),
        [
            b'R',
            b'I',
            b'F',
            b'F',
            _,
            _,
            _,
            _,
            b'W',
            b'E',
            b'B',
            b'P',
            ..,
        ] => Some("image/webp"),
        _ => None,
    }
}

/// A tool result carrying one text block.
pub(in crate::api) fn text_result(text: &str, is_error: bool) -> Value {
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": is_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::catalog;

    #[test]
    fn an_entry_is_the_tools_own_declaration() {
        for verb in catalog::all() {
            let entry = descriptor(verb);
            assert_eq!(entry["name"], verb.name);
            assert_eq!(entry["description"], verb.description);
            assert_eq!(entry["inputSchema"], verb.schema());
            let hinted = entry["annotations"]["readOnlyHint"] == json!(true);
            assert_eq!(hinted, verb.access.is_read_only(), "{}", verb.name);
        }
    }

    #[test]
    fn a_result_leads_with_whether_the_call_was_accepted() {
        let accepted = call_result(Ok(json!({ "frame": 3 })));
        assert_eq!(accepted["isError"], json!(false));
        assert_eq!(accepted["content"][0]["text"], r#"{"ok":true,"frame":3}"#);
        let failed = call_result(Err("no camera".to_string()));
        assert_eq!(failed["isError"], json!(true));
        assert_eq!(
            failed["content"][0]["text"],
            r#"{"ok":false,"error":"no camera"}"#
        );
    }

    #[test]
    fn a_failure_can_carry_fields_to_act_on() {
        let failed = error_result("no dxc", json!({ "code": "missing_tool" }));
        assert_eq!(failed["isError"], json!(true));
        assert_eq!(
            failed["content"][0]["text"],
            r#"{"ok":false,"error":"no dxc","code":"missing_tool"}"#
        );
    }

    #[test]
    fn pictures_follow_the_text_that_says_what_they_show() {
        let seen = picture_result("a stall", &[b"png".to_vec()]);
        assert_eq!(seen["isError"], json!(false));
        assert_eq!(
            seen["content"],
            json!([
                { "type": "text", "text": "a stall" },
                { "type": "image", "data": "cG5n", "mimeType": "image/png" },
            ])
        );
    }

    #[test]
    fn absent_arguments_are_an_empty_object() {
        assert_eq!(arguments(Value::Null), Ok(Map::new()));
    }

    #[test]
    fn non_object_arguments_are_rejected() {
        assert!(arguments(json!([1, 2])).is_err());
        assert!(arguments(json!("state")).is_err());
    }

    #[test]
    fn a_text_result_carries_one_block_and_its_error_flag() {
        let ok = text_result("hello", false);
        assert_eq!(ok["content"][0]["type"], "text");
        assert_eq!(ok["content"][0]["text"], "hello");
        assert_eq!(ok["isError"], json!(false));
        assert_eq!(text_result("nope", true)["isError"], json!(true));
    }
}
