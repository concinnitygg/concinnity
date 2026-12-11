//! Reading the verbs the session serves from their `tools/list` entries.

use serde_json::{Map, Value};

/// The names of `verb`'s choices for `param`, from its schema.
pub(crate) fn choices(verb: &Value, param: &str) -> Vec<String> {
    verb["inputSchema"]["properties"][param]["enum"]
        .as_array()
        .map_or_else(Vec::new, |values| {
            values
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
}

/// Whether `verb` can be called with no arguments.
pub(crate) fn takes_no_arguments(verb: &Value) -> bool {
    verb["inputSchema"]["required"]
        .as_array()
        .is_none_or(Vec::is_empty)
}

/// Whether `verb` only reads the app.
pub(crate) fn reads_only(verb: &Value) -> bool {
    verb["annotations"]["readOnlyHint"] == true
}

/// A JSON object of `pairs`.
pub(crate) fn args(pairs: &[(&str, &str)]) -> Value {
    Value::Object(
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), Value::String((*v).to_owned())))
            .collect::<Map<_, _>>(),
    )
}
