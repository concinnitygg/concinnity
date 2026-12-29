//! The JSON schema of a settings file, so an editor completes and checks one.

use serde_json::{Map, Value, json};

use super::field::{Field, FieldKind, Role, Scope};
use super::table::{FIELDS, ToolSettings};

/// Where the site publishes the schema.
pub(crate) const SCHEMA_URL: &str = "https://concinnity.gg/docs/settings.schema.json";

/// The schema, as the file the docs publish.
pub(crate) fn render() -> String {
    let defaults = serde_json::to_value(ToolSettings::default()).unwrap_or_default();
    let mut properties = Map::new();
    properties.insert(
        "$schema".to_string(),
        json!({ "type": "string", "description": "The schema this file is checked against." }),
    );
    for field in FIELDS {
        properties.insert(
            field.name.to_string(),
            property(field, &defaults[field.name]),
        );
    }
    let schema = json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "$id": SCHEMA_URL,
        "$comment": "Auto-generated - do not edit.",
        "title": "Concinnity settings",
        "description": "Settings for the cn tool, in the per-user settings.json or a project's .concinnity/settings.json.",
        "type": "object",
        "additionalProperties": false,
        "properties": properties,
    });
    format!("{schema:#}\n")
}

fn property(field: &Field, default: &Value) -> Value {
    let mut property = shape(field.kind);
    if default.is_null() {
        unsettable(&mut property);
    }
    property["default"] = default.clone();
    property["description"] = json!(described(field));
    property
}

// Let a setting that may be unset hold null.
fn unsettable(property: &mut Value) {
    property["type"] = json!([property["type"], "null"]);
    if let Some(names) = property.get_mut("enum").and_then(Value::as_array_mut) {
        names.push(Value::Null);
    }
}

fn described(field: &Field) -> String {
    let mut text = field.description.to_string();
    match field.role {
        Role::Own => {}
        Role::Default => text.push_str(" A default."),
        Role::Limit => text.push_str(" A limit: the smaller of it and what the app asks for wins."),
    }
    match (field.scope, field.role) {
        (Scope::User, _) => text.push_str(" Ignored in a project's file."),
        (Scope::Project, Role::Limit) => {
            text.push_str(" A project's file can only lower yours.");
        }
        (Scope::ProjectOnly, _) => text.push_str(" Set in a project's file alone."),
        (Scope::Project, _) => {}
    }
    text
}

fn shape(kind: FieldKind) -> Value {
    match kind {
        FieldKind::Flag | FieldKind::Switch => json!({ "type": "boolean" }),
        FieldKind::Port | FieldKind::Days => {
            json!({ "type": "integer", "minimum": 0, "maximum": u16::MAX })
        }
        FieldKind::Count { most } => json!({ "type": "integer", "minimum": 1, "maximum": most }),
        FieldKind::Limit { .. } => {
            json!({ "type": "integer", "minimum": 1, "maximum": u32::MAX })
        }
        FieldKind::Choice { options } => {
            let names: Vec<&str> = options.iter().map(|o| o.value).collect();
            json!({ "type": "string", "enum": names })
        }
        FieldKind::Folder | FieldKind::FolderName | FieldKind::Program => {
            json!({ "type": "string" })
        }
        FieldKind::Folders => json!({ "type": "array", "items": { "type": "string" } }),
        FieldKind::Programs => json!({
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "path": { "type": ["string", "null"], "description": "Where the program is." },
                    "model": { "type": ["string", "null"], "description": "The model it runs." },
                    "effort": { "type": ["string", "null"], "description": "How hard it thinks." },
                    "speed": { "type": ["string", "null"], "description": "How fast it runs." },
                    "thinking": { "type": ["boolean", "null"], "description": "Whether it thinks, for a model that can go without." },
                },
            },
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Every key the file may hold is in the schema with its default, and
    // nothing else is.
    #[test]
    fn the_schema_holds_every_setting_and_its_default() {
        let schema: Value = serde_json::from_str(&render()).unwrap();
        let properties = schema["properties"].as_object().unwrap();
        let values = serde_json::to_value(ToolSettings::default()).unwrap();
        let values = values.as_object().unwrap();
        assert_eq!(properties.len(), values.len() + 1, "and $schema");
        for (key, value) in values {
            assert_eq!(&properties[key]["default"], value, "{key}");
        }
    }

    #[test]
    fn a_setting_that_can_be_unset_may_be_null() {
        let schema: Value = serde_json::from_str(&render()).unwrap();
        let window = &schema["properties"]["window_mode"];
        assert_eq!(window["type"], json!(["string", "null"]));
        assert_eq!(
            window["enum"],
            json!(["windowed", "fullscreen", "borderless", null])
        );
        assert_eq!(schema["properties"]["hud"]["type"], "boolean");
    }
}
