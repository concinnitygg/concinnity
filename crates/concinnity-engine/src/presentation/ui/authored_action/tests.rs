use alloc::vec::Vec;
use serde_json::json;

use super::*;
use crate::components::Binding;

fn named(json: &serde_json::Value) -> NamedAction {
    serde_json::from_value(json.clone()).unwrap_or_else(|e| panic!("{json}: {e}"))
}

// Each action reads from its documented form and writes back to it.
#[test]
fn every_action_round_trips_through_its_authored_form() {
    let cases = [
        (json!("quit"), AuthoredAction::Quit),
        (
            json!({"scene": "level"}),
            AuthoredAction::Scene("level".into()),
        ),
        (
            json!({"show": "pause"}),
            AuthoredAction::Show("pause".into()),
        ),
        (
            json!({"push": "pause"}),
            AuthoredAction::Push("pause".into()),
        ),
        (
            json!({"toggle": "pause"}),
            AuthoredAction::Toggle("pause".into()),
        ),
        (json!("hide"), AuthoredAction::Hide),
        (json!("toggle_hud"), AuthoredAction::ToggleHud),
        (json!({"screenshot": 8}), AuthoredAction::Screenshot(8)),
        (
            json!({"story": "advance"}),
            AuthoredAction::Story(StoryCommand::Advance),
        ),
        (
            json!({"story": {"choose": 2}}),
            AuthoredAction::Story(StoryCommand::Choose(2)),
        ),
        (
            json!({"flip": "state:grid"}),
            AuthoredAction::Flip(Binding::State("grid".into())),
        ),
        (json!({"emit": "save"}), AuthoredAction::Emit("save".into())),
        (
            json!({"setting": {"key": "vsync", "verb": "open"}}),
            AuthoredAction::Setting {
                key: SettingKey::Vsync,
                verb: SettingVerb::Open,
            },
        ),
    ];
    for (json, action) in cases {
        assert_eq!(named(&json), action, "{json}");
        assert_eq!(serde_json::to_value(&action).unwrap(), json);
    }
}

#[test]
fn malformed_actions_are_rejected() {
    for json in [
        json!("teleport"),
        json!("show"),
        json!({"show": "a", "push": "b"}),
        json!({"story": "dance"}),
        json!({"story": "choose"}),
        json!({"step": {"binding": "setting:nope", "by": 1}}),
        json!({"setting": {"key": "vsync", "verb": "spin"}}),
        json!({"group_toggle": -1}),
        json!("screenshot"),
        json!({"screenshot": -1}),
        json!(""),
    ] {
        assert!(
            serde_json::from_value::<NamedAction>(json.clone()).is_err(),
            "{json}"
        );
    }
}

// An action field reports itself and the targets its actions name, so a rename
// of a Screen or Scene finds them the way it finds any reference field.
#[test]
fn an_action_field_reports_its_target_references() {
    let mut table = FieldTable::default();
    NamedAction::collect_action_fields("on_click", &["settings"], &mut table);
    assert_eq!(table.actions.len(), 1);
    assert_eq!(table.actions[0].path, "on_click");
    assert_eq!(table.actions[0].extras, ["settings"]);
    let refs: Vec<(&str, &[&str])> = table
        .refs
        .iter()
        .map(|r| (r.path.as_str(), r.targets))
        .collect();
    assert_eq!(
        refs,
        [
            ("on_click.scene", &["Scene"][..]),
            ("on_click.show", &["Screen"][..]),
            ("on_click.push", &["Screen"][..]),
            ("on_click.toggle", &["Screen"][..]),
        ]
    );
}

// The documented variants are exactly the ones that read: each one's example
// deserializes, and every action the vocabulary holds is documented.
#[cfg(feature = "schema")]
#[test]
fn the_schema_documents_every_variant() {
    use crate::ecs::schema::{Body, FieldType, VariantPayload, VariantSchema};

    fn variants(ty: FieldType) -> &'static [VariantSchema] {
        match ty {
            FieldType::Enum(schema) => match schema.body {
                Body::Variants(variants) => variants,
                _ => panic!("{} is not a tagged union", schema.name),
            },
            _ => panic!("not a described enum"),
        }
    }
    fn example(v: &VariantSchema) -> serde_json::Value {
        let VariantPayload::Value(payload) = v.payload else {
            return json!(v.name);
        };
        let value = match (v.name, payload()) {
            ("set", _) => json!({"binding": "state:mode", "value": 2}),
            ("add", _) => json!({"binding": "var:score", "by": 1}),
            ("step", _) => json!({"binding": "setting:vsync", "by": -1}),
            ("flip", _) => json!("state:grid"),
            ("emit", _) => json!("save"),
            (_, FieldType::Reference(_)) => json!("target"),
            (_, FieldType::Integer) => json!(1),
            (_, FieldType::Enum(_)) => json!("advance"),
            _ => json!({"key": "vsync", "verb": "open"}),
        };
        json!({ v.name: value })
    }

    use crate::ecs::schema::Described;
    let actions = variants(NamedAction::TYPE);
    let story = variants(actions
        .iter()
        .find(|v| v.name == "story")
        .and_then(|v| match v.payload {
            VariantPayload::Value(payload) => Some(payload),
            _ => None,
        })
        .unwrap()());
    for v in actions {
        named(&example(v));
    }
    for v in story {
        let value = example(v);
        let cmd: StoryCommand =
            serde_json::from_value(value.clone()).unwrap_or_else(|e| panic!("{value}: {e}"));
        let name = serde_json::to_value(&cmd).unwrap();
        assert_eq!(name, value);
    }
    assert_eq!(story.len(), StoryCommand::VERBS.len());
    let every: [NamedAction; 9] = [
        AuthoredAction::Quit,
        AuthoredAction::Scene("s".into()),
        AuthoredAction::Show("s".into()),
        AuthoredAction::Push("s".into()),
        AuthoredAction::Toggle("s".into()),
        AuthoredAction::Hide,
        AuthoredAction::Story(StoryCommand::Start),
        AuthoredAction::Emit("save".into()),
        AuthoredAction::Setting {
            key: SettingKey::Vsync,
            verb: SettingVerb::Open,
        },
    ];
    for action in every {
        let json = serde_json::to_value(&action).unwrap();
        let name = json
            .as_str()
            .map(alloc::string::ToString::to_string)
            .or_else(|| json.as_object().and_then(|o| o.keys().next().cloned()))
            .unwrap();
        assert!(
            actions.iter().any(|v| v.name == name),
            "{name} is undocumented"
        );
    }
}
