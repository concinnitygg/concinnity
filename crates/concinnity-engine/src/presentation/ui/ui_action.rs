//! The action vocabulary a `HitRegion` click or `KeyBinding` press fires.

use concinnity_core::math::SaturatingFrom;
use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize, Serializer};

use crate::blob::{BlobForm, FormHasher};
use crate::components::{
    AuthoredAction, Binding, Scene, Screen, ScreenCommand, StoryCommand, UiEmit, ValueOp,
};
use crate::ecs::Ref;
use crate::ecs::asset_fields::{AssetFields, FieldTable};
use crate::ecs::asset_id::AssetId;
use crate::settings::SettingKey;
use alloc::string::String;

/// What a [`HitRegion`](#hitregion) click or a [`KeyBinding`](#keybinding) press
/// does, with its targets resolved to asset ids.
///
/// Authored as an [`AuthoredAction`], whose [Scene](#scene) and
/// [Screen](#screen) names resolve to ids as it deserializes.
///
/// ```rust
/// # use concinnity_engine::components::{ScreenCommand, UiAction};
/// # use concinnity_engine::ecs::asset_id::AssetId;
/// let action: UiAction = serde_json::from_value(serde_json::json!({"toggle": 7})).unwrap();
/// assert_eq!(action, UiAction::Screen(ScreenCommand::Toggle(AssetId(7))));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction {
    /// Stop the application.
    Quit,
    /// Change to a scene, dismissing every open screen.
    Scene(AssetId),
    /// Apply a screen-stack transition. Never `Clear`, which only the engine sends.
    Screen(ScreenCommand),
    /// Change the value a binding names.
    Value {
        /// The value changed.
        binding: Binding,
        /// What is done to it.
        op: ValueOp,
    },
    /// Tell the app's own systems, which read it as a `UiEvent`.
    Emit(UiEmit),
    /// Drive the story system.
    Story(StoryCommand),
    /// Capture a rebind setting's key or button, or open a setting's dropdown.
    Setting {
        /// The setting the row edits.
        key: SettingKey,
        /// What the region does to it.
        verb: SettingVerb,
    },
    /// Save this many consecutive presented frames, starting with the next, as PNG images.
    Screenshot(u32),
    /// Hide the stats HUD if it is showing, show it otherwise.
    ToggleHud,
}

/// What a settings-row region does to its setting, beyond the stepping and
/// setting a [`Value`](UiAction::Value) action does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingVerb {
    /// Capture the next key or button press as the binding.
    Rebind,
    /// Open a dropdown list of the options.
    Open,
}

impl SettingVerb {
    /// Every verb, in declaration order.
    pub const ALL: [Self; 2] = [Self::Rebind, Self::Open];

    /// The verb as a settings row's action writes it.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rebind => "rebind",
            Self::Open => "open",
        }
    }

    /// The verb named by `text`, or `None`.
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.as_str() == text)
    }
}

// The blob form: a variant tag plus a payload, with the story verb and the
// setting key and verb carried as positions in their tables.
#[derive(Serialize, Deserialize, BlobForm)]
enum Encoded {
    Quit,
    Scene(u32),
    ScreenShow(u32),
    ScreenPush(u32),
    ScreenToggle(u32),
    ScreenHide,
    Value(Binding, ValueOp),
    Emit(UiEmit),
    Story { verb: u8, index: u32 },
    Setting { key: u8, verb: u8 },
    Screenshot(u32),
    ToggleHud,
}

impl Encoded {
    fn encode(action: &UiAction) -> Option<Self> {
        Some(match action {
            UiAction::Quit => Self::Quit,
            UiAction::Scene(id) => Self::Scene(id.0),
            UiAction::Screen(ScreenCommand::Show(id)) => Self::ScreenShow(id.0),
            UiAction::Screen(ScreenCommand::Push(id)) => Self::ScreenPush(id.0),
            UiAction::Screen(ScreenCommand::Toggle(id)) => Self::ScreenToggle(id.0),
            UiAction::Screen(ScreenCommand::Hide) => Self::ScreenHide,
            UiAction::Screen(ScreenCommand::Clear) => return None,
            UiAction::Value { binding, op } => Self::Value(binding.clone(), op.clone()),
            UiAction::Emit(name) => Self::Emit(name.clone()),
            UiAction::Story(cmd) => Self::Story {
                verb: u8::saturating_from(
                    StoryCommand::VERBS.iter().position(|v| *v == cmd.verb())?,
                ),
                index: u32::try_from(cmd.index().unwrap_or(0)).ok()?,
            },
            UiAction::Setting { key, verb } => Self::Setting {
                key: u8::try_from(SettingKey::ALL.iter().position(|k| k == key)?).ok()?,
                verb: u8::saturating_from(SettingVerb::ALL.iter().position(|v| v == verb)?),
            },
            UiAction::Screenshot(frames) => Self::Screenshot(*frames),
            UiAction::ToggleHud => Self::ToggleHud,
        })
    }

    fn decode(self) -> Option<UiAction> {
        Some(match self {
            Self::Quit => UiAction::Quit,
            Self::Scene(id) => UiAction::Scene(AssetId(id)),
            Self::ScreenShow(id) => UiAction::Screen(ScreenCommand::Show(AssetId(id))),
            Self::ScreenPush(id) => UiAction::Screen(ScreenCommand::Push(AssetId(id))),
            Self::ScreenToggle(id) => UiAction::Screen(ScreenCommand::Toggle(AssetId(id))),
            Self::ScreenHide => UiAction::Screen(ScreenCommand::Hide),
            Self::Value(binding, op) => UiAction::Value { binding, op },
            Self::Emit(name) => UiAction::Emit(name),
            Self::Story { verb, index } => UiAction::Story(StoryCommand::from_verb(
                StoryCommand::VERBS.get(verb as usize)?,
                Some(index as usize),
            )?),
            Self::Setting { key, verb } => UiAction::Setting {
                key: *SettingKey::ALL.get(key as usize)?,
                verb: *SettingVerb::ALL.get(verb as usize)?,
            },
            Self::Screenshot(frames) => UiAction::Screenshot(frames),
            Self::ToggleHud => UiAction::ToggleHud,
        })
    }
}

// The authored form with its targets resolved: how a `UiAction` reads and
// writes as text.
type Resolved = AuthoredAction<Ref<Scene>, Ref<Screen>>;

impl From<Resolved> for UiAction {
    fn from(action: Resolved) -> Self {
        match action {
            AuthoredAction::Quit => Self::Quit,
            AuthoredAction::Scene(scene) => Self::Scene(scene.id()),
            AuthoredAction::Show(screen) => Self::Screen(ScreenCommand::Show(screen.id())),
            AuthoredAction::Push(screen) => Self::Screen(ScreenCommand::Push(screen.id())),
            AuthoredAction::Toggle(screen) => Self::Screen(ScreenCommand::Toggle(screen.id())),
            AuthoredAction::Hide => Self::Screen(ScreenCommand::Hide),
            AuthoredAction::Story(cmd) => Self::Story(cmd),
            AuthoredAction::Set { binding, value } => Self::Value {
                binding,
                op: ValueOp::Set(value),
            },
            AuthoredAction::Flip(binding) => Self::Value {
                binding,
                op: ValueOp::Flip,
            },
            AuthoredAction::Add { binding, by } => Self::Value {
                binding,
                op: ValueOp::Add(by),
            },
            AuthoredAction::Step { binding, by } => Self::Value {
                binding,
                op: ValueOp::Step(by),
            },
            AuthoredAction::Emit(name) => Self::Emit(name),
            AuthoredAction::Setting { key, verb } => Self::Setting { key, verb },
            AuthoredAction::Screenshot(frames) => Self::Screenshot(frames),
            AuthoredAction::ToggleHud => Self::ToggleHud,
        }
    }
}

impl UiAction {
    // The authored form, or `None` for `Screen(Clear)`, which only the engine
    // sends.
    fn authored(&self) -> Option<Resolved> {
        Some(match self {
            Self::Quit => AuthoredAction::Quit,
            Self::Scene(id) => AuthoredAction::Scene(Ref::new(*id)),
            Self::Screen(ScreenCommand::Show(id)) => AuthoredAction::Show(Ref::new(*id)),
            Self::Screen(ScreenCommand::Push(id)) => AuthoredAction::Push(Ref::new(*id)),
            Self::Screen(ScreenCommand::Toggle(id)) => AuthoredAction::Toggle(Ref::new(*id)),
            Self::Screen(ScreenCommand::Hide) => AuthoredAction::Hide,
            Self::Screen(ScreenCommand::Clear) => return None,
            Self::Story(cmd) => AuthoredAction::Story(cmd.clone()),
            Self::Value { binding, op } => {
                let binding = binding.clone();
                match op {
                    ValueOp::Set(value) => AuthoredAction::Set {
                        binding,
                        value: value.clone(),
                    },
                    ValueOp::Flip => AuthoredAction::Flip(binding),
                    ValueOp::Add(by) => AuthoredAction::Add { binding, by: *by },
                    ValueOp::Step(by) => AuthoredAction::Step { binding, by: *by },
                }
            }
            Self::Emit(name) => AuthoredAction::Emit(name.clone()),
            Self::Setting { key, verb } => AuthoredAction::Setting {
                key: *key,
                verb: *verb,
            },
            Self::Screenshot(frames) => AuthoredAction::Screenshot(*frames),
            Self::ToggleHud => AuthoredAction::ToggleHud,
        })
    }
}

impl AssetFields for UiAction {
    fn collect_fields(prefix: &str, out: &mut FieldTable) {
        Resolved::collect_fields(prefix, out);
    }
}

impl Serialize for SettingVerb {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for SettingVerb {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let verb = String::deserialize(d)?;
        Self::parse(&verb)
            .ok_or_else(|| de::Error::custom(format_args!("unknown setting verb {verb:?}")))
    }
}

impl Serialize for UiAction {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::Error;
        let engine_only = || S::Error::custom("screen clear is sent only by the engine");
        if s.is_human_readable() {
            self.authored().ok_or_else(engine_only)?.serialize(s)
        } else {
            Encoded::encode(self).ok_or_else(engine_only)?.serialize(s)
        }
    }
}

impl<'de> Deserialize<'de> for UiAction {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        if d.is_human_readable() {
            Resolved::deserialize(d).map(Self::from)
        } else {
            Encoded::deserialize(d)?
                .decode()
                .ok_or_else(|| de::Error::custom("invalid encoded action"))
        }
    }
}

impl BlobForm for UiAction {
    fn describe(form: &mut FormHasher) {
        form.container::<Self>(|form| {
            Encoded::describe(form);
            form.table(StoryCommand::VERBS);
            form.table(SettingKey::ALL.iter().map(|key| key.as_str()));
            form.table(SettingVerb::ALL.iter().map(|verb| verb.as_str()));
        });
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;
    use crate::components::UiValue;

    fn every_action() -> Vec<UiAction> {
        let mut all = vec![
            UiAction::Quit,
            UiAction::Scene(AssetId(3)),
            UiAction::Screen(ScreenCommand::Show(AssetId(4))),
            UiAction::Screen(ScreenCommand::Push(AssetId(5))),
            UiAction::Screen(ScreenCommand::Toggle(AssetId(6))),
            UiAction::Screen(ScreenCommand::Hide),
            UiAction::Value {
                binding: Binding::State("grid".into()),
                op: ValueOp::Flip,
            },
            UiAction::Value {
                binding: Binding::Setting(SettingKey::Vsync),
                op: ValueOp::Step(-1),
            },
            UiAction::Value {
                binding: Binding::Var("score".into()),
                op: ValueOp::Add(2.5),
            },
            UiAction::Value {
                binding: Binding::State("name".into()),
                op: ValueOp::Set(UiValue::Text("x".into())),
            },
            UiAction::Emit(UiEmit {
                name: "save".into(),
                value: None,
            }),
            UiAction::Screenshot(8),
            UiAction::ToggleHud,
        ];
        for verb in StoryCommand::VERBS {
            all.push(UiAction::Story(
                StoryCommand::from_verb(verb, Some(1)).unwrap(),
            ));
        }
        for key in SettingKey::ALL {
            for verb in SettingVerb::ALL {
                all.push(UiAction::Setting { key, verb });
            }
        }
        all
    }

    #[test]
    fn every_action_round_trips_through_json_and_postcard() {
        let all = every_action();
        for action in &all {
            let json = serde_json::to_value(action).unwrap();
            assert_eq!(
                &serde_json::from_value::<UiAction>(json.clone()).unwrap(),
                action,
                "{json}"
            );
        }
        let bytes = postcard::to_allocvec(&all).unwrap();
        let back: Vec<UiAction> = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back, all);
    }

    #[test]
    fn a_target_name_resolves_through_the_installed_resolver() {
        crate::test_support::install_resolvers();
        let action: UiAction =
            serde_json::from_value(serde_json::json!({"push": "pause"})).unwrap();
        assert_eq!(action, UiAction::Screen(ScreenCommand::Push(AssetId(5))));
        assert_eq!(
            serde_json::to_value(&action).unwrap(),
            serde_json::json!({"push": 5})
        );
    }

    #[test]
    fn clear_never_serializes() {
        let clear = UiAction::Screen(ScreenCommand::Clear);
        assert!(serde_json::to_string(&clear).is_err());
        assert!(postcard::to_allocvec(&clear).is_err());
    }

    #[test]
    fn an_encoded_tag_past_the_last_variant_is_rejected() {
        assert!(postcard::from_bytes::<UiAction>(&[12]).is_err());
        assert!(postcard::from_bytes::<UiAction>(&[8, 13, 0]).is_err());
    }

    #[test]
    fn an_optional_action_reads_null_and_missing_as_none() {
        #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
        struct Holder {
            #[serde(default)]
            action: Option<UiAction>,
        }
        for json in [r#"{"action":null}"#, "{}"] {
            assert_eq!(
                serde_json::from_str::<Holder>(json).unwrap().action,
                None,
                "{json}"
            );
        }
        for action in [
            None,
            Some(UiAction::Emit(UiEmit {
                name: "save".into(),
                value: None,
            })),
        ] {
            let h = Holder { action };
            let bytes = postcard::to_allocvec(&h).unwrap();
            assert_eq!(postcard::from_bytes::<Holder>(&bytes).unwrap(), h);
        }
    }
}
