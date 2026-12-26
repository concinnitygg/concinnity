//! What an agent program offers to run, as the program itself reports it: its
//! models, and what each one takes.

use serde::{Deserialize, Serialize};

use super::Provider;
use crate::settings::{AgentSettings, unblank};

/// The speed every model runs at unless a faster one is picked.
pub(in crate::api::agent) const STANDARD: &str = "default";

/// The models a program offers, in its own order, and the one it runs when none
/// is named, when it is one of them.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub(in crate::api::agent) struct Offers {
    pub(super) models: Vec<Model>,
    pub(super) default_model: Option<String>,
}

/// One model, and what it takes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub(in crate::api::agent) struct Model {
    /// What the program is given to run it.
    pub(super) id: String,
    /// Its full name, when `id` is a short one.
    pub(super) full: Option<String>,
    pub(super) name: String,
    pub(super) about: String,
    /// Whether a newer model has taken its place.
    pub(super) older: bool,
    /// How hard it can think, least first; empty when it takes no effort.
    pub(super) efforts: Vec<Level>,
    /// The effort it runs at when none is picked, when the program says: it
    /// may be one that is not offered.
    pub(super) effort: Option<String>,
    /// The speeds it has beside the standard one.
    pub(super) speeds: Vec<Level>,
    /// The speed it runs at when none is picked, when not the standard one.
    pub(super) speed: Option<String>,
    /// Whether its thinking can be turned off.
    pub(super) thinking: bool,
}

/// An effort or a speed: what the program calls it, and what the page does.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(in crate::api::agent) struct Level {
    pub(super) id: String,
    pub(super) name: Option<String>,
    pub(super) about: Option<String>,
}

/// What the user picks for a program to run, each unset for its own default.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub(in crate::api::agent) struct Choice {
    pub(super) model: Option<String>,
    pub(super) effort: Option<String>,
    pub(super) speed: Option<String>,
    pub(super) thinking: Option<bool>,
}

fn has(levels: &[Level], id: &str) -> bool {
    levels.iter().any(|level| level.id == id)
}

impl Offers {
    // The model `named`, or the default for none, when it is offered.
    fn model(&self, named: Option<&str>) -> Option<&Model> {
        let named = named.or(self.default_model.as_deref())?;
        self.models
            .iter()
            .find(|model| model.id == named)
            .or_else(|| {
                self.models
                    .iter()
                    .find(|model| model.full.as_deref() == Some(named))
            })
    }

    /// `choice`, the settled one, at the lowest effort its model takes: as
    /// it is when the model takes none, or when the program could not list
    /// its models, as nothing then says what it takes.
    pub(in crate::api::agent) fn least(&self, provider: &Provider, choice: &Choice) -> Choice {
        if self.models.is_empty() {
            return choice.clone();
        }
        let least = self.model(choice.model.as_deref()).map_or_else(
            || provider.efforts.first().map(|e| (*e).to_string()),
            |model| model.efforts.first().map(|e| e.id.clone()),
        );
        Choice {
            effort: least.or_else(|| choice.effort.clone()),
            ..choice.clone()
        }
    }

    /// What `provider` runs for what was `asked`, with what that leaves out
    /// taken from `kept`, the settings, where its model takes it. When the
    /// program could not list its models, all of it goes to the program as is.
    ///
    /// # Errors
    ///
    /// When the model does not take what was asked.
    pub(in crate::api::agent) fn settle(
        &self,
        provider: &Provider,
        asked: Choice,
        kept: AgentSettings,
    ) -> Result<Choice, String> {
        let blank = |text: Option<String>| text.as_deref().and_then(unblank);
        let model = blank(asked.model).or(kept.model);
        if self.models.is_empty() {
            return Ok(Choice {
                model,
                effort: blank(asked.effort).or(kept.effort),
                speed: blank(asked.speed).or(kept.speed),
                thinking: asked.thinking.or(kept.thinking),
            });
        }
        let known = self.model(model.as_deref());
        let name = known.map_or(provider.name, |model| &model.name);
        // A model the program does not list may take any effort it knows.
        let efforts: Vec<&str> = known.map_or_else(
            || provider.efforts.to_vec(),
            |model| model.efforts.iter().map(|e| e.id.as_str()).collect(),
        );
        let effort = match blank(asked.effort) {
            Some(effort) if efforts.is_empty() => {
                return Err(format!("{name} takes no effort, so not {effort}"));
            }
            Some(effort) if !efforts.contains(&effort.as_str()) => {
                return Err(format!(
                    "{name} takes an effort of {}, not {effort}",
                    efforts.join(", ")
                ));
            }
            Some(effort) => Some(effort),
            None => kept
                .effort
                .filter(|effort| efforts.contains(&effort.as_str())),
        };
        let runs_at = |speed: &str| known.is_some_and(|model| has(&model.speeds, speed));
        let speed = match blank(asked.speed) {
            Some(speed) if speed != STANDARD && !runs_at(&speed) => {
                return Err(format!("{name} has no speed called {speed}"));
            }
            Some(speed) => Some(speed),
            None => kept
                .speed
                .filter(|speed| speed == STANDARD || runs_at(speed)),
        };
        let switches = known.is_some_and(|model| model.thinking);
        let thinking = match asked.thinking {
            Some(false) if !switches => {
                return Err(format!("{name}'s thinking cannot be turned off"));
            }
            Some(thinking) => Some(thinking),
            None => kept.thinking.filter(|_| switches),
        };
        Ok(Choice {
            model,
            effort,
            speed,
            thinking,
        })
    }
}

#[cfg(test)]
impl Offers {
    /// One model, the default, which takes `effort` alone.
    pub(in crate::api::agent) fn only(name: &str, effort: &str) -> Self {
        Self {
            models: vec![Model {
                id: name.into(),
                name: name.into(),
                efforts: vec![Level {
                    id: effort.into(),
                    name: None,
                    about: None,
                }],
                ..Model::default()
            }],
            default_model: Some(name.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::provider;
    use super::*;

    fn level(id: &str) -> Level {
        Level {
            id: id.into(),
            name: None,
            about: None,
        }
    }

    fn offers() -> Offers {
        Offers {
            models: vec![
                Model {
                    id: "big".into(),
                    full: Some("big-5".into()),
                    name: "Big".into(),
                    efforts: vec![level("low"), level("max")],
                    speeds: vec![level("fast")],
                    ..Model::default()
                },
                Model {
                    id: "small".into(),
                    name: "Small".into(),
                    thinking: true,
                    ..Model::default()
                },
            ],
            default_model: Some("big".into()),
        }
    }

    fn settle(asked: Choice, kept: AgentSettings) -> Result<Choice, String> {
        offers().settle(provider("claude").unwrap(), asked, kept)
    }

    #[test]
    fn what_was_asked_must_be_what_the_model_takes() {
        let refused = |asked| settle(asked, AgentSettings::default()).unwrap_err();
        let effort = |model: &str, effort: &str| Choice {
            model: Some(model.into()),
            effort: Some(effort.into()),
            ..Choice::default()
        };
        assert_eq!(
            refused(effort("big-5", "high")),
            "Big takes an effort of low, max, not high"
        );
        assert_eq!(
            refused(effort("small", "low")),
            "Small takes no effort, so not low"
        );
        let fast = Choice {
            speed: Some("fast".into()),
            ..Choice::default()
        };
        assert_eq!(
            refused(Choice {
                model: Some("small".into()),
                ..fast.clone()
            }),
            "Small has no speed called fast"
        );
        assert_eq!(
            refused(Choice {
                thinking: Some(false),
                ..Choice::default()
            }),
            "Big's thinking cannot be turned off"
        );
        assert_eq!(settle(fast.clone(), AgentSettings::default()), Ok(fast));
        // One it does not list takes the program's own efforts.
        let unlisted = effort("big-6", "high");
        assert_eq!(
            settle(unlisted.clone(), AgentSettings::default()),
            Ok(unlisted)
        );
    }

    #[test]
    fn the_least_effort_is_the_models_first() {
        let claude = provider("claude").unwrap();
        let at = |model: &str, effort: Option<&str>| Choice {
            model: Some(model.into()),
            effort: effort.map(str::to_string),
            ..Choice::default()
        };
        let least = |choice: Choice| offers().least(claude, &choice);
        assert_eq!(least(at("big-5", Some("max"))), at("big-5", Some("low")));
        assert_eq!(least(at("small", None)), at("small", None));
        // One it does not list takes the program's own lowest.
        assert_eq!(least(at("big-6", Some("high"))), at("big-6", Some("low")));
        // Nothing says what a program that could not list its models takes.
        let unread = at("big-5", Some("max"));
        assert_eq!(Offers::default().least(claude, &unread), unread);
    }

    #[test]
    fn every_option_goes_through_when_the_models_could_not_be_listed() {
        let unread = |asked: Choice, kept: AgentSettings| {
            Offers::default().settle(provider("claude").unwrap(), asked, kept)
        };
        let options = Choice {
            model: None,
            effort: Some("max".into()),
            speed: Some("fast".into()),
            thinking: Some(false),
        };
        let kept = AgentSettings {
            effort: Some("max".into()),
            speed: Some("fast".into()),
            thinking: Some(false),
            ..AgentSettings::default()
        };
        assert_eq!(
            unread(options.clone(), AgentSettings::default()),
            Ok(options.clone())
        );
        assert_eq!(unread(Choice::default(), kept), Ok(options));
    }

    #[test]
    fn a_kept_setting_the_model_does_not_take_is_left_out() {
        let kept = AgentSettings {
            effort: Some("max".into()),
            speed: Some("fast".into()),
            thinking: Some(false),
            ..AgentSettings::default()
        };
        assert_eq!(
            settle(Choice::default(), kept.clone()),
            Ok(Choice {
                effort: Some("max".into()),
                speed: Some("fast".into()),
                ..Choice::default()
            })
        );
        let small = Choice {
            model: Some("small".into()),
            ..Choice::default()
        };
        assert_eq!(
            settle(small.clone(), kept),
            Ok(Choice {
                thinking: Some(false),
                ..small
            })
        );
    }
}
