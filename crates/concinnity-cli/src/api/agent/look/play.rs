//! A worker's play of the application it builds: the whole of it, started
//! afresh in a session of its own, with the keys pressed that the worker asks
//! for, and what it read answered beside pictures of the moments it names.

use std::collections::BTreeSet;

use concinnity_host::scratch::Scratch;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{Look, Looker, Looking, OVER, PLAYING, WIDTH};
use crate::api::agent::stage;
use crate::api::picture;
use crate::api::verbs::play::RESTARTED;

/// How many plays one task gets.
const PLAYS: u32 = 8;

// The most pictures of one play.
const PICTURES: usize = 3;

/// A play as a worker asks for it: the `play` verb's own arguments, but for the
/// pictures, which it names by their moments alone.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub(in crate::api) struct Play {
    seconds: f64,
    #[serde(default)]
    pictures: Option<Vec<f64>>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

impl Looker<'_> {
    /// Play the application the task that wrote `files` is part of.
    ///
    /// # Errors
    ///
    /// When the task has had its plays, the application does not open or stops,
    /// the play asks for what there is not, or someone plays for longer than a
    /// look waits.
    pub(in crate::api::agent) fn play(
        &self,
        files: &BTreeSet<String>,
        play: Play,
    ) -> Result<Look, String> {
        self.looks.begin(self.task, |_| None)?;
        let _turn = self.looks.turn();
        self.looks.of(self.task, take_play).ok_or(OVER)??;
        let played = self.play_afresh(files, play);
        // One the user's session or another task's save stopped is given back.
        if matches!(&played, Err(e) if e == PLAYING || e == RESTARTED) {
            self.looks.of(self.task, |looking| looking.played -= 1);
        }
        played
    }

    // Open the application anew and play it.
    fn play_afresh(&self, files: &BTreeSet<String>, play: Play) -> Result<Look, String> {
        let moments = play.pictures.unwrap_or_else(|| vec![play.seconds]);
        if moments.len() > PICTURES {
            return Err(format!("play: takes at most {PICTURES} pictures"));
        }
        let stage = stage::prepare(self.at, self.app, files, true)?;
        // The keys of a session someone else has open are theirs.
        self.hold(&stage, false)?;

        let files: Vec<Scratch> = moments.iter().map(|_| Scratch::file("play.png")).collect();
        let shots: Vec<Value> = moments
            .iter()
            .zip(&files)
            .map(|(at, file)| json!({ "at": at, "path": file.path() }))
            .collect();
        let mut asked = play.rest;
        asked.insert("seconds".to_string(), json!(play.seconds));
        asked.insert("pictures".to_string(), json!(shots));
        let mut read = self.sessions.ask("play", Value::Object(asked))?;
        // The files are gone once this returns, so their moments stand for them.
        read["pictures"] = json!(moments);
        let status = self.sessions.ask("session-status", json!({}))?;
        if let Some(errors) = status["errors"].as_array().filter(|e| !e.is_empty()) {
            read["errors"] = errors.iter().map(|e| e["message"].clone()).collect();
        }
        let pictures = files
            .iter()
            .map(|file| {
                let shot = std::fs::read(file.path())
                    .map_err(|e| format!("the picture could not be read: {e}"))?;
                picture::shrink(&shot, WIDTH)
            })
            .collect::<Result<_, String>>()?;
        Ok(Look {
            text: read.to_string(),
            pictures,
        })
    }
}

// Count a play of the task's, unless it has had them all.
fn take_play(looking: &mut Looking) -> Result<(), String> {
    if looking.played >= PLAYS {
        return Err(format!(
            "a task gets {PLAYS} plays, and this one has had them; finish from what you saw"
        ));
    }
    looking.played += 1;
    Ok(())
}
