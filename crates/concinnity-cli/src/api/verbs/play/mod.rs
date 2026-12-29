//! The verb that plays the running world: it presses the keys and moves the
//! mouse it is told to, frame by frame and in place of the window's own, and
//! reports the variables and positions asked for as they change.
//!
//!   script  the inputs, and the window input each frame gets from them
//!   record  what is read off the world on the way

mod record;
mod script;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::path::Path;

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::ecs::World;
use concinnity_engine::protocol::FrameTime;
use concinnity_engine::render::backend::RenderBackend;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use record::Record;
use script::Script;

use super::render::clear_for_capture;
use crate::api::call::Call;
use crate::api::handoff::render_handoff;
use crate::api::topic::Topic;
use crate::api::verb::{Access, Args, Kind, Param, Reply, Verb, optional, required};

/// The verb's name.
pub(in crate::api) const PLAY: &str = "play";

// The longest one call plays, in seconds.
const LONGEST: f32 = 30.0;

// The most pictures one call takes.
const MOST_PICTURES: usize = 16;

// How far short of a moment a frame may start and still count as at it, so the
// rounding of summed frame times moves nothing to the next frame.
const EARLY: f32 = 0.001;

/// Why a play ended whose application a save started again.
pub(in crate::api) const RESTARTED: &str =
    "play: the application restarted, as one of its files was saved; play it again";

// How one input is given.
const INPUT_FIELDS: &[Param] = &[
    optional(
        "at",
        Kind::Number,
        "When it starts, in seconds from the start of the play. Defaults to 0.",
    ),
    optional(
        "for",
        Kind::Number,
        "How long it lasts, in seconds. Defaults to 0.1.",
    ),
    optional(
        "key",
        Kind::Name,
        "The key to hold down, such as `W`, `Space`, `Shift`, `Up`, `Enter` or `Escape`; omit for a click or a turn.",
    ),
    optional(
        "click",
        Kind::NumberList,
        "Where to press the left mouse button, as `[x, y]` shares of the window's width and height from its top left corner; omit for a key or a turn.",
    ),
    optional(
        "turn",
        Kind::NumberList,
        "How far to move the mouse to look around, as `[right, down]` in pixels over the time it lasts; omit for a key or a click.",
    ),
];

pub(in crate::api) const INPUTS: Param = optional(
    "inputs",
    Kind::Records(INPUT_FIELDS),
    "What the player does: each entry one of `key`, `click` or `turn`, at most 200, and several may go on at once. Defaults to nothing, which only watches.",
);

/// The parameters an agent's own play takes too.
pub(in crate::api) const SECONDS: Param = required(
    "seconds",
    Kind::Number,
    "How long to play, in the world's seconds, at most 30.",
);

pub(in crate::api) const VARIABLES: Param = optional(
    "variables",
    Kind::TextList,
    "The world variables to read, by name. Defaults to none.",
);

pub(in crate::api) const POSITIONS: Param = optional(
    "positions",
    Kind::TextList,
    "The assets whose positions to read, by `$id` or `<Type>#<ordinal>`: what a behavior's `position` reads, so a prop, a character or a camera. Defaults to none.",
);

pub(in crate::api) const EVERY: Param = optional(
    "every",
    Kind::Number,
    "Seconds between samples, of which there are at most 60. Defaults to 0.5.",
);

const PICTURE_FIELDS: &[Param] = &[
    required(
        "at",
        Kind::Number,
        "When to take it, in seconds from the start of the play.",
    ),
    required("path", Kind::Name, "The PNG file to write."),
];

pub(in crate::api) const VERBS: &[Verb] = &[Verb {
    name: PLAY,
    topic: Topic::World,
    description: "Play the running world for a while: press keys, click and look around as a player does, in place of the window's own keyboard and mouse, and read variables and positions on the way. Replies with `samples` taken as it goes, the lowest and highest value each had in any frame as `ranges`, `menu` in each sample taken while an open screen keeps the keys from the world, and in `dropped` each input a player at the window could not have made, such as a click while the mouse steers the camera.",
    access: Access::Mutating,
    params: &[
        SECONDS,
        INPUTS,
        VARIABLES,
        POSITIONS,
        EVERY,
        optional(
            "pictures",
            Kind::Records(PICTURE_FIELDS),
            "Frames to save as pictures, at most 16. Defaults to none.",
        ),
    ],
    run: play,
}];

/// How many frames a call with `arguments` plays in a session that steps `rate`
/// of them a second.
pub(in crate::api) fn frames(arguments: &Map<String, Value>, rate: NonZeroU32) -> u64 {
    let seconds = arguments.get("seconds").and_then(Value::as_f64);
    let seconds = seconds.unwrap_or_default().clamp(0.0, LONGEST.into());
    u64::saturating_from((seconds * f64::from(rate.get())).ceil())
}

#[derive(Deserialize)]
struct Asked {
    seconds: f32,
    #[serde(default)]
    inputs: Vec<script::Input>,
    #[serde(default)]
    variables: Vec<String>,
    #[serde(default)]
    positions: Vec<String>,
    #[serde(default = "half")]
    every: f32,
    #[serde(default)]
    pictures: Vec<Picture>,
}

#[derive(Deserialize)]
struct Picture {
    at: f32,
    path: String,
}

fn half() -> f32 {
    0.5
}

fn play(call: &Call<'_>, args: Args) -> Reply {
    let asked: Asked = args.parse()?;
    let paths: Vec<String> = asked.pictures.iter().map(|p| p.path.clone()).collect();
    let mut playing = Playing::new(asked)?;
    if !paths.is_empty() {
        clear_for_capture(call, &paths)?;
    }
    let mut reply = call.on_world_frames(move |world| playing.frame(world))?;
    if let Some(path) = paths.iter().find(|path| !Path::new(path).is_file()) {
        return Err(format!("play: {path} was not written (see the log)"));
    }
    if !paths.is_empty() {
        reply["pictures"] = json!(paths);
    }
    Ok(reply)
}

// Marks the world a play began in, as a save may start another in its place.
struct Played;

// A play under way.
struct Playing {
    script: Script,
    record: Record,
    seconds: f32,
    // Those still to take, the next one first.
    pictures: VecDeque<Picture>,
    // The moment of the play the last frame started at, once one has.
    at: Option<f32>,
    // Whether the time is up, and only pictures are waited for.
    over: bool,
}

impl Playing {
    fn new(mut asked: Asked) -> Result<Self, String> {
        if !(asked.seconds > 0.0 && asked.seconds <= LONGEST) {
            return Err(format!(
                "play: 'seconds' is more than 0 and at most {LONGEST}"
            ));
        }
        if asked.pictures.len() > MOST_PICTURES {
            return Err(format!("play: takes at most {MOST_PICTURES} pictures"));
        }
        if !asked
            .pictures
            .iter()
            .all(|p| (0.0..=asked.seconds).contains(&p.at))
        {
            return Err(format!(
                "play: a picture is taken from 0 to the end of the play at {}",
                asked.seconds
            ));
        }
        asked.pictures.sort_by(|a, b| a.at.total_cmp(&b.at));
        Ok(Self {
            script: Script::new(asked.inputs, asked.seconds)?,
            record: Record::new(
                asked.variables,
                asked.positions,
                (asked.seconds, asked.every),
            ),
            seconds: asked.seconds,
            pictures: asked.pictures.into(),
            at: None,
            over: false,
        })
    }

    // Start a frame of the play in `world`, ahead of its step, or end the play
    // with what was read.
    fn frame(&mut self, world: &mut World) -> Option<Reply> {
        let result = self.advance(world).transpose()?;
        world.remove_resource::<Played>();
        Some(result)
    }

    fn advance(&mut self, world: &mut World) -> Result<Option<Value>, String> {
        // The frame before's length, which this one is taken to have too.
        let dt = world
            .resource::<FrameTime>()
            .copied()
            .unwrap_or_default()
            .dt;
        let at = match self.at {
            None => {
                self.record.find(world)?;
                world.insert_resource(Played);
                0.0
            }
            Some(_) if world.resource::<Played>().is_none() => {
                return Err(RESTARTED.to_string());
            }
            Some(at) => at + dt,
        };
        self.at = Some(at);
        if !self.over {
            self.over = reached(at, self.seconds);
            self.record.see(world, at, self.over);
        }
        let due = |next: &Picture| self.over || reached(at, next.at);
        if self.pictures.front().is_some_and(due) {
            // One a frame, so the last of several asked for at once shows a
            // frame or two later than the first.
            if let Some(next) = self.pictures.pop_front() {
                backend(world)?
                    .request_capture(&next.path)
                    .map_err(|e| format!("play: {e}"))?;
            }
        } else if self.over {
            // The frames asked for have drawn, and their files are waited for.
            if let Ok(backend) = backend(world) {
                backend.finish_captures();
            }
            let mut reply = self.record.take();
            let dropped = self.script.dropped();
            if !dropped.is_empty() {
                reply["dropped"] = json!(dropped);
            }
            return Ok(Some(reply));
        }
        if !self.over {
            self.script.press(world, at, dt);
        }
        Ok(None)
    }
}

fn backend(world: &mut World) -> Result<&mut (dyn RenderBackend + 'static), String> {
    render_handoff(world)
        .backend
        .ok_or_else(|| "play: nothing is rendering".to_string())
}

// Whether a frame that starts at `at` is at or past `moment`.
fn reached(at: f32, moment: f32) -> bool {
    at + EARLY >= moment
}
