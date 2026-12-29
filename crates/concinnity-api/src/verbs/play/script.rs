//! What the player does in a play, and the window input each frame gets from it.

use concinnity_engine::components::{InputKey, KeyEvent, KeyMods, KeyPress};
use concinnity_engine::ecs::World;
use concinnity_engine::input::mailbox::InputMailbox;
use concinnity_engine::input::snapshot::{InputPacket, InputSnapshot};
use concinnity_engine::protocol::MenuActive;
use concinnity_engine::render::world_load::world_scan::CursorPolicy;
use serde::Deserialize;
use serde_json::{Value, json};

use super::reached;

// The most inputs one play takes.
const MOST: usize = 200;

// The key the window reports as a pulse of its own, not as an `InputKey`.
const ESCAPE: &str = "Escape";

/// One input as a call gives it.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub(super) struct Input {
    at: f32,
    #[serde(rename = "for")]
    lasts: Option<f32>,
    key: Option<String>,
    click: Option<Vec<f32>>,
    turn: Option<Vec<f32>>,
}

// How long an input lasts when it does not say, in seconds.
const TAP: f32 = 0.1;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Does {
    Key(InputKey),
    Escape,
    // A press at these shares of the window's width and height.
    Click([f32; 2]),
    // This much mouse motion over the input's time, in pixels.
    Turn([f32; 2]),
}

#[derive(Debug)]
struct Act {
    at: f32,
    lasts: f32,
    does: Does,
    begun: bool,
    // The share of its motion made so far.
    turned: f32,
    // Why the window drops it for a player, once it has.
    dropped: Option<&'static str>,
}

const CLICK_DROPPED: &str =
    "the mouse steers the camera at that moment, so a player's click does nothing";
const TURN_DROPPED: &str = "the mouse is free at that moment, so moving it turns nothing";
const ESCAPE_DROPPED: &str =
    "Escape only frees a player's mouse here, and the world never hears it";

// What a window does with a player's mouse.
#[derive(Debug, Clone, Copy)]
struct Mouse {
    captured: bool,
    hears_escape: bool,
}

impl Mouse {
    // The mouse as the frame that `world` drew last left it.
    fn of(world: &World) -> Self {
        let menu = world.resource::<MenuActive>().is_some_and(|menu| menu.0);
        let policy = world.resource::<CursorPolicy>();
        Self {
            captured: policy.is_some_and(|policy| policy.captures(menu)),
            hears_escape: policy.is_none_or(|policy| policy.hears_escape()),
        }
    }
}

/// The inputs of a play, as far as it has gone.
#[derive(Debug)]
pub(super) struct Script {
    acts: Vec<Act>,
    // Where the last click was, which the pointer stays at.
    pointer: Option<[f32; 2]>,
}

impl Script {
    /// The script of `inputs`, for a play of `seconds`.
    ///
    /// # Errors
    ///
    /// When there are too many, or one does nothing a player can, or starts
    /// outside the play.
    pub(super) fn new(inputs: Vec<Input>, seconds: f32) -> Result<Self, String> {
        if inputs.len() > MOST {
            return Err(format!("play: takes at most {MOST} inputs"));
        }
        let acts = inputs
            .into_iter()
            .enumerate()
            .map(|(i, input)| {
                Act::new(input, seconds).map_err(|e| format!("play: input {}: {e}", i + 1))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            acts,
            pointer: None,
        })
    }

    /// Give `world`'s next tick the input of the frame starting `at` seconds
    /// into the play and lasting `dt`, in place of what the window sampled.
    pub(super) fn press(&mut self, world: &mut World, at: f32, dt: f32) {
        let mouse = Mouse::of(world);
        // What the window says of itself stays: its size, and whether it shows.
        let (window, sampled_us) = world
            .resource_mut::<InputMailbox>()
            .and_then(InputMailbox::take)
            .unwrap_or_default();
        let raw = self.sample(at, dt, window.viewport, mouse);
        let packet = InputPacket {
            raw,
            cursor_outside_window: self.pointer.is_none(),
            sole: true,
            ..window
        };
        InputMailbox::deposit_in(world.context().resources, packet, sampled_us);
    }

    /// The inputs a player at the window could not have made, by their place in
    /// the list from 1, and why.
    pub(super) fn dropped(&self) -> Vec<Value> {
        self.acts
            .iter()
            .enumerate()
            .filter_map(|(i, act)| Some(json!({ "input": i + 1, "why": act.dropped? })))
            .collect()
    }

    fn sample(&mut self, at: f32, dt: f32, viewport: (f32, f32), mouse: Mouse) -> InputSnapshot {
        let mut raw = InputSnapshot::default();
        let mut pressed = Vec::new();
        for act in &mut self.acts {
            // An input shorter than a frame still has one of its own.
            let begins = !act.begun && reached(at, act.at);
            act.begun |= begins;
            if !begins && (!act.begun || reached(at, act.at + act.lasts)) {
                continue;
            }
            match act.does {
                Does::Key(key) => {
                    raw.held.set(key, true);
                    if begins {
                        pressed.push(key);
                    }
                }
                Does::Escape if !mouse.hears_escape => act.dropped = Some(ESCAPE_DROPPED),
                Does::Escape => raw.escape |= begins,
                Does::Click(_) if begins && mouse.captured => act.dropped = Some(CLICK_DROPPED),
                // A press the window dropped is not one held down either.
                Does::Click(_) if act.dropped.is_some() => {}
                Does::Click(at) => {
                    self.pointer = Some(at);
                    raw.left_click |= begins;
                    raw.left_button_down = true;
                }
                Does::Turn([dx, dy]) => {
                    let share = act.turn_to(at + dt);
                    if mouse.captured {
                        raw.mouse_dx += dx * share;
                        raw.mouse_dy += dy * share;
                    } else {
                        act.dropped = Some(TURN_DROPPED);
                    }
                }
            }
        }
        let [x, y] = self.pointer.unwrap_or([-1.0; 2]);
        (raw.mouse_x, raw.mouse_y) = match self.pointer {
            Some(_) => (x * viewport.0, y * viewport.1),
            None => (x, y),
        };
        let mods = KeyMods {
            shift: raw.held.contains(InputKey::Shift),
            ctrl: raw.held.contains(InputKey::Control),
            alt: raw.held.contains(InputKey::Alt),
            cmd: false,
        };
        raw.key_events = pressed
            .into_iter()
            .map(|key| KeyEvent::Press(KeyPress::new(key, mods)))
            .collect();
        raw
    }
}

impl Act {
    fn new(input: Input, seconds: f32) -> Result<Self, String> {
        let lasts = input.lasts.unwrap_or(TAP);
        if !(0.0..seconds).contains(&input.at) {
            return Err(format!(
                "'at' is from 0 to before the play ends at {seconds}"
            ));
        }
        if !(lasts >= 0.0 && lasts.is_finite()) {
            return Err("'for' is 0 or more".to_string());
        }
        let does = match (input.key, input.click, input.turn) {
            (Some(name), None, None) => key(&name)?,
            (None, Some(share), None) => match share[..] {
                [x, y] if (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y) => {
                    Does::Click([x, y])
                }
                _ => return Err("'click' is `[x, y]`, each from 0 to 1".to_string()),
            },
            (None, None, Some(by)) => match by[..] {
                [dx, dy] => Does::Turn([dx, dy]),
                _ => return Err("'turn' is `[right, down]`".to_string()),
            },
            _ => return Err("give one of 'key', 'click' and 'turn'".to_string()),
        };
        Ok(Self {
            at: input.at,
            lasts,
            does,
            begun: false,
            turned: 0.0,
            dropped: None,
        })
    }

    // The share of its motion a frame that ends at `until` makes.
    fn turn_to(&mut self, until: f32) -> f32 {
        let whole = if reached(until, self.at + self.lasts) {
            1.0
        } else {
            (until - self.at) / self.lasts
        };
        let share = whole - self.turned;
        self.turned = whole;
        share
    }
}

fn key(name: &str) -> Result<Does, String> {
    if name.eq_ignore_ascii_case(ESCAPE) {
        return Ok(Does::Escape);
    }
    InputKey::ALL
        .iter()
        .find(|key| {
            [key.name(), key.display_name()]
                .iter()
                .any(|known| known.eq_ignore_ascii_case(name))
        })
        .map(|&key| Does::Key(key))
        .ok_or_else(|| {
            let known: Vec<&str> = InputKey::ALL.iter().map(|key| key.name()).collect();
            format!("no key '{name}' (known: {ESCAPE}, {})", known.join(", "))
        })
}
