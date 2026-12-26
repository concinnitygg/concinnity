use std::collections::BTreeMap;

use concinnity_engine::TickAccumulator;
use concinnity_engine::components::{FrameInput, UiValue, VariableValues};
use concinnity_engine::ecs::System;
use concinnity_engine::input::mailbox::InputMailbox;
use concinnity_engine::input::snapshot::InputPacket;
use concinnity_engine::input::system::InputSystem;
use concinnity_engine::protocol::{MenuActive, SimTiming, WindowMinimized};

use super::*;
use concinnity_engine::render::world_load::world_scan::CursorPolicy;

use crate::api::verbs::testing::Engine;

const VIEWPORT: (f32, f32) = (800.0, 400.0);

// A world that reads input, with one variable, played frame by frame as a
// gated session does. The window reports `W` held throughout.
struct Stage {
    world: World,
    input: InputSystem,
    ticks: TickAccumulator,
}

impl Stage {
    fn new() -> Self {
        let mut stage = Self {
            world: World::new(),
            input: InputSystem::new(),
            ticks: TickAccumulator::default(),
        };
        stage.set("score", 0);
        stage
    }

    fn set(&mut self, name: &str, value: i32) {
        self.world.insert_resource(VariableValues {
            values: BTreeMap::from([(name.to_string(), UiValue::Int(value))]),
            revision: 0,
        });
    }

    // Play `asked`, calling `each` after every frame with its number and the
    // input the world read in it.
    fn play(
        &mut self,
        asked: Value,
        mut each: impl FnMut(&mut Self, u32, &FrameInput),
    ) -> Result<Value, String> {
        let asked: Asked = serde_json::from_value(asked).unwrap();
        let mut playing = Playing::new(asked)?;
        for frame in 0..10_000 {
            let mut window = InputPacket {
                viewport: VIEWPORT,
                window_minimized: true,
                ..InputPacket::default()
            };
            window
                .raw
                .held
                .set(concinnity_engine::components::InputKey::W, true);
            InputMailbox::deposit_in(self.world.context().resources, window, 7);
            if let Some(reply) = playing.frame(&mut self.world) {
                return reply;
            }
            self.ticks
                .publish_frame(&mut self.world, Some(SimTiming::TICK_RATE), 0.0, None);
            self.input.step(&mut self.world.context());
            let input = self.world.resource::<FrameInput>().unwrap().clone();
            each(self, frame, &input);
        }
        panic!("the play never ended");
    }
}

#[test]
fn a_key_is_pressed_once_and_held_for_its_time() {
    let mut stage = Stage::new();
    let (mut jumps, mut held, mut frames) = (Vec::new(), Vec::new(), 0);
    let inputs = json!([
        { "key": "space", "at": 0.5, "for": 0.25 },
        { "key": "Escape", "at": 0.75, "for": 0.0 },
    ]);
    let mut escapes = Vec::new();
    stage
        .play(
            json!({ "seconds": 1.0, "inputs": inputs }),
            |_, frame, input| {
                assert!(!input.forward, "the window's own keys are left out");
                assert_eq!(input.viewport, [800.0, 400.0]);
                jumps.extend(input.jump.then_some(frame));
                held.extend(input.jump_held.then_some(frame));
                escapes.extend(input.escape.then_some(frame));
                frames += 1;
            },
        )
        .unwrap();
    assert_eq!(jumps, [30]);
    assert_eq!(held, (30..45).collect::<Vec<_>>());
    assert_eq!(escapes, [45], "an input of no length still has a frame");
    assert_eq!(frames, 60);
    // What the window says of itself is kept.
    assert!(stage.world.resource::<WindowMinimized>().unwrap().0);
}

#[test]
fn a_click_lands_at_its_share_of_the_window_and_a_turn_adds_up() {
    let mut stage = Stage::new();
    let inputs = json!([
        { "click": [0.25, 0.5], "at": 0.5 },
        { "turn": [90.0, -30.0], "at": 0.1, "for": 0.4 },
    ]);
    // The mouse steers the camera until a menu opens.
    stage.world.insert_resource(CursorPolicy {
        menu_mode: true,
        capture_at_start: false,
    });
    let (mut clicks, mut turned) = (Vec::new(), [0.0, 0.0]);
    let reply = stage
        .play(
            json!({ "seconds": 1.0, "inputs": inputs }),
            |stage, frame, input| {
                stage.world.insert_resource(MenuActive(frame >= 29));
                if input.left_click {
                    clicks.push((frame, input.mouse_x, input.mouse_y));
                }
                turned[0] += input.mouse_dx;
                turned[1] += input.mouse_dy;
            },
        )
        .unwrap();
    assert!(reply["dropped"].is_null(), "{reply}");
    assert_eq!(clicks, [(30, 200.0, 200.0)]);
    assert!((turned[0] - 90.0).abs() < 0.01, "{turned:?}");
    assert!((turned[1] + 30.0).abs() < 0.01, "{turned:?}");
}

// Every window drops these for a player, so a control built on one works only
// in a play.
#[test]
fn what_a_player_could_not_do_does_nothing_and_is_named() {
    let inputs = json!([
        { "click": [0.5, 0.5] },
        { "key": "W" },
        { "key": "Escape" },
        { "turn": [90.0, 0.0] },
    ]);
    for (steered, expected) in [(true, [1, 3].as_slice()), (false, &[4])] {
        let mut stage = Stage::new();
        stage.world.insert_resource(CursorPolicy {
            menu_mode: false,
            capture_at_start: steered,
        });
        let asked = json!({ "seconds": 0.5, "inputs": inputs });
        let mut seen = [false; 3];
        let reply = stage
            .play(asked, |_, _, input| {
                seen[0] |= input.left_click || input.left_button_down;
                seen[1] |= input.escape;
                seen[2] |= input.mouse_dx > 0.0;
            })
            .unwrap();
        assert_eq!(seen, [!steered, !steered, steered]);
        let dropped = reply["dropped"].as_array().unwrap();
        let named: Vec<_> = dropped
            .iter()
            .map(|d| d["input"].as_u64().unwrap())
            .collect();
        assert_eq!(named, expected);
    }
}

// The score peaks between two samples, which its range still shows.
#[test]
fn a_reply_samples_what_it_reads_and_keeps_the_range_of_every_frame() {
    let mut stage = Stage::new();
    let asked = json!({ "seconds": 1.0, "variables": ["score"], "every": 0.5 });
    let reply = stage
        .play(asked, |stage, frame, _| {
            stage.set("score", if frame == 40 { 9 } else { 2 });
            stage.world.insert_resource(MenuActive(frame > 50));
        })
        .unwrap();
    assert_eq!(
        reply["samples"],
        json!([
            { "at": 0.0, "variables": { "score": 0 } },
            { "at": 0.5, "variables": { "score": 2 } },
            { "at": 1.0, "variables": { "score": 2 }, "menu": true },
        ])
    );
    assert_eq!(reply["ranges"]["variables"]["score"], json!([0.0, 9.0]));
}

#[test]
fn a_play_that_cannot_be_carried_out_says_why() {
    for (asked, why) in [
        (json!({ "seconds": 31.0 }), "'seconds' is"),
        (json!({ "variables": ["lives"] }), "there are: score"),
        (json!({ "positions": ["nobody"] }), "'nobody' not found"),
        (json!({ "inputs": [{ "key": "Jump" }] }), "no key 'Jump'"),
        (json!({ "inputs": [{ "key": "W", "at": 1.0 }] }), "'at' is"),
        (
            json!({ "inputs": [{ "click": [400.0, 200.0] }] }),
            "from 0 to 1",
        ),
        (json!({ "inputs": [{ "at": 0.5 }] }), "give one of"),
        (
            json!({ "pictures": [{ "at": 1.5, "path": "a.png" }] }),
            "to the end of the play",
        ),
        (
            json!({ "pictures": [{ "at": 0.0, "path": "a.png" }] }),
            "nothing is rendering",
        ),
    ] {
        let mut asked = asked;
        if asked["seconds"].is_null() {
            asked["seconds"] = json!(1.0);
        }
        let error = Stage::new().play(asked, |_, _, _| {}).unwrap_err();
        assert!(error.contains(why), "{error}");
    }
}

#[test]
fn a_world_started_in_place_of_the_played_one_ends_the_play() {
    let mut stage = Stage::new();
    let error = stage.play(json!({ "seconds": 1.0 }), |stage, frame, _| {
        if frame == 3 {
            *stage = Stage::new();
        }
    });
    assert_eq!(error, Err(RESTARTED.to_string()));
}

// The play runs over as many of the engine's frames as it asks for, though the
// call waits on another thread.
#[test]
fn the_verb_waits_for_the_last_frame_of_its_play() {
    let mut engine = Engine::new(World::new());
    let reply = engine.call("play", &json!({ "seconds": 0.5 })).unwrap();
    assert_eq!(reply["seconds"], 0.5);
}
