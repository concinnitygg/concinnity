//! What a play reads off the world as it goes: the variables and positions it
//! was asked for, sampled now and then, and the range of each over every frame.

use concinnity_engine::components::{UiValue, VariableValues};
use concinnity_engine::ecs::World;
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_engine::protocol::{MenuActive, ScreenStack};
use concinnity_engine::simulation::behavior::position_of;
use concinnity_host::thread::asset_id;
use serde_json::{Map, Value, json};

use super::reached;

// The most samples one play takes, the first and the last among them.
const MOST: u8 = 60;

struct Variable {
    name: String,
    // The lowest and highest number it has held.
    range: Option<[f64; 2]>,
}

struct Position {
    name: String,
    // Set once the play begins.
    id: AssetId,
    // The lowest and highest corner of where it has been.
    range: Option<[[f32; 3]; 2]>,
}

/// What a play has read so far.
pub(super) struct Record {
    variables: Vec<Variable>,
    positions: Vec<Position>,
    every: f32,
    // The moment of the next sample.
    next: f32,
    samples: Vec<Value>,
    seconds: f32,
}

impl Record {
    /// A record of the world variables `variables` and of where the assets
    /// `positions` are, over a play of `seconds` sampled `every` so many.
    pub(super) fn new(
        variables: Vec<String>,
        positions: Vec<String>,
        (seconds, every): (f32, f32),
    ) -> Self {
        let variables = variables
            .into_iter()
            .map(|name| Variable { name, range: None })
            .collect();
        let positions = positions
            .into_iter()
            .map(|name| Position {
                name,
                id: AssetId::default(),
                range: None,
            })
            .collect();
        Self {
            variables,
            positions,
            every: every.max(seconds / f32::from(MOST - 2)),
            next: 0.0,
            samples: Vec::new(),
            seconds: 0.0,
        }
    }

    /// Find what is read in `world`.
    ///
    /// # Errors
    ///
    /// When it has no variable or asset of a name.
    pub(super) fn find(&mut self, world: &World) -> Result<(), String> {
        let values = world.resource::<VariableValues>().map(|held| &held.values);
        for Variable { name, .. } in &self.variables {
            if !values.is_some_and(|values| values.contains_key(name)) {
                let known: Vec<&str> = values
                    .into_iter()
                    .flat_map(|values| values.keys().map(String::as_str))
                    .collect();
                return Err(format!(
                    "play: no variable '{name}' to read (there are: {})",
                    if known.is_empty() {
                        "none".to_string()
                    } else {
                        known.join(", ")
                    }
                ));
            }
        }
        for position in &mut self.positions {
            position.id = asset_id::lookup(&position.name)
                .ok_or_else(|| format!("play: name '{}' not found", position.name))?;
        }
        Ok(())
    }

    /// Read `world` as it stands `at` seconds into the play, whose `last` frame
    /// is always sampled.
    pub(super) fn see(&mut self, world: &mut World, at: f32, last: bool) {
        self.seconds = at;
        if let Some(held) = world.resource::<VariableValues>() {
            for variable in &mut self.variables {
                if let Some(now) = held.values.get(&variable.name).and_then(number) {
                    let [low, high] = variable.range.unwrap_or([now; 2]);
                    variable.range = Some([low.min(now), high.max(now)]);
                }
            }
        }
        let ctx = world.context();
        for position in &mut self.positions {
            if let Some(now) = position_of(&ctx, position.id) {
                let [low, high] = position.range.unwrap_or([now; 2]);
                position.range = Some([
                    std::array::from_fn(|axis| low[axis].min(now[axis])),
                    std::array::from_fn(|axis| high[axis].max(now[axis])),
                ]);
            }
        }
        if last || reached(at, self.next) {
            self.next += self.every;
            let sample = self.sample(world, at);
            self.samples.push(sample);
        }
    }

    fn sample(&self, world: &mut World, at: f32) -> Value {
        let mut sample = json!({ "at": rounded(at.into()) });
        let values = world.resource::<VariableValues>();
        let variables: Map<String, Value> = self
            .variables
            .iter()
            .map(|Variable { name, .. }| {
                let value = values.and_then(|held| held.values.get(name));
                (name.clone(), value.map_or(Value::Null, shown))
            })
            .collect();
        // An open screen that pauses the world or takes its input leaves the
        // keys no effect in it.
        let menu = world.resource::<MenuActive>().is_some_and(|menu| menu.0)
            || world
                .resource::<ScreenStack>()
                .is_some_and(|screens| screens.captures_input);
        let ctx = world.context();
        let positions: Map<String, Value> = self
            .positions
            .iter()
            .map(|Position { name, id, .. }| {
                let now = position_of(&ctx, *id);
                (name.clone(), now.map_or(Value::Null, corner))
            })
            .collect();
        if !variables.is_empty() {
            sample["variables"] = Value::Object(variables);
        }
        if !positions.is_empty() {
            sample["positions"] = Value::Object(positions);
        }
        if menu {
            sample["menu"] = json!(true);
        }
        sample
    }

    /// All that was read, as the call's reply.
    pub(super) fn take(&mut self) -> Value {
        let mut ranges = json!({});
        for variable in &self.variables {
            if let Some([low, high]) = variable.range {
                ranges["variables"][&variable.name] = json!([rounded(low), rounded(high)]);
            }
        }
        for position in &self.positions {
            if let Some([low, high]) = position.range {
                ranges["positions"][&position.name] = json!([corner(low), corner(high)]);
            }
        }
        json!({
            "seconds": rounded(self.seconds.into()),
            "samples": std::mem::take(&mut self.samples),
            "ranges": ranges,
        })
    }
}

// The number a variable holds, `None` for a flag, a vector or text.
fn number(value: &UiValue) -> Option<f64> {
    match value {
        UiValue::Int(i) => Some((*i).into()),
        UiValue::Float(f) => Some((*f).into()),
        UiValue::Bool(_) | UiValue::Text(_) => None,
    }
}

fn shown(value: &UiValue) -> Value {
    match value {
        UiValue::Bool(b) => json!(b),
        UiValue::Int(i) => json!(i),
        UiValue::Float(f) => json!(rounded((*f).into())),
        UiValue::Text(text) => json!(text),
    }
}

fn corner(at: [f32; 3]) -> Value {
    json!(at.map(|axis| rounded(axis.into())))
}

// To the thousandth, which is as close as a reply needs.
fn rounded(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}
