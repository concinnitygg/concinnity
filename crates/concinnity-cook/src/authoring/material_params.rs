//! Turning the names in a Material's `params` into its Shader's slots.
//!
//! A Material states its numbers by name and a Shader states the names in slot
//! order, so only the two together say which number goes where.

use concinnity_engine::gfx::render_types::MATERIAL_PARAM_COUNT;
use serde_json::Value;

use super::registry::RegisteredType;
use super::world::WorldJsonlAsset;
use crate::check::unknown_fields::closest;

/// The Shader a material with these args draws with: the one it names, else
/// the world's default, which is the first declared.
pub(crate) fn shader_of<'a>(
    material: &Value,
    assets: &'a [WorldJsonlAsset],
) -> Option<&'a WorldJsonlAsset> {
    let named = material
        .get("shader")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    assets
        .iter()
        .filter(|a| a.asset_type == RegisteredType::Shader)
        .find(|a| named.is_none_or(|name| a.id == name))
}

/// The names a Shader with these args lists, in slot order.
pub(crate) fn names(shader: &Value) -> Vec<String> {
    shader
        .get("params")
        .and_then(Value::as_array)
        .map_or_default(|names| {
            names
                .iter()
                .filter_map(|n| n.as_str().map(str::to_string))
                .collect()
        })
}

/// Each slot's number for a material with these args.
///
/// # Errors
///
/// Returns a message for each entry in `params` that gives no slot a number.
pub(crate) fn slots(
    material: &Value,
    assets: &[WorldJsonlAsset],
) -> Result<[f32; MATERIAL_PARAM_COUNT], Vec<String>> {
    let mut slots = [0.0; MATERIAL_PARAM_COUNT];
    let given = match material.get("params") {
        None | Some(Value::Null) => return Ok(slots),
        Some(Value::Object(given)) if given.is_empty() => return Ok(slots),
        Some(Value::Object(given)) => given,
        Some(_) => {
            return Err(vec![
                "`params` must be an object of numbers by name, such as `{\"glow\": 2.0}`"
                    .to_string(),
            ]);
        }
    };
    let Some(shader) = shader_of(material, assets) else {
        // A name that is no Shader's is an unresolved reference, reported as one.
        return if material.get("shader").is_some_and(Value::is_string) {
            Ok(slots)
        } else {
            Err(vec![
                "sets `params`, but the world has no Shader to read them".to_string(),
            ])
        };
    };
    let names = names(&shader.args);
    let mut errors = Vec::new();
    for (name, value) in given {
        let slot = names
            .iter()
            .position(|n| n == name)
            .and_then(|at| slots.get_mut(at));
        match (slot, number(value)) {
            (Some(slot), Some(number)) => *slot = number,
            (Some(_), None) => errors.push(format!("`params.{name}` must be a number")),
            (None, _) => errors.push(unlisted(name, &shader.id, &names)),
        }
    }
    if errors.is_empty() {
        Ok(slots)
    } else {
        Err(errors)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "a parameter is stored as an f32; one past its range is refused"
)]
fn number(value: &Value) -> Option<f32> {
    value.as_f64().map(|v| v as f32).filter(|v| v.is_finite())
}

fn unlisted(name: &str, shader: &str, names: &[String]) -> String {
    let message = format!("Shader '{shader}' lists no `{name}` in its `params`");
    match closest(name, names.iter().map(String::as_str)) {
        Some(near) => format!("{message}; did you mean `{near}`?"),
        None if names.is_empty() => format!("{message}, which is empty"),
        None => format!("{message}, which has `{}`", names.join("`, `")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::asset;
    use serde_json::json;

    fn world() -> Vec<WorldJsonlAsset> {
        let shader = |id, params: Value| {
            let args = json!({"fragment": "x.hlsl", "params": params});
            asset(id, RegisteredType::Shader, args)
        };
        vec![
            shader("first", json!(["speed"])),
            shader("neon", json!(["glow", "speed"])),
            shader("plain", json!([])),
        ]
    }

    #[test]
    fn a_name_fills_the_slot_its_shader_lists_it_at() {
        let params = json!({"speed": 3, "glow": 2.5});
        let of = |material: Value| slots(&material, &world()).unwrap()[..2].to_vec();
        assert_eq!(of(json!({"shader": "neon", "params": params})), [2.5, 3.0]);
        assert_eq!(
            of(json!({"shader": "neon", "params": {"speed": 3}})),
            [0.0, 3.0]
        );
        // With no shader named, the first declared is the one that draws it.
        assert_eq!(of(json!({"params": {"speed": 3}})), [3.0, 0.0]);
        assert_eq!(of(json!({"shader": "plain"})), [0.0, 0.0]);
    }

    #[test]
    fn what_fills_no_slot_is_an_error_saying_why() {
        for (material, message) in [
            (
                json!({"shader": "neon", "params": {"glw": 1.0}}),
                "Shader 'neon' lists no `glw` in its `params`; did you mean `glow`?",
            ),
            (
                json!({"shader": "neon", "params": {"brightness": 1.0}}),
                "Shader 'neon' lists no `brightness` in its `params`, which has `glow`, `speed`",
            ),
            (
                json!({"shader": "plain", "params": {"glow": 1.0}}),
                "Shader 'plain' lists no `glow` in its `params`, which is empty",
            ),
            (
                json!({"shader": "neon", "params": {"glow": "high"}}),
                "`params.glow` must be a number",
            ),
            (
                json!({"shader": "neon", "params": {"glow": 1e300}}),
                "`params.glow` must be a number",
            ),
            (
                json!({"shader": "neon", "params": [1.0, 2.0]}),
                "`params` must be an object of numbers by name, such as `{\"glow\": 2.0}`",
            ),
        ] {
            assert_eq!(slots(&material, &world()), Err(vec![message.to_string()]));
        }
        let alone = slots(&json!({"params": {"glow": 1.0}}), &[]).unwrap_err();
        assert!(alone[0].contains("no Shader to read them"), "{alone:?}");
    }

    // The cross-reference check reports a Shader that does not exist.
    #[test]
    fn a_missing_shader_is_left_to_the_reference_check() {
        let material = json!({"shader": "ghost", "params": {"glow": 1.0}});
        assert!(slots(&material, &world()).is_ok());
    }
}
