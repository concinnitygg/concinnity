//! `Spawner` argument checks.

use crate::world_builder::Diagnostic;
use concinnity_core::math::narrow_f32;
use concinnity_engine::components::Spawner;

/// Check a `Spawner`'s authored args: an interval that spawns at all is no
/// shorter than the runtime keeps.
pub(crate) fn check(name: &str, args: &serde_json::Value) -> Result<(), Diagnostic> {
    let Some(interval) = args.get("interval").and_then(serde_json::Value::as_f64) else {
        return Ok(());
    };
    if interval > 0.0 && narrow_f32(interval) < Spawner::MIN_INTERVAL {
        return Err(Diagnostic::asset(
            "Spawner",
            name,
            format!(
                "`interval` {interval} is too short; use at least {} seconds, or 0 to never spawn",
                Spawner::MIN_INTERVAL
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_interval_below_the_minimum_is_rejected() {
        for interval in [0.009, 1e-60] {
            let err = check("rain", &json!({"interval": interval}))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("'rain'") && err.contains("at least 0.01"),
                "{err}"
            );
        }
    }

    #[test]
    fn the_minimum_and_an_interval_that_never_spawns_pass() {
        for args in [
            json!({"interval": 0.01}),
            json!({"interval": 0.0}),
            json!({}),
        ] {
            assert!(check("rain", &args).is_ok(), "{args}");
        }
    }
}
