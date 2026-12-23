//! The clip an `Animation` with a `generator` asks for.

use concinnity_core::math::narrow_f32;

use super::frame::check_parents;
use super::{body, walk};
use crate::authoring::registry::RegisteredType;
use crate::authoring::world::WorldJsonlAsset;

/// Generate the clip of `animation`, or `None` when it names no generator.
/// `assets` holds its target, with the args it was authored with.
///
/// # Errors
///
/// Returns what is wrong with the clip's args or its target.
pub(crate) fn generate(
    assets: &[WorldJsonlAsset],
    animation: &serde_json::Value,
) -> Result<Option<walk::Walk>, String> {
    let text = |key: &str| animation.get(key).and_then(|v| v.as_str()).unwrap_or("");
    match text("generator") {
        "" => return Ok(None),
        walk::WALK => {}
        other => {
            return Err(format!(
                "unknown generator '{other}'; expected '{}'",
                walk::WALK
            ));
        }
    }
    if !text("source").is_empty()
        || animation
            .get("tracks")
            .is_some_and(|t| *t != serde_json::json!([]))
    {
        return Err("`generator` makes the clip; remove `source` and `tracks`".to_string());
    }
    let speed = match animation.get("walk_speed") {
        None => concinnity_engine::components::Animation::default().walk_speed,
        Some(speed) => speed
            .as_f64()
            .map(narrow_f32)
            .ok_or("`walk_speed` must be a number")?,
    };
    let travel = animation.get("root_motion") == Some(&serde_json::Value::Bool(true));
    let target = assets
        .iter()
        .find(|a| a.asset_type == RegisteredType::SkinnedMesh && a.id == text("target"))
        .ok_or("`generator` needs a `target` to make the clip for")?;
    let args = crate::compile::geometry::skinned_mesh_args(&target.args)?;
    let skeleton = match &args.body {
        Some(body) => body::skeleton(body, &args.skeleton)?,
        None if args.skeleton.is_empty() => {
            return Err(format!(
                "`generator` needs a target with a `body` or an inline `skeleton`, and '{}' has neither",
                target.id
            ));
        }
        None => {
            check_parents(&args.skeleton)?;
            args.skeleton
        }
    };
    walk::walk(&skeleton, speed, travel).map(Some)
}
