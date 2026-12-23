// Generated clips: the generator's args, and that its target has the joints it
// moves.

use crate::authoring::registry::RegisteredType;
use crate::authoring::world::WorldJsonlAsset;
use crate::world_builder::Diagnostic;

pub(crate) fn check_generated(assets: &[WorldJsonlAsset], errors: &mut Vec<Diagnostic>) {
    for clip in assets {
        if clip.asset_type != RegisteredType::Animation {
            continue;
        }
        if let Err(e) = crate::compile::character::clip::generate(assets, &clip.args) {
            errors.push(Diagnostic::asset("Animation", &clip.id, e));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The problem with a clip of `args` whose target is made from `mesh`.
    fn problem(mesh: serde_json::Value, args: serde_json::Value) -> Option<String> {
        let assets = [
            (RegisteredType::SkinnedMesh, "hero", mesh),
            (RegisteredType::Animation, "walk", args),
        ]
        .map(|(asset_type, id, args)| WorldJsonlAsset {
            id: id.to_string(),
            asset_type,
            args,
        });
        let mut errors = Vec::new();
        check_generated(&assets, &mut errors);
        errors.first().map(ToString::to_string)
    }

    #[test]
    fn a_generated_clip_needs_a_target_it_can_move() {
        let body = serde_json::json!({"body": {"rig": "humanoid"}});
        let walk = serde_json::json!({"target": "hero", "generator": "walk"});
        assert_eq!(problem(body.clone(), walk.clone()), None);

        // A joint has to come after its parent.
        for parent in [1, 2, 9] {
            let legs = serde_json::json!({"skeleton": [
                {"name": "root"}, {"name": "hips", "parent": parent}, {"name": "spine", "parent": 1},
            ]});
            let got = problem(legs, walk.clone()).unwrap();
            assert!(
                got.contains("`skeleton[1]` ('hips') has parent"),
                "got: {got}"
            );
        }

        let sourced = problem(serde_json::json!({"source": "hero.glb"}), walk).unwrap();
        assert!(sourced.contains("'hero' has neither"), "got: {sourced}");
        for (args, reason) in [
            (serde_json::json!({"generator": "walk"}), "needs a `target`"),
            (
                serde_json::json!({"target": "hero", "generator": "swim"}),
                "unknown generator 'swim'",
            ),
            (
                serde_json::json!({"target": "hero", "generator": "walk", "source": "a.glb"}),
                "remove `source`",
            ),
            (
                serde_json::json!({"target": "hero", "generator": "walk", "walk_speed": 0}),
                "`walk_speed` must be",
            ),
        ] {
            let got = problem(body.clone(), args).unwrap();
            assert!(got.contains(reason), "got: {got}");
        }
    }
}
