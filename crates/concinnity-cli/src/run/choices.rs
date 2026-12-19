// What an application's own source chooses, which the person's defaults leave
// alone.

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::WorldJsonlAsset;
use concinnity_engine::launch::AppChoices;

// The `$id` of the stats HUD the cook adds beside a main menu.
const INJECTED_HUD: &str = "stat_hud";

/// What the app whose expanded entries are `assets` chooses for itself: a
/// window mode when its `Window` names one, and the stats HUD when it declares
/// or turns off its own.
pub(super) fn choices(assets: &[WorldJsonlAsset]) -> AppChoices {
    let says = |ty: RegisteredType, key: &str| {
        assets
            .iter()
            .any(|asset| asset.asset_type == ty && asset.args.get(key).is_some())
    };
    let own_hud = assets
        .iter()
        .any(|asset| asset.asset_type == RegisteredType::StatHud && asset.id != INJECTED_HUD);
    AppChoices {
        window_mode: says(RegisteredType::Window, "mode"),
        hud: own_hud || says(RegisteredType::EngineDefaults, "hud"),
    }
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    #[test]
    fn an_app_chooses_only_what_it_writes() {
        let chooses = |window_mode, hud| AppChoices { window_mode, hud };
        for (text, expected) in [
            (r#"["Window",{"title":"Arena"}]"#, chooses(false, false)),
            (r#"["Window",{"mode":"windowed"}]"#, chooses(true, false)),
            (r#"["EngineDefaults",{"hud":true}]"#, chooses(false, true)),
            (
                r#"["EngineDefaults",{"loading_overlay":false}]"#,
                chooses(false, false),
            ),
            (r#"["MainMenu",{"$id":"menu"}]"#, chooses(false, false)),
        ] {
            let dir = TempTree::new();
            let path = dir.write("app.jsonl", text);
            let (_, assets) = crate::authoring::build_world_and_assets(&path).unwrap();
            assert_eq!(choices(&assets), expected, "{text}");
        }
    }
}
