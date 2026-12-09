// Checks the setting a settings-row asset (OptionSelect, Slider) binds, once,
// at expansion time.

use crate::world_builder::Diagnostic;
use concinnity_engine::settings::{SettingKey, SettingKind};

// The setting row asset `name` (an `asset_type`) binds. A missing key or a
// setting of another kind than `kind` is a build error naming the asset.
pub(super) fn row_setting(
    asset_type: &str,
    name: &str,
    setting: Option<SettingKey>,
    kind: SettingKind,
) -> Result<SettingKey, Diagnostic> {
    let key = setting.ok_or_else(|| Diagnostic::asset(asset_type, name, "missing `setting`"))?;
    if key.kind() != kind {
        return Err(Diagnostic::asset(
            asset_type,
            name,
            format!(
                "setting '{}' is a {:?} setting, not {kind:?}",
                key.as_str(),
                key.kind()
            ),
        ));
    }
    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::input::keymap::Bindable;

    #[test]
    fn a_setting_of_the_expected_kind_resolves() {
        assert_eq!(
            row_setting(
                "OptionSelect",
                "opt",
                Some(SettingKey::Vsync),
                SettingKind::Cycle
            ),
            Ok(SettingKey::Vsync)
        );
        assert_eq!(
            row_setting(
                "Slider",
                "sld",
                Some(SettingKey::Exposure),
                SettingKind::Slider
            ),
            Ok(SettingKey::Exposure)
        );
    }

    #[test]
    fn a_missing_setting_names_the_asset() {
        let err = row_setting("OptionSelect", "opt", None, SettingKind::Cycle)
            .unwrap_err()
            .to_string();
        assert_eq!(err, "OptionSelect 'opt': missing `setting`");
    }

    #[test]
    fn a_setting_of_another_kind_is_rejected() {
        let err = row_setting(
            "OptionSelect",
            "opt",
            Some(SettingKey::Exposure),
            SettingKind::Cycle,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("OptionSelect 'opt'"), "{err}");
        assert!(err.contains("'exposure' is a Slider setting"), "{err}");
        let jump = Some(SettingKey::KeyRebind(Bindable::Jump));
        assert!(row_setting("Slider", "sld", jump, SettingKind::Slider).is_err());
    }
}
