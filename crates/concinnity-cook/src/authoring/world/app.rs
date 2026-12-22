use super::line::parse_entry;
use crate::authoring::registry::RegisteredType;
use concinnity_engine::components::cook::AppConfig;

/// The file a first `cn add` in a directory with no application starts one in.
pub const APP_JSONL: &str = "app.jsonl";

/// The application a file declares: what its own `AppConfig` line says of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredApp {
    /// The line's `name`, or the default name when the line leaves it unset.
    pub name: String,
    /// The `preview` image the line names, as written, when it names one.
    pub preview: Option<String>,
}

/// The application `text` declares, read from its own `AppConfig` line.
/// `None` when no line of `text` declares an `AppConfig`.
///
/// Only the file's own lines count, not what it includes, so a file that
/// includes another application's file is not an application itself. Lines
/// that do not parse are skipped; validating them is `check`'s job. Only a
/// line that spells the type's name is parsed, so a long file costs one pass
/// over its text.
pub fn declared_app(text: &str) -> Option<DeclaredApp> {
    let kind = RegisteredType::AppConfig.as_str();
    let entry = text
        .lines()
        .filter(|line| line.contains(kind))
        .filter_map(|line| parse_entry(line.trim()).ok())
        .find(|entry| entry.get("type").and_then(serde_json::Value::as_str) == Some(kind))?;
    // Args that do not parse are the defaults.
    let args: AppConfig = entry
        .get("args")
        .and_then(|args| serde_json::from_value(args.clone()).ok())
        .unwrap_or_default();
    let preview = args.preview.trim();
    Some(DeclaredApp {
        preview: (!preview.is_empty()).then(|| preview.to_string()),
        name: if args.name.is_empty() {
            AppConfig::default().name
        } else {
            args.name
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn declared_app_name(text: &str) -> Option<String> {
        declared_app(text).map(|app| app.name)
    }

    fn declared_app_preview(text: &str) -> Option<String> {
        declared_app(text)?.preview
    }

    #[test]
    fn a_file_with_an_app_config_line_is_named_by_it() {
        let text = "// Arena\n[\"Window\",{}]\n[\"AppConfig\",{\"name\":\"Arena\"}]\n";
        assert_eq!(declared_app_name(text).as_deref(), Some("Arena"));
    }

    #[test]
    fn an_unnamed_app_config_takes_the_default_name() {
        let default = AppConfig::default().name;
        assert_eq!(
            declared_app_name("[\"AppConfig\"]\n"),
            Some(default.clone())
        );
        assert_eq!(
            declared_app_name("[\"AppConfig\",{\"name\":\"\"}]\n"),
            Some(default)
        );
    }

    #[test]
    fn a_file_without_an_app_config_line_is_not_an_application() {
        assert_eq!(declared_app_name(""), None);
        assert_eq!(
            declared_app_name("[\"Include\",{\"path\":\"app.jsonl\"}]\n"),
            None
        );
    }

    // A malformed line elsewhere does not hide the application, and a malformed
    // AppConfig line does not declare one.
    #[test]
    fn lines_that_do_not_parse_are_skipped() {
        let text = "{ not json\n[\"AppConfig\",{\"name\":\"Kept\"}]\n";
        assert_eq!(declared_app_name(text).as_deref(), Some("Kept"));
        assert_eq!(declared_app_name("[\"AppConfig\",{\"name\":\n"), None);
    }

    // Another entry that spells the type's name in a string, or a line that
    // spells it and does not parse, is not the application's line.
    #[test]
    fn a_line_that_only_mentions_the_type_is_passed_over() {
        let text = "[\"Note\",{\"text\":\"see the AppConfig below\",\"name\":\"No\"}]\n\
                    // AppConfig goes here\n\
                    [\"AppConfig\",{\"name\":\"Arena\",\"preview\":\"p.png\"}]\n";
        assert_eq!(
            declared_app(text),
            Some(DeclaredApp {
                name: "Arena".to_string(),
                preview: Some("p.png".to_string()),
            })
        );
        let mentioned = "[\"Note\",{\"text\":\"AppConfig\"}]\n{ AppConfig\n";
        assert_eq!(declared_app(mentioned), None);
    }

    #[test]
    fn the_preview_is_the_app_config_lines_own() {
        let text = "[\"AppConfig\",{\"name\":\"Arena\",\"preview\":\"art/preview.png\"}]\n";
        assert_eq!(
            declared_app_preview(text).as_deref(),
            Some("art/preview.png")
        );
        assert_eq!(
            declared_app_preview("[\"AppConfig\",{\"name\":\"Arena\"}]\n"),
            None
        );
        assert_eq!(
            declared_app_preview("[\"AppConfig\",{\"preview\":\" \"}]\n"),
            None
        );
        assert_eq!(
            declared_app_preview("[\"Include\",{\"path\":\"app.jsonl\"}]\n"),
            None
        );
    }
}
