use super::line::parse_entry;
use crate::authoring::registry::RegisteredType;
use concinnity_engine::components::cook::AppConfig;

/// The file `cn init`, and a first `cn add` in a directory
/// with no application, start an application in.
pub const APP_JSONL: &str = "app.jsonl";

/// The name of the application `text` declares: the `name` of its own
/// `AppConfig` line, or the default name when the line leaves it unset. `None`
/// when no line of `text` declares an `AppConfig`.
///
/// Only the file's own lines count, not what it includes, so a file that
/// includes another application's file is not an application itself. Lines
/// that do not parse are skipped; validating them is `check`'s job.
pub fn declared_app_name(text: &str) -> Option<String> {
    declared_app(text).map(|args| {
        if args.name.is_empty() {
            AppConfig::default().name
        } else {
            args.name
        }
    })
}

/// The `preview` image the `AppConfig` line of `text` names, as written. `None`
/// when no line declares an `AppConfig` or it names no preview. Reads lines as
/// [`declared_app_name`] does.
pub fn declared_app_preview(text: &str) -> Option<String> {
    declared_app(text)
        .map(|args| args.preview.trim().to_string())
        .filter(|preview| !preview.is_empty())
}

// The args of `text`'s own `AppConfig` line, defaulted where they do not
// parse.
fn declared_app(text: &str) -> Option<AppConfig> {
    text.lines()
        .filter_map(|line| parse_entry(line.trim()).ok())
        .find(|entry| {
            entry.get("type").and_then(serde_json::Value::as_str)
                == Some(RegisteredType::AppConfig.as_str())
        })
        .map(|entry| {
            entry
                .get("args")
                .and_then(|args| serde_json::from_value(args.clone()).ok())
                .unwrap_or_default()
        })
}

#[cfg(test)]
mod tests {
    use super::*;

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
