// `Screenshot` checks: each names a PNG file inside the screenshot directory,
// and no two name the same one.

use crate::world_builder::Diagnostic;
use std::collections::HashMap;

use crate::authoring::registry::RegisteredType;
use crate::authoring::world::WorldJsonlAsset;
use concinnity_engine::presentation::screenshot::{is_contained_file, is_png_file, normal_file};

/// A screenshot's `file` must be a relative path that stays inside the
/// screenshot directory and ends in `.png`.
pub(crate) fn check(name: &str, args: &serde_json::Value) -> Result<(), Diagnostic> {
    let file = args.get("file").and_then(|v| v.as_str()).unwrap_or("");
    let refused = if !is_contained_file(file) {
        "must be a relative path to a file inside the screenshot directory, with no `..` part or `:`"
    } else if !is_png_file(file) {
        "must end in `.png`, as the image is saved as a PNG"
    } else {
        return Ok(());
    };
    Err(Diagnostic::asset(
        "Screenshot",
        name,
        format!("`file` {file:?} {refused}"),
    ))
}

/// Two screenshots writing one file would overwrite each other.
pub(crate) fn check_unique_files(assets: &[WorldJsonlAsset], errors: &mut Vec<Diagnostic>) {
    let mut seen: HashMap<String, &str> = HashMap::new();
    for asset in assets
        .iter()
        .filter(|a| a.asset_type == RegisteredType::Screenshot)
    {
        let Some(file) = asset.args.get("file").and_then(|v| v.as_str()) else {
            continue;
        };
        if let Some(first) = seen.insert(normal_file(file), asset.id.as_str()) {
            errors.push(Diagnostic::asset(
                "Screenshot",
                &asset.id,
                format!("writes {file:?}, as Screenshot '{first}' does; give each its own file"),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shot(name: &str, file: &str) -> WorldJsonlAsset {
        WorldJsonlAsset {
            id: name.to_string(),
            asset_type: RegisteredType::Screenshot,
            args: serde_json::json!({ "seconds": 1.0, "file": file }),
        }
    }

    #[test]
    fn a_file_must_stay_in_the_screenshot_directory() {
        assert!(check("a", &serde_json::json!({"file": "beach.png"})).is_ok());
        for bad in [
            serde_json::json!({}),
            serde_json::json!({"file": "../beach.png"}),
            serde_json::json!({"file": "/tmp/beach.png"}),
            serde_json::json!({"file": "beach.png:stream"}),
            serde_json::json!({"file": "shots/"}),
        ] {
            assert!(
                check("a", &bad)
                    .unwrap_err()
                    .to_string()
                    .contains("inside the screenshot directory")
            );
        }
    }

    #[test]
    fn a_file_must_be_named_as_a_png() {
        assert!(check("a", &serde_json::json!({"file": "shots/Beach.PNG"})).is_ok());
        for bad in ["beach", "beach.jpg", "beach.png.sh"] {
            let refused = check("a", &serde_json::json!({ "file": bad })).unwrap_err();
            assert!(refused.to_string().contains("must end in `.png`"), "{bad}");
        }
    }

    #[test]
    fn two_screenshots_cannot_share_a_file() {
        let mut errors = Vec::new();
        check_unique_files(&[shot("a", "x.png"), shot("b", "y.png")], &mut errors);
        assert!(errors.is_empty());
        check_unique_files(
            &[shot("a", "x.png"), shot("b", "./sub/../x.png")],
            &mut errors,
        );
        assert!(errors.is_empty(), "refused by the file check instead");
        check_unique_files(&[shot("a", "x.png"), shot("b", "./x.png")], &mut errors);
        assert_eq!(errors.len(), 1);
        assert!(
            errors[0].to_string()
                == "Screenshot 'b': writes \"./x.png\", as Screenshot 'a' does; give each its own file",
            "{}",
            errors[0]
        );
    }
}
