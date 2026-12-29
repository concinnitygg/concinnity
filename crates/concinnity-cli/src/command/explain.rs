//! Print one asset's effective entry from the expanded assets: the full JSONL
//! line as the build sees it, pasteable into a .jsonl file verbatim. This is the
//! override path for injected defaults and expanded assets, which have no line
//! in the authored file to copy from. An anonymous asset is named by its
//! `<Type>#<ordinal>` label, and its line declares no `$id`.

use concinnity_cook::authoring::world::entry_line;

use crate::command::provenance;
use concinnity_api::project::Target;

/// Print one asset's effective entry from the expanded assets, with where
/// each value came from.
pub(crate) fn explain(name: &str, target: Target<'_>) -> std::io::Result<()> {
    let json_path = target.resolve()?;
    let content = std::fs::read_to_string(&json_path)?;
    let root = concinnity_api::project::root();
    let source = concinnity_cook::WorldSource::file(&content, &json_path, root.as_ref());

    let loaded = concinnity_cook::prepare_world(source)
        .map_err(|errs| concinnity_api::authoring::report_validation_errors(errs.diagnostics()))?;

    let Some(asset) = loaded.assets.iter().find(|a| a.id == name) else {
        let mut close: Vec<&str> = loaded
            .assets
            .iter()
            .map(|a| a.id.as_str())
            .filter(|n| n.contains(name))
            .take(5)
            .collect();
        close.sort_unstable();
        let hint = if close.is_empty() {
            String::new()
        } else {
            format!("; close matches: {}", close.join(", "))
        };
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("no asset named '{name}' among the expanded assets{hint}"),
        ));
    };

    let line = entry_line(&asset.to_entry())?;

    println!("// {}", provenance(&loaded, &asset.id));
    println!("{line}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_world(content: &str) -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("world.jsonl");
        std::fs::write(&path, content).unwrap();
        (dir, path.to_string_lossy().into_owned())
    }

    #[test]
    fn explain_prints_a_known_asset() {
        let (_dir, path) = write_world("[\"GraphicsConfig\",{\"$id\":\"gfx\"}]\n");
        explain("gfx", Target::file(&path)).unwrap();
    }

    #[test]
    fn explain_of_a_missing_explicit_world_is_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir
            .path()
            .join("absent.jsonl")
            .to_string_lossy()
            .into_owned();
        let err = explain("gfx", Target::file(&path)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
    }

    #[test]
    fn explain_resolves_an_anonymous_label() {
        let (_dir, path) = write_world("[\"GraphicsConfig\",{}]\n[\"Scene\"]\n");
        explain("Scene#0", Target::file(&path)).unwrap();
        assert!(explain("Scene#1", Target::file(&path)).is_err());
    }

    #[test]
    fn explain_of_an_unknown_name_offers_close_matches() {
        let (_dir, path) = write_world("[\"GraphicsConfig\",{\"$id\":\"gfx\"}]\n");
        let err = explain("gf", Target::file(&path)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        let msg = err.to_string();
        assert!(msg.contains("close matches"), "got: {msg}");
        assert!(msg.contains("gfx"), "got: {msg}");
    }

    #[test]
    fn explain_of_an_unknown_name_without_matches_has_no_hint() {
        let (_dir, path) = write_world("[\"GraphicsConfig\",{\"$id\":\"gfx\"}]\n");
        let err = explain("zzz_nothing", Target::file(&path)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(!err.to_string().contains("close matches"), "got: {err}");
    }

    #[test]
    fn explain_surfaces_validation_failures() {
        let (_dir, path) = write_world("[\"NotARealAssetType\",{\"$id\":\"odd\"}]\n");
        assert!(explain("odd", Target::file(&path)).is_err());
    }
}
