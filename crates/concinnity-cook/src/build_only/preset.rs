//! Preset file loading utilities shared by the expansion modules. A preset is a
//! named JSON snippet anywhere under the build's assets folder, or in its
//! `<subdir>/` (palettes, prefabs, light_rigs, shots), that an authored asset
//! references by name; the cook pipeline inlines it at build time. Build-only, so it lives
//! here rather than in the runtime foundation.

use concinnity_host::store::source::Root;
use std::path::{Path, PathBuf};

// The file of that name, or the one its name leads to from `<subdir>/`, when a
// build may read it.
fn find_preset_path(filename: &str, subdir: &str, root: Option<&Root>) -> Option<PathBuf> {
    let root = root?;
    root.preset(filename).or_else(|| {
        let path = root.presets().join(subdir).join(filename);
        (path.exists() && root.check(&path).is_ok()).then_some(path)
    })
}

/// Load the JSON object in `<name>.json`, found anywhere under the folder
/// `root` keeps its presets in. `Null` when a build may read none of that name.
pub fn load_preset_obj(name: &str, subdir: &str, root: Option<&Root>) -> serde_json::Value {
    let filename = format!("{name}.json");
    let path = find_preset_path(&filename, subdir, root);
    let Some(path) = path else {
        return serde_json::Value::Null;
    };
    read_preset_json(&path)
}

// A preset file's contents, or Null when it cannot be read or parsed: a
// malformed preset falls back to the type defaults rather than failing the
// build. Split out so both outcomes are testable against a temp file.
fn read_preset_json(path: &Path) -> serde_json::Value {
    let content = match std::fs::read_to_string(path) {
        Ok(content) => content,
        Err(err) => {
            tracing::warn!(
                "preset {} could not be read, using type defaults: {err}",
                path.display()
            );
            return serde_json::Value::Null;
        }
    };
    match serde_json::from_str::<serde_json::Value>(&content) {
        Ok(value) => value,
        Err(err) => {
            tracing::warn!(
                "preset {} could not be parsed, using type defaults: {err}",
                path.display()
            );
            serde_json::Value::Null
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_preset_obj_reads_the_named_subdir() {
        let dir = tempfile::tempdir().unwrap();
        let rigs = dir.path().join("light_rigs");
        std::fs::create_dir_all(&rigs).unwrap();
        std::fs::write(rigs.join("noon.json"), r#"{"args":{"lights":[]}}"#).unwrap();

        let root = Root::at(dir.path());
        let v = load_preset_obj("noon", "light_rigs", Some(&root));
        assert!(v["args"]["lights"].is_array());
        // A name with no preset file, and a build with no asset search root at
        // all, both read as Null.
        assert!(load_preset_obj("absent", "light_rigs", Some(&root)).is_null());
        assert!(load_preset_obj("noon", "light_rigs", None).is_null());
    }

    #[test]
    fn preset_path_resolves_under_the_subdir() {
        let dir = tempfile::tempdir().unwrap();
        let shots = dir.path().join("shots");
        std::fs::create_dir_all(&shots).unwrap();
        std::fs::write(shots.join("wide.json"), "{}").unwrap();

        std::fs::create_dir_all(shots.join("set")).unwrap();
        std::fs::write(shots.join("set/far.json"), "{}").unwrap();
        std::fs::write(dir.path().join("outside.json"), "{}").unwrap();

        let root = Root::at(dir.path());
        let find = |name: &str, root: &Root| find_preset_path(name, "shots", Some(root));
        assert_eq!(find("wide.json", &root), Some(shots.join("wide.json")));
        assert_eq!(
            find("set/far.json", &root),
            Some(shots.join("set/far.json"))
        );
        assert_eq!(find("other.json", &root), None);
        // A name that climbs out of the root names nothing.
        let held = Root::at(&shots);
        assert_eq!(find("../../outside.json", &held), None);
    }

    #[test]
    fn preset_json_parses_into_a_value() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rig.json");
        std::fs::write(&path, r#"{"args":{"lights":[{"kind":"point"}]}}"#).unwrap();
        let v = read_preset_json(&path);
        assert_eq!(v["args"]["lights"][0]["kind"], "point");
    }

    // A malformed preset reads as Null, so the referencing asset falls back to
    // its type defaults instead of failing the build.
    #[test]
    fn malformed_preset_json_reads_as_null() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("broken.json");
        std::fs::write(&path, "{ not json").unwrap();
        assert!(read_preset_json(&path).is_null());
    }

    #[test]
    fn unreadable_preset_path_reads_as_null() {
        assert!(read_preset_json(Path::new("/no/such/preset.json")).is_null());
    }
}
