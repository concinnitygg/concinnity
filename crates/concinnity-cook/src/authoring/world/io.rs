// .jsonl I/O: parsing, serialization, and file-patch utilities. This is
// authoring input handling -- the compile pipeline and the editor read and
// rewrite .jsonl files through here. The shipped runtime plays compiled blobs
// and never touches a .jsonl file, so this lives in the build crate, not core.

use super::identity::{ID_KEY, entry_handles, is_label_of};
use super::line::{parse_world_jsonl, write_world_jsonl};
use crate::authoring::registry::RegisteredType;
use concinnity_host::store::source::Root;
use std::path::Path;

/// An asset entry after include resolution and type parsing.
#[derive(Clone, Debug)]
pub struct WorldJsonlAsset {
    /// The asset's handle: the `$id` it declares, or the `<Type>#<ordinal>`
    /// label a loaded world gives an anonymous entry.
    pub id: String,
    /// The asset's registered type.
    pub asset_type: RegisteredType,
    /// The asset's authored args, without the `$id`.
    pub args: serde_json::Value,
}

impl WorldJsonlAsset {
    /// Build a typed entry from a loaded JSON asset object, moving its `$id`
    /// out of the args.
    ///
    /// # Errors
    ///
    /// Returns an error, naming the asset, if it carries no `$id` or `type` is
    /// not an exact registered name.
    pub fn from_value(v: &serde_json::Value) -> Result<Self, String> {
        let type_str = v.get("type").and_then(|t| t.as_str());
        let mut args = v
            .get("args")
            .cloned()
            .filter(|a| !a.is_null())
            .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::default()));
        let Some(id) = take_entry_id_from_args(&mut args) else {
            return Err(format!(
                "asset of type '{}': missing `{ID_KEY}`",
                type_str.unwrap_or("")
            ));
        };
        let Some(type_str) = type_str else {
            return Err(format!("'{id}': missing `type` field"));
        };
        let asset_type = RegisteredType::parse(type_str)
            .ok_or_else(|| format!("'{id}': unknown type '{type_str}'"))?;
        Ok(Self {
            id,
            asset_type,
            args,
        })
    }

    /// The asset as a world line: its args with the `$id` declared, or none
    /// for an anonymous asset, whose label is not something a line can declare.
    pub fn to_entry(&self) -> serde_json::Value {
        let args = if self.is_anonymous() {
            self.args.clone()
        } else {
            super::identity::args_with_id(self.args.clone(), &self.id)
        };
        serde_json::json!({"type": self.asset_type.as_str(), "args": args})
    }

    /// Whether the asset declares no `$id` of its own, so its handle is the
    /// label it was loaded under and nothing can reference it.
    pub fn is_anonymous(&self) -> bool {
        is_label_of(&self.id, self.asset_type.as_str())
    }
}

fn take_entry_id_from_args(args: &mut serde_json::Value) -> Option<String> {
    match args.as_object_mut()?.remove(ID_KEY)? {
        serde_json::Value::String(id) => Some(id),
        _ => None,
    }
}

/// Read `src_path`, apply a fallible mutation to the asset list, and write
/// the result to `dst_path`, replacing it atomically so a failed write leaves
/// the old file whole. src and dst may be the same path or different. A link at
/// `dst_path` is followed, so the file it leads to changes and the link stays;
/// whether it may lead there is for the caller to check.
///
/// # Errors
///
/// Returns an error if `src_path` cannot be read or parsed, `f` fails, or the
/// result cannot be written to `dst_path`.
pub fn patch_world_jsonl_to<F>(src_path: &Path, dst_path: &Path, f: F) -> std::io::Result<()>
where
    F: FnOnce(&mut Vec<serde_json::Value>) -> std::io::Result<()>,
{
    let content = std::fs::read_to_string(src_path)?;

    let mut assets = parse_world_jsonl(&content).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Failed to parse {}: {e}", src_path.display()),
        )
    })?;

    f(&mut assets)?;

    let text = write_world_jsonl(&assets)?;
    // The rename would put the new file in a link's place.
    let dst = if dst_path.is_symlink() {
        dst_path.canonicalize()?
    } else {
        dst_path.to_path_buf()
    };
    concinnity_host::store::atomic::replace(&dst, |out| {
        std::io::Write::write_all(out, text.as_bytes())
    })
}

/// Read every entry's handle from a .jsonl file without a full parse, for error
/// messages: its `$id`, else its `<Type>#<ordinal>` label, counted over the
/// world with its includes resolved against the content root `root`.
///
/// # Errors
///
/// Returns an error if the file cannot be read or parsed, or an include does
/// not resolve.
pub fn known_names(json_path: &Path, root: Option<&Root>) -> std::io::Result<Vec<String>> {
    let invalid = |e: String| std::io::Error::new(std::io::ErrorKind::InvalidData, e);
    let content = std::fs::read_to_string(json_path)?;
    let assets = parse_world_jsonl(&content).map_err(|e| invalid(e.to_string()))?;
    let assets = crate::build_only::include::resolve_includes(assets, Some(json_path), root)
        .map_err(invalid)?;
    Ok(entry_handles(&assets).into_iter().flatten().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_value_parses_an_exact_type() {
        let asset = WorldJsonlAsset::from_value(
            &serde_json::json!({"type": "Prop", "args": {"$id": "p", "mesh": "m"}}),
        )
        .unwrap();
        assert_eq!(asset.id, "p");
        assert_eq!(asset.asset_type, RegisteredType::Prop);
        assert_eq!(asset.args["mesh"], "m");
    }

    #[test]
    fn from_value_defaults_missing_args_to_an_empty_object() {
        let asset = WorldJsonlAsset::from_value(
            &serde_json::json!({"type": "Window", "args": {"$id": "w"}}),
        )
        .unwrap();
        assert_eq!(asset.args, serde_json::json!({}));
    }

    // A loaded world gives every entry a `$id`, so one without is not loaded.
    #[test]
    fn from_value_rejects_a_missing_id() {
        let err = WorldJsonlAsset::from_value(&serde_json::json!({"type": "Prop"})).unwrap_err();
        assert!(err.contains("missing `$id`"), "{err}");
    }

    #[test]
    fn from_value_moves_the_id_out_of_the_args() {
        let asset = WorldJsonlAsset::from_value(
            &serde_json::json!({"type": "Prop", "args": {"$id": "p", "mesh": "m"}}),
        )
        .unwrap();
        assert_eq!(asset.args, serde_json::json!({"mesh": "m"}));
        assert!(!asset.is_anonymous());
    }

    #[test]
    fn a_label_of_its_own_type_marks_the_asset_anonymous() {
        let labeled = |ty: &str, id: &str| {
            WorldJsonlAsset::from_value(&serde_json::json!({"type": ty, "args": {"$id": id}}))
                .unwrap()
        };
        assert!(labeled("Prop", "Prop#3").is_anonymous());
        assert!(!labeled("Screen", "MainMenu#0").is_anonymous());
        assert!(!labeled("Prop", "Prop#3_body").is_anonymous());
    }

    #[test]
    fn to_entry_declares_the_id_unless_anonymous() {
        let asset = |id: &str| {
            WorldJsonlAsset::from_value(
                &serde_json::json!({"type": "Prop", "args": {"$id": id, "mesh": "m"}}),
            )
            .unwrap()
        };
        assert_eq!(
            asset("crate").to_entry(),
            serde_json::json!({"type": "Prop", "args": {"$id": "crate", "mesh": "m"}})
        );
        assert_eq!(
            asset("Prop#2").to_entry(),
            serde_json::json!({"type": "Prop", "args": {"mesh": "m"}})
        );
    }

    #[test]
    fn from_value_rejects_a_missing_type() {
        let err =
            WorldJsonlAsset::from_value(&serde_json::json!({"args": {"$id": "p"}})).unwrap_err();
        assert!(
            err.contains("'p'") && err.contains("missing `type`"),
            "{err}"
        );
    }

    #[test]
    fn from_value_rejects_an_unknown_type() {
        let err = WorldJsonlAsset::from_value(
            &serde_json::json!({"type": "Gizmo", "args": {"$id": "p"}}),
        )
        .unwrap_err();
        assert!(err.contains("'p'") && err.contains("'Gizmo'"), "{err}");
    }

    #[test]
    fn from_value_rejects_inexact_spellings() {
        for ty in ["prop", "PROP", "color_lut", "Color_Lut", "colorlut"] {
            let err =
                WorldJsonlAsset::from_value(&serde_json::json!({"type": ty, "args": {"$id": "a"}}))
                    .unwrap_err();
            assert!(err.contains("'a'") && err.contains(ty), "{ty}: {err}");
        }
    }

    #[test]
    fn patch_world_jsonl_to_applies_mutation() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("world.jsonl");
        let dst = dir.path().join("out.jsonl");
        std::fs::write(&src, "[\"Logger\",{\"$id\":\"a\"}]\n").unwrap();

        patch_world_jsonl_to(&src, &dst, |assets| {
            assets.push(serde_json::json!({"type":"Window","args":{"$id":"b"}}));
            Ok(())
        })
        .unwrap();

        let content = std::fs::read_to_string(&dst).unwrap();
        let parsed = parse_world_jsonl(&content).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[1]["args"]["$id"], "b");
    }

    #[cfg(unix)]
    #[test]
    fn patch_world_jsonl_to_changes_the_file_a_link_leads_to() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real.jsonl");
        let link = dir.path().join("link.jsonl");
        std::fs::write(&real, "[\"Window\",{}]\n").unwrap();
        std::os::unix::fs::symlink("real.jsonl", &link).unwrap();
        patch_world_jsonl_to(&link, &link, |assets| {
            assets.clear();
            Ok(())
        })
        .unwrap();
        assert!(link.is_symlink());
        assert_eq!(std::fs::read_to_string(&real).unwrap().trim(), "");
    }

    #[test]
    fn patch_world_jsonl_to_propagates_mutation_error() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("world.jsonl");
        std::fs::write(&src, "[\"Logger\",{\"$id\":\"a\"}]\n").unwrap();

        let result = patch_world_jsonl_to(&src, &src, |_assets| Err(std::io::Error::other("boom")));
        assert!(result.is_err());
    }

    #[test]
    fn known_names_lists_ids_and_labels() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("world.jsonl");
        std::fs::write(&path, "[\"Logger\",{\"$id\":\"a\"}]\n[\"Window\"]\n").unwrap();
        let names = known_names(&path, Some(&Root::at(dir.path()))).unwrap();
        assert_eq!(names, vec!["a", "Window#0"]);
    }

    #[test]
    fn known_names_empty_file_returns_empty() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("world.jsonl");
        std::fs::write(&path, "").unwrap();
        let names = known_names(&path, Some(&Root::at(dir.path()))).unwrap();
        assert!(names.is_empty());
    }
}
