// Cargo.toml and Cargo.lock read and edited through toml_edit, which keeps
// everything it is not asked to change except line endings, written as LF.

use toml_edit::{Array, DocumentMut, Item, Value};

/// One package in Cargo.lock.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct LockPackage {
    pub(crate) name: String,
    pub(crate) version: String,
    /// Where it comes from; `None` for a workspace crate.
    pub(crate) source: Option<String>,
}

/// One entry of the root manifest's `[workspace.dependencies]`, for the test
/// that checks the pins.
#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct WorkspaceDep {
    pub(crate) name: String,
    pub(crate) path: Option<String>,
    pub(crate) version: Option<String>,
}

/// The `[workspace.package]` version in the root manifest.
pub(crate) fn workspace_version(manifest: &str) -> Result<String, String> {
    let doc = parse(manifest, "Cargo.toml")?;
    package_version(&doc)
        .map(str::to_string)
        .ok_or_else(|| "found no [workspace.package] version".to_string())
}

/// Every entry of `[workspace.dependencies]`.
#[cfg(test)]
pub(crate) fn workspace_deps(manifest: &str) -> Result<Vec<WorkspaceDep>, String> {
    let doc = parse(manifest, "Cargo.toml")?;
    let Some(deps) = doc
        .get("workspace")
        .and_then(|w| w.get("dependencies"))
        .and_then(Item::as_table_like)
    else {
        return Ok(Vec::new());
    };
    Ok(deps
        .iter()
        .map(|(name, item)| {
            let field = |key| {
                item.as_table_like()
                    .and_then(|t| t.get(key))
                    .and_then(Item::as_str)
                    .map(str::to_string)
            };
            WorkspaceDep {
                name: name.to_string(),
                path: field("path"),
                version: item
                    .as_str()
                    .map(str::to_string)
                    .or_else(|| field("version")),
            }
        })
        .collect())
}

/// Whether a crate's own manifest sets `publish = false`.
#[cfg(test)]
pub(crate) fn is_unpublished(manifest: &str) -> Result<bool, String> {
    let doc = parse(manifest, "Cargo.toml")?;
    Ok(doc
        .get("package")
        .and_then(|p| p.get("publish"))
        .and_then(Item::as_bool)
        == Some(false))
}

/// Every package in a Cargo.lock.
pub(crate) fn lock_packages(lock: &str) -> Result<Vec<LockPackage>, String> {
    let doc = parse(lock, "Cargo.lock")?;
    let Some(packages) = doc.get("package").and_then(Item::as_array_of_tables) else {
        return Ok(Vec::new());
    };
    packages
        .iter()
        .map(|p| {
            let field = |key| p.get(key).and_then(Item::as_str).map(str::to_string);
            Ok(LockPackage {
                name: field("name").ok_or("a Cargo.lock package has no name")?,
                version: field("version").ok_or("a Cargo.lock package has no version")?,
                source: field("source"),
            })
        })
        .collect()
}

/// The root manifest with the workspace version moved from `old` to `new`:
/// `[workspace.package] version`, and the version of each path dependency in
/// `[workspace.dependencies]` that has one, which must be the pin `=old`.
///
/// Fails when the workspace version is not `old`, or a path dependency is
/// pinned to anything else, which would leave the crates out of step.
pub(crate) fn bump_manifest(manifest: &str, old: &str, new: &str) -> Result<String, String> {
    let mut doc = parse(manifest, "Cargo.toml")?;
    let version = doc
        .get_mut("workspace")
        .and_then(|w| w.get_mut("package"))
        .and_then(|p| p.get_mut("version"))
        .and_then(Item::as_value_mut)
        .ok_or("found no [workspace.package] version")?;
    if version.as_str() != Some(old) {
        return Err(format!("the workspace version is not {old}"));
    }
    set_str(version, new);

    let deps = doc
        .get_mut("workspace")
        .and_then(|w| w.get_mut("dependencies"))
        .and_then(Item::as_table_like_mut);
    for (name, item) in deps.into_iter().flat_map(|d| d.iter_mut()) {
        let Some(dep) = item.as_table_like_mut() else {
            continue;
        };
        if !dep.contains_key("path") {
            continue;
        }
        let Some(pin) = dep.get_mut("version").and_then(Item::as_value_mut) else {
            continue;
        };
        if pin.as_str() != Some(&format!("={old}")) {
            return Err(format!(
                "{name} is pinned to {pin}, not ={old}, so the crates are out of step",
                pin = pin.as_str().unwrap_or("a non-string version"),
            ));
        }
        set_str(pin, &format!("={new}"));
    }
    Ok(doc.to_string())
}

/// Cargo.lock as it should read once the workspace crates at `old` move to
/// `new` and nothing else changes.
pub(crate) fn bump_lock(lock: &str, old: &str, new: &str) -> Result<String, String> {
    let mut doc = parse(lock, "Cargo.lock")?;
    let Some(packages) = doc
        .get_mut("package")
        .and_then(Item::as_array_of_tables_mut)
    else {
        return Ok(doc.to_string());
    };
    let bumped: Vec<String> = packages
        .iter()
        .filter(|p| p.get("source").is_none())
        .filter(|p| p.get("version").and_then(Item::as_str) == Some(old))
        .filter_map(|p| p.get("name").and_then(Item::as_str).map(str::to_string))
        .collect();
    for package in packages.iter_mut() {
        let is_bumped = package.get("source").is_none()
            && package
                .get("name")
                .and_then(Item::as_str)
                .is_some_and(|name| bumped.iter().any(|b| b == name));
        if is_bumped && let Some(v) = package.get_mut("version").and_then(Item::as_value_mut) {
            set_str(v, new);
        }
        // A dependency named with its version, which Cargo writes when two
        // versions of a crate are locked.
        let deps = package
            .get_mut("dependencies")
            .and_then(Item::as_array_mut)
            .map(Array::iter_mut);
        for dep in deps.into_iter().flatten() {
            let moved = dep
                .as_str()
                .and_then(|d| d.split_once(' '))
                .filter(|(name, version)| *version == old && bumped.iter().any(|b| b == name))
                .map(|(name, _)| format!("{name} {new}"));
            if let Some(moved) = moved {
                set_str(dep, &moved);
            }
        }
    }
    Ok(doc.to_string())
}

fn parse(text: &str, file: &str) -> Result<DocumentMut, String> {
    text.parse()
        .map_err(|e| format!("could not read {file}: {e}"))
}

fn package_version(doc: &DocumentMut) -> Option<&str> {
    doc.get("workspace")?
        .get("package")?
        .get("version")?
        .as_str()
}

// Replace a string value, keeping the whitespace and comments around it.
fn set_str(value: &mut Value, new: &str) {
    let decor = value.decor().clone();
    *value = Value::from(new);
    *value.decor_mut() = decor;
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = r#"[workspace.package]
version = "0.4.1" # the release
edition = "2024"

[workspace.dependencies]
demo-core = { path = "crates/demo-core", version = "=0.4.1" }
demo-testing = { path = "crates/demo-testing" }

serde = { version = "1", default-features = false }
libm = "0.2"
exact = { version = "=0.9.0" }

[workspace.dependencies.demo-host]
path = "crates/demo-host"
version = "=0.4.1"

[workspace]
members = ["crates/*"]
"#;

    const LOCK: &str = r#"# This file is automatically @generated by Cargo.
version = 4

[[package]]
name = "demo-core"
version = "0.4.1"
dependencies = [
 "libm",
]

[[package]]
name = "demo-testing"
version = "0.0.0"

[[package]]
name = "libm"
version = "0.4.1"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "abc"
"#;

    #[test]
    fn reads_the_workspace_version_and_its_dependencies() {
        assert_eq!(workspace_version(MANIFEST).as_deref(), Ok("0.4.1"));
        let deps = workspace_deps(MANIFEST).unwrap();
        let dep = |name: &str| deps.iter().find(|d| d.name == name).unwrap();
        assert_eq!(dep("demo-core").path.as_deref(), Some("crates/demo-core"));
        assert_eq!(dep("demo-core").version.as_deref(), Some("=0.4.1"));
        assert_eq!(dep("demo-host").version.as_deref(), Some("=0.4.1"));
        assert_eq!(dep("demo-testing").version, None);
        assert_eq!(dep("serde").path, None);
        assert_eq!(dep("serde").version.as_deref(), Some("1"));
        assert_eq!(dep("libm").version.as_deref(), Some("0.2"));
        assert_eq!(deps.len(), 6);
    }

    #[test]
    fn reads_whether_a_crate_is_published() {
        assert_eq!(is_unpublished("[package]\npublish = false\n"), Ok(true));
        assert_eq!(is_unpublished("[package]\nname = \"a\"\n"), Ok(false));
    }

    #[test]
    fn reads_locked_packages_and_their_sources() {
        let packages = lock_packages(LOCK).unwrap();
        assert_eq!(packages.len(), 3);
        assert_eq!(packages[0].name, "demo-core");
        assert_eq!(packages[0].source, None);
        assert_eq!(packages[2].name, "libm");
        assert!(packages[2].source.is_some());
    }

    // A third-party `=` pin is not a workspace crate's, so it stays.
    #[test]
    fn a_bump_moves_the_version_and_pins_and_nothing_else() {
        let bumped = bump_manifest(MANIFEST, "0.4.1", "0.5.0").unwrap();
        assert_eq!(
            bumped,
            MANIFEST
                .replace("version = \"0.4.1\"", "version = \"0.5.0\"")
                .replace("=0.4.1", "=0.5.0")
        );
    }

    #[test]
    fn a_bump_refuses_a_pin_out_of_step() {
        let manifest =
            MANIFEST.replace("demo-testing\" }", "demo-testing\", version = \"=0.4.0\" }");
        let err = bump_manifest(&manifest, "0.4.1", "0.5.0").unwrap_err();
        assert!(
            err.contains("demo-testing") && err.contains("=0.4.0"),
            "{err}"
        );
        assert!(bump_manifest(MANIFEST, "0.4.0", "0.5.0").is_err());
    }

    #[test]
    fn a_bump_of_a_manifest_that_is_not_toml_fails() {
        assert!(bump_manifest("[workspace", "0.4.1", "0.5.0").is_err());
    }

    // The registry package that happens to share the old version keeps it.
    #[test]
    fn the_lock_bump_moves_only_workspace_crates() {
        let bumped = bump_lock(LOCK, "0.4.1", "0.5.0").unwrap();
        let packages = lock_packages(&bumped).unwrap();
        assert_eq!(packages[0].version, "0.5.0");
        assert_eq!(packages[1].version, "0.0.0");
        assert_eq!(packages[2].version, "0.4.1");
        assert_eq!(bumped, LOCK.replacen("0.4.1", "0.5.0", 1));
    }

    #[test]
    fn the_lock_bump_moves_a_dependency_named_with_its_version() {
        let lock = LOCK.replace(" \"libm\",", " \"demo-core 0.4.1\",");
        let bumped = bump_lock(&lock, "0.4.1", "0.5.0").unwrap();
        assert!(bumped.contains(" \"demo-core 0.5.0\",\n"), "{bumped}");
    }
}
