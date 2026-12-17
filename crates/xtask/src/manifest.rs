// Just enough of Cargo.toml and Cargo.lock to read the workspace version, its
// pins and the locked packages, and to rewrite them line by line so the rest of
// each file stays exactly as it was.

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
pub(crate) fn workspace_version(manifest: &str) -> Option<String> {
    sections(manifest)
        .filter(|(section, _)| *section == "workspace.package")
        .find_map(|(_, line)| string_value(line, "version"))
        .map(str::to_string)
}

#[cfg(test)]
/// Every entry of `[workspace.dependencies]` written as a one-line table or a
/// bare version.
pub(crate) fn workspace_deps(manifest: &str) -> Vec<WorkspaceDep> {
    sections(manifest)
        .filter(|(section, _)| *section == "workspace.dependencies")
        .filter_map(|(_, line)| {
            let (name, value) = line.split_once('=')?;
            let name = name.trim();
            if name.is_empty()
                || !name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
            {
                return None;
            }
            let value = value.trim();
            let (path, version) = if value.starts_with('{') {
                (table_value(value, "path"), table_value(value, "version"))
            } else {
                (None, value.strip_prefix('"')?.strip_suffix('"'))
            };
            Some(WorkspaceDep {
                name: name.to_string(),
                path: path.map(str::to_string),
                version: version.map(str::to_string),
            })
        })
        .collect()
}

/// Every package in a Cargo.lock.
pub(crate) fn lock_packages(lock: &str) -> Vec<LockPackage> {
    lock_blocks(lock)
        .filter_map(|block| {
            let field = |key| block.iter().find_map(|line| string_value(line, key));
            Some(LockPackage {
                name: field("name")?.to_string(),
                version: field("version")?.to_string(),
                source: field("source").map(str::to_string),
            })
        })
        .collect()
}

/// The root manifest with the workspace version moved from `old` to `new`:
/// `[workspace.package] version`, and each `version = "=old"` pin in
/// `[workspace.dependencies]`.
///
/// Fails when the workspace version is not `old`, or a pin names another
/// version, which would leave the crates out of step.
pub(crate) fn bump_manifest(manifest: &str, old: &str, new: &str) -> Result<String, String> {
    let old_pin = format!("version = \"={old}\"");
    let new_pin = format!("version = \"={new}\"");
    let mut out = String::with_capacity(manifest.len());
    let mut bumped_package = false;
    for (section, line) in sections_inclusive(manifest) {
        match section {
            "workspace.package" if string_value(line, "version").is_some() => {
                if string_value(line, "version") != Some(old) {
                    return Err(format!("the workspace version is not {old}"));
                }
                out.push_str(&line.replacen(&format!("\"{old}\""), &format!("\"{new}\""), 1));
                bumped_package = true;
            }
            "workspace.dependencies" if line.contains("version = \"=") => {
                if !line.contains(&old_pin) {
                    return Err(format!(
                        "this pin is not ={old}, so the crates are out of step: {}",
                        line.trim()
                    ));
                }
                out.push_str(&line.replacen(&old_pin, &new_pin, 1));
            }
            _ => out.push_str(line),
        }
    }
    if bumped_package {
        Ok(out)
    } else {
        Err("found no [workspace.package] version".to_string())
    }
}

/// Cargo.lock as it should read once the workspace crates at `old` move to
/// `new` and nothing else changes.
pub(crate) fn bump_lock(lock: &str, old: &str, new: &str) -> String {
    let bumped: Vec<String> = lock_packages(lock)
        .into_iter()
        .filter(|p| p.source.is_none() && p.version == old)
        .map(|p| p.name)
        .collect();
    let mut out = String::with_capacity(lock.len());
    for block in lock_blocks_inclusive(lock) {
        let bump = block.iter().any(|line| {
            string_value(line, "name").is_some_and(|name| bumped.iter().any(|b| b == name))
        }) && !block
            .iter()
            .any(|line| string_value(line, "source").is_some());
        for line in block {
            if bump && string_value(line, "version") == Some(old) {
                out.push_str(&line.replacen(old, new, 1));
            } else if let Some(name) = bumped
                .iter()
                .find(|name| line.trim_end().trim_end_matches(',') == format!(" \"{name} {old}\""))
            {
                // A dependency named with its version, which Cargo writes when
                // two versions of a crate are locked.
                out.push_str(&line.replacen(&format!("{name} {old}"), &format!("{name} {new}"), 1));
            } else {
                out.push_str(line);
            }
        }
    }
    out
}

// The `"value"` of a `key = "value"` line, if that is what the line is.
fn string_value<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let rest = line
        .trim()
        .strip_prefix(key)?
        .trim_start()
        .strip_prefix('=')?;
    rest.trim().strip_prefix('"')?.strip_suffix('"')
}

// The `"value"` of `key` in a one-line inline table.
#[cfg(test)]
fn table_value<'a>(table: &'a str, key: &str) -> Option<&'a str> {
    table
        .trim()
        .strip_prefix('{')?
        .strip_suffix('}')?
        .split(',')
        .find_map(|pair| string_value(pair, key))
}

// Each line with the table it sits in, its newline stripped.
fn sections(manifest: &str) -> impl Iterator<Item = (&str, &str)> {
    sections_inclusive(manifest)
        .map(|(section, line)| (section, line.trim_end_matches(['\n', '\r'])))
}

// Each line with the table it sits in, its newline kept.
fn sections_inclusive(manifest: &str) -> impl Iterator<Item = (&str, &str)> {
    let mut section = "";
    manifest.split_inclusive('\n').map(move |line| {
        let trimmed = line.trim();
        if let Some(header) = trimmed.strip_prefix('[').and_then(|h| h.split_once(']')) {
            section = header.0.trim_matches(['[', ' ']);
        }
        (section, line)
    })
}

// The lines of each `[[package]]` block, newlines stripped.
fn lock_blocks(lock: &str) -> impl Iterator<Item = Vec<&str>> {
    lock_blocks_inclusive(lock).map(|block| {
        block
            .into_iter()
            .map(|line| line.trim_end_matches(['\n', '\r']))
            .collect()
    })
}

// The file cut where each `[[package]]` block starts, newlines kept, so the
// pieces join back into the whole file.
fn lock_blocks_inclusive(lock: &str) -> impl Iterator<Item = Vec<&str>> {
    let mut blocks: Vec<Vec<&str>> = vec![Vec::new()];
    for line in lock.split_inclusive('\n') {
        if line.trim() == "[[package]]" {
            blocks.push(Vec::new());
        }
        if let Some(block) = blocks.last_mut() {
            block.push(line);
        }
    }
    blocks.into_iter()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = r#"[workspace.package]
version = "0.4.1"
edition = "2024"

[workspace.dependencies]
demo-core = { path = "crates/demo-core", version = "=0.4.1" }
demo-testing = { path = "crates/demo-testing" }

serde = { version = "1", default-features = false }
libm = "0.2"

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
        assert_eq!(workspace_version(MANIFEST).as_deref(), Some("0.4.1"));
        let deps = workspace_deps(MANIFEST);
        let dep = |name: &str| deps.iter().find(|d| d.name == name).unwrap();
        assert_eq!(dep("demo-core").path.as_deref(), Some("crates/demo-core"));
        assert_eq!(dep("demo-core").version.as_deref(), Some("=0.4.1"));
        assert_eq!(dep("demo-testing").version, None);
        assert_eq!(dep("serde").path, None);
        assert_eq!(dep("serde").version.as_deref(), Some("1"));
        assert_eq!(dep("libm").version.as_deref(), Some("0.2"));
        assert_eq!(deps.len(), 4);
    }

    #[test]
    fn reads_locked_packages_and_their_sources() {
        let packages = lock_packages(LOCK);
        assert_eq!(packages.len(), 3);
        assert_eq!(packages[0].name, "demo-core");
        assert_eq!(packages[0].source, None);
        assert_eq!(packages[2].name, "libm");
        assert!(packages[2].source.is_some());
    }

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
        assert!(err.contains("=0.4.0"), "{err}");
        assert!(bump_manifest(MANIFEST, "0.4.0", "0.5.0").is_err());
    }

    // The registry package that happens to share the old version keeps it.
    #[test]
    fn the_lock_bump_moves_only_workspace_crates() {
        let bumped = bump_lock(LOCK, "0.4.1", "0.5.0");
        let packages = lock_packages(&bumped);
        assert_eq!(packages[0].version, "0.5.0");
        assert_eq!(packages[1].version, "0.0.0");
        assert_eq!(packages[2].version, "0.4.1");
        assert_eq!(bumped.len(), LOCK.len());
    }

    #[test]
    fn the_lock_bump_moves_a_dependency_named_with_its_version() {
        let lock = LOCK.replace(" \"libm\",", " \"demo-core 0.4.1\",");
        let bumped = bump_lock(&lock, "0.4.1", "0.5.0");
        assert!(bumped.contains(" \"demo-core 0.5.0\",\n"), "{bumped}");
    }
}
