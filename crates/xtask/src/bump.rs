// `cargo xtask bump`: move every workspace crate to a new version.

use std::fs;
use std::io;
use std::path::Path;

use crate::{cmd, manifest};

/// Set the workspace version and every `=` pin in the root manifest to
/// `version`, and refresh Cargo.lock for the workspace crates alone. Fails, and
/// puts both files back, when anything else in Cargo.lock would move.
pub(crate) fn run(root: &Path, version: &str) -> io::Result<()> {
    if !is_version(version) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("`{version}` is not a version such as 1.2.3 or 1.2.3-rc.1"),
        ));
    }
    let manifest_path = root.join("Cargo.toml");
    let lock_path = root.join("Cargo.lock");
    let manifest = fs::read_to_string(&manifest_path)?;
    let lock = fs::read_to_string(&lock_path)?;
    let old = manifest::workspace_version(&manifest).map_err(io::Error::other)?;
    if old == version {
        return Err(io::Error::other(format!(
            "the workspace is already at {version}"
        )));
    }
    let bumped = manifest::bump_manifest(&manifest, &old, version).map_err(io::Error::other)?;

    fs::write(&manifest_path, bumped)?;
    let result = cmd::run(root, "cargo", &["update", "--workspace"])
        .and_then(|()| fs::read_to_string(&lock_path))
        .and_then(|after| check_lock(&lock, &after, &old, version));
    if let Err(e) = result {
        fs::write(&manifest_path, &manifest)?;
        fs::write(&lock_path, &lock)?;
        return Err(io::Error::other(format!(
            "{e}\nput Cargo.toml and Cargo.lock back as they were"
        )));
    }
    println!("bumped the workspace from {old} to {version}");
    Ok(())
}

// Fails naming each locked package that differs from a bump of the workspace
// crates alone.
fn check_lock(before: &str, after: &str, old: &str, new: &str) -> io::Result<()> {
    let expected = manifest::bump_lock(before, old, new).map_err(io::Error::other)?;
    // Cargo writes the lockfile with LF line endings whatever the checkout has.
    if after.replace("\r\n", "\n") == expected.replace("\r\n", "\n") {
        return Ok(());
    }
    let expected = manifest::lock_packages(&expected).map_err(io::Error::other)?;
    let after = manifest::lock_packages(after).map_err(io::Error::other)?;
    let mut lines: Vec<String> = expected
        .iter()
        .filter(|p| !after.contains(p))
        .map(|p| format!("  - {} {}", p.name, p.version))
        .chain(
            after
                .iter()
                .filter(|p| !expected.contains(p))
                .map(|p| format!("  + {} {}", p.name, p.version)),
        )
        .collect();
    if lines.is_empty() {
        lines.push("  (the packages match; their dependencies or checksums differ)".to_string());
    }
    Err(io::Error::other(format!(
        "Cargo.lock changed beyond the workspace crates:\n{}",
        lines.join("\n")
    )))
}

// A semver version without build metadata: MAJOR.MINOR.PATCH, then optionally
// `-` and a pre-release such as `rc.1`.
fn is_version(version: &str) -> bool {
    let (core, pre) = match version.split_once('-') {
        Some((core, pre)) => (core, Some(pre)),
        None => (version, None),
    };
    let number = |part: &str| {
        !part.is_empty()
            && part.bytes().all(|b| b.is_ascii_digit())
            && (part == "0" || !part.starts_with('0'))
    };
    let parts: Vec<&str> = core.split('.').collect();
    parts.len() == 3
        && parts.iter().all(|p| number(p))
        && pre.is_none_or(|pre| {
            pre.split('.').all(|id| {
                !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn takes_release_and_pre_release_versions() {
        for v in ["0.22.0", "1.0.0", "10.20.30", "0.22.0-rc.1", "1.0.0-alpha"] {
            assert!(is_version(v), "{v}");
        }
    }

    #[test]
    fn refuses_anything_else() {
        for v in [
            "v0.22.0",
            "0.22",
            "0.22.0.1",
            "01.2.3",
            "1.2.3-",
            "1.2.3-rc..1",
            "1.2.3+b",
            "",
        ] {
            assert!(!is_version(v), "{v}");
        }
    }

    const LOCK: &str = r#"[[package]]
name = "demo-core"
version = "0.4.1"

[[package]]
name = "libm"
version = "0.2.15"
source = "registry+https://github.com/rust-lang/crates.io-index"
"#;

    #[test]
    fn a_lock_with_only_the_workspace_bumped_passes() {
        let after = LOCK.replace("0.4.1", "0.5.0");
        assert!(check_lock(LOCK, &after, "0.4.1", "0.5.0").is_ok());
    }

    #[test]
    fn line_endings_alone_do_not_fail_the_lock() {
        let crlf = LOCK.replace('\n', "\r\n");
        let after = LOCK.replace("0.4.1", "0.5.0");
        assert!(check_lock(&crlf, &after, "0.4.1", "0.5.0").is_ok());
    }

    #[test]
    fn a_lock_that_moved_a_registry_crate_fails_naming_it() {
        let after = LOCK.replace("0.4.1", "0.5.0").replace("0.2.15", "0.2.16");
        let err = check_lock(LOCK, &after, "0.4.1", "0.5.0")
            .unwrap_err()
            .to_string();
        assert!(err.contains("- libm 0.2.15"), "{err}");
        assert!(err.contains("+ libm 0.2.16"), "{err}");
    }
}
