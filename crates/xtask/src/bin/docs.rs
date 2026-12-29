//! The reference docs generator behind `cargo xtask docs`: writes the pages
//! concinnity-api and concinnity-cli generate into the checkout's docs/user/
//! tree, or with `--check`, checks that the tree already holds them.
//!
//! It is a binary of its own, behind the `docs` feature, because it links the
//! engine; the `xtask` binary runs it through cargo.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::{env, fs, io};

use concinnity_api::docs::AUTOGEN_MARKER;
use concinnity_cli::cli::reference_pages;

fn main() -> ExitCode {
    let check = match env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [flag] if flag == "--check" => true,
        _ => {
            eprintln!("usage: docs [--check]");
            return ExitCode::FAILURE;
        }
    };
    match run(&workspace_root(), check) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

// The checkout this crate sits in, two levels above its manifest.
fn workspace_root() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest
        .ancestors()
        .nth(2)
        .unwrap_or(manifest)
        .to_path_buf()
}

/// Bring the reference pages under `root` up to date, or with `check`, fail
/// listing each page that is not.
fn run(root: &Path, check: bool) -> io::Result<()> {
    let pages = reference_pages();
    let changes = changes(root, &pages)?;
    if check {
        if changes.is_empty() {
            println!("{} reference pages are up to date", pages.len());
            return Ok(());
        }
        for change in &changes {
            eprintln!("  {change}");
        }
        return Err(io::Error::other(format!(
            "{} of {} reference pages are out of date; run `cargo xtask docs`",
            changes.len(),
            pages.len()
        )));
    }
    apply(root, &pages, &changes)?;
    for change in &changes {
        println!("{change}");
    }
    println!("{} reference pages, {} changed", pages.len(), changes.len());
    Ok(())
}

// One edit that brings the tree in line with the generator, by its path
// relative to the root.
#[derive(Debug, PartialEq, Eq)]
enum Change {
    Write(String),
    Remove(String),
}

impl fmt::Display for Change {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Write(path) => write!(f, "write {path}"),
            Self::Remove(path) => write!(f, "remove {path}"),
        }
    }
}

// The edits that make `root` hold exactly `pages`: each page that is missing or
// differs, and each generated page in their directories that is no longer
// among them. A file without the generated marker is never touched.
fn changes(root: &Path, pages: &BTreeMap<String, String>) -> io::Result<Vec<Change>> {
    let mut out: Vec<Change> = pages
        .iter()
        .filter(|(path, page)| {
            fs::read_to_string(root.join(path.as_str())).ok().as_deref() != Some(page.as_str())
        })
        .map(|(path, _)| Change::Write(path.clone()))
        .collect();

    let dirs: BTreeSet<&str> = pages
        .keys()
        .filter_map(|path| path.rsplit_once('/').map(|(dir, _)| dir))
        .collect();
    for dir in dirs {
        let entries = match fs::read_dir(root.join(dir)) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        let mut stale = Vec::new();
        for entry in entries {
            let path = entry?.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let rel = format!("{dir}/{name}");
            if path.extension().is_some_and(|e| e == "md")
                && !pages.contains_key(&rel)
                && fs::read_to_string(&path).is_ok_and(|s| s.starts_with(AUTOGEN_MARKER))
            {
                stale.push(rel);
            }
        }
        stale.sort_unstable();
        out.extend(stale.into_iter().map(Change::Remove));
    }
    Ok(out)
}

fn apply(root: &Path, pages: &BTreeMap<String, String>, changes: &[Change]) -> io::Result<()> {
    for change in changes {
        match change {
            Change::Write(path) => {
                let path_on_disk = root.join(path);
                if let Some(parent) = path_on_disk.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(path_on_disk, &pages[path])?;
            }
            Change::Remove(path) => fs::remove_file(root.join(path))?,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_testing::TempTree;

    fn page(body: &str) -> String {
        format!("{AUTOGEN_MARKER}\n\n{body}\n")
    }

    fn pages() -> BTreeMap<String, String> {
        [
            ("docs/cli.md", page("# Command line")),
            ("docs/assets/Prop.md", page("# Prop")),
            ("docs/assets/index.md", page("# Assets")),
        ]
        .into_iter()
        .map(|(path, page)| (path.to_string(), page))
        .collect()
    }

    fn write_all(root: &Path) -> Vec<Change> {
        let pages = pages();
        let changes = changes(root, &pages).expect("changes");
        apply(root, &pages, &changes).expect("apply");
        changes
    }

    #[test]
    fn an_empty_tree_gets_every_page_and_then_needs_nothing() {
        let tree = TempTree::new();
        assert_eq!(write_all(tree.path()).len(), pages().len());
        for (path, page) in pages() {
            assert_eq!(fs::read_to_string(tree.join(&path)).unwrap(), page);
        }
        assert_eq!(changes(tree.path(), &pages()).unwrap(), []);
    }

    #[test]
    fn a_changed_page_is_rewritten() {
        let tree = TempTree::new();
        write_all(tree.path());
        tree.write("docs/assets/Prop.md", page("# Prop, edited"));
        assert_eq!(
            write_all(tree.path()),
            [Change::Write("docs/assets/Prop.md".to_string())]
        );
        assert_eq!(
            fs::read_to_string(tree.join("docs/assets/Prop.md")).unwrap(),
            page("# Prop")
        );
    }

    // A generated page no longer among the pages is removed; a hand-written page
    // and a file that is not a page stay, marker or not.
    #[test]
    fn only_stale_generated_pages_are_removed() {
        let tree = TempTree::new();
        write_all(tree.path());
        tree.write("docs/assets/Gone.md", page("# Gone"));
        tree.write("docs/spec.md", "# Spec\n");
        tree.write("docs/assets/diagram.png", page(""));
        assert_eq!(
            write_all(tree.path()),
            [Change::Remove("docs/assets/Gone.md".to_string())]
        );
        assert!(!tree.join("docs/assets/Gone.md").exists());
        assert!(tree.join("docs/spec.md").exists());
        assert!(tree.join("docs/assets/diagram.png").exists());
    }

    // The check mode reports without writing.
    #[test]
    fn changes_alone_touch_nothing() {
        let tree = TempTree::new();
        assert!(!changes(tree.path(), &pages()).unwrap().is_empty());
        assert!(!tree.join("docs").exists());
    }

    #[test]
    fn a_change_names_its_action_and_path() {
        assert_eq!(
            Change::Write("docs/cli.md".to_string()).to_string(),
            "write docs/cli.md"
        );
        assert_eq!(
            Change::Remove("docs/assets/Gone.md".to_string()).to_string(),
            "remove docs/assets/Gone.md"
        );
    }
}
