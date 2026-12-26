//! Where a world's problems are written: each validation error mapped through
//! the world's includes to the file and line of the asset it names, and which
//! files of a tree are checked as a whole rather than on their own.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};

use concinnity_cook::Diagnostic;
use concinnity_cook::authoring::world::{duplicate_id_message, entry_handles, parse_world_lines};
use concinnity_cook::build_only::include::{
    BrokenLine, SourcedEntry, is_include, with_includes_lenient,
};
use concinnity_host::store::source::{Root, joined};

/// A validation error, with where the asset it names is written when that is
/// known.
#[derive(Debug, Clone)]
pub(crate) struct Located {
    /// The file the asset is written in.
    pub(crate) file: Option<PathBuf>,
    /// Its 1-based line in that file.
    pub(crate) line: Option<usize>,
    pub(crate) diagnostic: Diagnostic,
}

impl Located {
    /// The error, its file named from `root`, with `/` between its parts,
    /// when it lies under it.
    pub(crate) fn shown<'a>(&'a self, root: Option<&'a Path>) -> Shown<'a> {
        Shown {
            located: self,
            root,
        }
    }
}

/// A [`Located`] error as a line: `file:line: error`.
pub(crate) struct Shown<'a> {
    located: &'a Located,
    root: Option<&'a Path>,
}

impl fmt::Display for Shown<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Located {
            file,
            line,
            diagnostic,
        } = self.located;
        if let Some(file) = file {
            match self.root.and_then(|root| file.strip_prefix(root).ok()) {
                Some(rest) => f.write_str(&slashed(rest))?,
                None => write!(f, "{}", file.display())?,
            }
            if let Some(line) = line {
                write!(f, ":{line}")?;
            }
            f.write_str(": ")?;
        }
        write!(f, "{diagnostic}")
    }
}

/// `path` with `/` between its parts, as a project names its files on every
/// system.
pub(crate) fn slashed(path: &Path) -> String {
    let parts: Vec<String> = path
        .iter()
        .map(|part| part.to_string_lossy().into_owned())
        .collect();
    parts.join("/")
}

/// The file at `path` as the project at `root` names it, or in full when it is
/// not in there.
pub(crate) fn named(root: &Path, path: &Path) -> String {
    slashed(path.strip_prefix(root).unwrap_or(path))
}

/// Where each of `errors`, found validating `world_path` with its includes
/// resolved against `root`, is written. An `Include` that does not resolve is
/// named at its own line; an error that names no authored asset is left
/// unlocated.
pub(crate) fn locate(
    world_path: &Path,
    root: Option<&Root>,
    errors: Vec<Diagnostic>,
) -> Vec<Located> {
    let places = places(world_path, root).unwrap_or_default();
    errors
        .into_iter()
        .map(|diagnostic| {
            let (file, line) = places.of(&diagnostic).unzip();
            Located {
                file,
                line: line.flatten(),
                diagnostic,
            }
        })
        .collect()
}

// A file and, when known, a 1-based line in it.
type Place = (PathBuf, Option<usize>);

// Where the entries of one world are written.
#[derive(Default)]
struct Places {
    // Each handle's first entry.
    first: HashMap<String, Place>,
    // Each handle's second entry, which a duplicate `$id` is reported against.
    second: HashMap<String, Place>,
    broken: Vec<BrokenLine>,
}

impl Places {
    fn of(&self, diagnostic: &Diagnostic) -> Option<Place> {
        let Some(asset) = diagnostic.asset_ref() else {
            // An include that does not resolve fails the world with the error
            // the lenient walk recorded for it.
            return self
                .broken
                .iter()
                .find(|broken| broken.message == diagnostic.message())
                .and_then(|broken| Some((broken.file.clone()?, broken.line)));
        };
        if diagnostic.message() == duplicate_id_message(&asset.name)
            && let Some(place) = self.second.get(&asset.name)
        {
            return Some(place.clone());
        }
        place_of(&self.first, &asset.name).cloned()
    }
}

// Each entry's handle in the world at `world_path`, with the file and line it
// is written at.
fn places(world_path: &Path, root: Option<&Root>) -> Option<Places> {
    let text = std::fs::read_to_string(world_path).ok()?;
    let lines = parse_world_lines(&text).ok()?;
    let (sourced, broken) = with_includes_lenient(lines, Some(world_path), root);
    let values: Vec<_> = sourced.iter().map(|s| s.entry.clone()).collect();
    let mut places = Places {
        broken,
        ..Places::default()
    };
    for (handle, sourced) in entry_handles(&values).into_iter().zip(sourced) {
        let Some(handle) = handle else { continue };
        let file = sourced.file.unwrap_or_else(|| world_path.to_path_buf());
        let place = (file, sourced.line);
        match places.first.entry(handle) {
            Entry::Occupied(first) => {
                places.second.entry(first.key().clone()).or_insert(place);
            }
            Entry::Vacant(first) => {
                first.insert(place);
            }
        }
    }
    Some(places)
}

// Where the asset `name` is written: the entry it is the handle of, else the
// longest handle it extends, as a name the cook generates from its source's
// handle does (`MainMenu#0_title`).
fn place_of<'a>(places: &'a HashMap<String, Place>, name: &str) -> Option<&'a Place> {
    places.get(name).or_else(|| {
        places
            .iter()
            .filter(|(handle, _)| {
                name.strip_prefix(handle.as_str())
                    .and_then(|rest| rest.chars().next())
                    .is_some_and(|next| !next.is_ascii_alphanumeric())
            })
            .max_by_key(|(handle, _)| handle.len())
            .map(|(_, place)| place)
    })
}

/// The files of `files` to check, each as a whole with the files it includes,
/// resolved against `root`: those no other file includes, and any left out of
/// all of those, as the files of an include cycle are. An `Include` that does
/// not resolve includes nothing, and leaves the file's other includes to it.
pub(crate) fn top_files(files: &[PathBuf], root: &Root) -> Vec<PathBuf> {
    let canonical: Vec<Option<PathBuf>> = files
        .iter()
        .map(|file| std::fs::canonicalize(file).ok())
        .collect();
    let reach: Vec<HashSet<PathBuf>> = files.iter().map(|file| includes(file, root)).collect();
    let included: HashSet<&PathBuf> = reach.iter().flatten().collect();
    let tops: Vec<usize> = (0..files.len())
        .filter(|&i| canonical[i].as_ref().is_none_or(|c| !included.contains(c)))
        .collect();
    let covered: HashSet<&PathBuf> = tops.iter().flat_map(|&i| &reach[i]).collect();
    (0..files.len())
        .filter(|&i| {
            tops.contains(&i) || canonical[i].as_ref().is_some_and(|c| !covered.contains(c))
        })
        .map(|i| files[i].clone())
        .collect()
}

/// Every file `file` includes, however deep, resolved against `root`, as
/// canonical paths.
pub(crate) fn includes(file: &Path, root: &Root) -> HashSet<PathBuf> {
    let Some(lines) = std::fs::read_to_string(file)
        .ok()
        .and_then(|text| parse_world_lines(&text).ok())
    else {
        return HashSet::new();
    };
    with_includes_lenient(lines, Some(file), Some(root))
        .0
        .into_iter()
        .filter(|sourced| is_include(&sourced.entry))
        .filter_map(|sourced| {
            let path = sourced.entry["args"]["path"].as_str()?;
            std::fs::canonicalize(joined(path, sourced.root.as_deref())).ok()
        })
        .collect()
}

/// Every entry of the file at `path` and of those it includes, read from
/// `root`. An `Include` that does not resolve is left out, for a check to
/// report.
///
/// # Errors
///
/// When the file cannot be read, or a line of it is no entry.
pub(crate) fn sourced(path: &Path, root: Option<&Root>) -> std::io::Result<Vec<SourcedEntry>> {
    Ok(sourced_and_broken(path, root)?.0)
}

/// [`sourced`], with each line that does not resolve beside the entries.
///
/// # Errors
///
/// Those of [`sourced`].
pub(crate) fn sourced_and_broken(
    path: &Path,
    root: Option<&Root>,
) -> std::io::Result<(Vec<SourcedEntry>, Vec<BrokenLine>)> {
    let text = std::fs::read_to_string(path)?;
    let lines = parse_world_lines(&text).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{}: {e}", path.display()),
        )
    })?;
    Ok(with_includes_lenient(lines, Some(path), root))
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;
    use crate::authoring::validate;

    const APP: &str = concat!(
        r#"["Material",{"$id":"warm"}]"#,
        "\n",
        r#"["Include",{"path":"parts/lamps.jsonl"}]"#,
        "\n",
    );

    fn errors(tree: &TempTree, file: &str) -> Vec<Located> {
        let path = tree.join(file);
        let errors = validate(&path, Some(&Root::at(tree.path())))
            .unwrap()
            .unwrap_err();
        locate(&path, Some(&Root::at(tree.path())), errors)
    }

    #[test]
    fn an_error_in_an_included_file_names_that_file_and_line() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write(
            "parts/lamps.jsonl",
            "// lamps\n[\"Prop\",{\"$id\":\"lamp\",\"mesh\":\"nowhere\",\"material\":\"warm\"}]\n",
        );
        let located = errors(&tree, "app.jsonl");
        assert!(!located.is_empty());
        for error in &located {
            assert_eq!(
                error.shown(Some(tree.path())).to_string(),
                format!("parts/lamps.jsonl:2: {}", error.diagnostic),
            );
        }
    }

    #[test]
    fn an_anonymous_entry_of_the_top_file_is_found_by_its_label() {
        let tree = TempTree::new();
        tree.write("parts/lamps.jsonl", "[\"Prop\",{\"mesh\":\"m\"}]\n");
        tree.write(
            "app.jsonl",
            format!("{APP}\n[\"Prop\",{{\"mesh\":\"nowhere\"}}]\n"),
        );
        let located = errors(&tree, "app.jsonl");
        let lines: Vec<String> = located
            .iter()
            .map(|e| e.shown(Some(tree.path())).to_string())
            .collect();
        assert!(
            lines
                .iter()
                .any(|l| l.starts_with("app.jsonl:4: Prop 'Prop#1'")),
            "{lines:?}"
        );
        assert!(
            lines
                .iter()
                .any(|l| l.starts_with("parts/lamps.jsonl:1: Prop 'Prop#0'")),
            "{lines:?}"
        );
    }

    #[test]
    fn an_unknown_type_in_an_included_file_names_that_file_and_line() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write("parts/lamps.jsonl", "\n[\"Lampp\",{}]\n");
        let located = errors(&tree, "app.jsonl");
        let lines: Vec<String> = located
            .iter()
            .map(|e| e.shown(Some(tree.path())).to_string())
            .collect();
        assert_eq!(
            lines,
            ["parts/lamps.jsonl:2: Lampp 'Lampp#0': unknown type 'Lampp'"]
        );
    }

    #[test]
    fn a_path_is_named_with_slashes() {
        assert_eq!(
            slashed(Path::new("a").join("b").join("c.jsonl").as_path()),
            "a/b/c.jsonl"
        );
    }

    #[test]
    fn a_generated_name_is_found_by_the_handle_it_extends() {
        let places = HashMap::from([
            ("menu".to_string(), (PathBuf::from("a.jsonl"), Some(1))),
            ("menu_x".to_string(), (PathBuf::from("b.jsonl"), Some(2))),
        ]);
        assert_eq!(place_of(&places, "menu_x_title").unwrap().1, Some(2));
        assert_eq!(place_of(&places, "menu_title").unwrap().1, Some(1));
        assert!(place_of(&places, "menus").is_none());
    }

    #[test]
    fn included_files_are_left_to_the_files_that_include_them() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write("parts/lamps.jsonl", "");
        tree.write("kit.jsonl", "");
        tree.write(
            "broken.jsonl",
            "[\"Include\",{\"path\":\"missing.jsonl\"}]\n",
        );
        let files = [
            "app.jsonl",
            "broken.jsonl",
            "kit.jsonl",
            "parts/lamps.jsonl",
        ]
        .map(|file| tree.join(file));
        assert_eq!(top_files(&files, &Root::at(tree.path())), files[..3]);
    }

    #[test]
    fn a_broken_include_leaves_the_others_included_and_is_named_at_its_line() {
        let tree = TempTree::new();
        tree.write(
            "app.jsonl",
            format!("{APP}[\"Include\",{{\"path\":\"parts/gone.jsonl\"}}]\n"),
        );
        tree.write(
            "parts/lamps.jsonl",
            "[\"Prop\",{\"$id\":\"lamp\",\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        let files = ["app.jsonl", "parts/lamps.jsonl"].map(|file| tree.join(file));
        assert_eq!(top_files(&files, &Root::at(tree.path())), files[..1]);
        let lines: Vec<String> = errors(&tree, "app.jsonl")
            .iter()
            .map(|e| e.shown(Some(tree.path())).to_string())
            .collect();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].starts_with("app.jsonl:3: Include "), "{lines:?}");
    }

    #[test]
    fn a_path_that_leaves_the_project_is_named_at_its_line() {
        let tree = TempTree::new();
        tree.write(
            "app.jsonl",
            format!("{APP}[\"Include\",{{\"path\":\"parts/lamps.jsonl\"}}]\n"),
        );
        tree.write(
            "parts/lamps.jsonl",
            "\n[\"Texture\",{\"$id\":\"moss\",\"source\":\"../moss.png\"}]\n",
        );
        let lines: Vec<String> = errors(&tree, "app.jsonl")
            .iter()
            .map(|e| e.shown(Some(tree.path())).to_string())
            .collect();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(
            lines[0].starts_with("parts/lamps.jsonl:2: Texture "),
            "{lines:?}"
        );
        assert!(
            lines[0].contains("'../moss.png' is outside the content root"),
            "{lines:?}"
        );
    }

    #[test]
    fn a_duplicate_id_is_named_where_it_is_repeated() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write("parts/lamps.jsonl", "\n[\"Material\",{\"$id\":\"warm\"}]\n");
        let lines: Vec<String> = errors(&tree, "app.jsonl")
            .iter()
            .map(|e| e.shown(Some(tree.path())).to_string())
            .collect();
        assert_eq!(
            lines,
            [format!(
                "parts/lamps.jsonl:2: Material 'warm': {}",
                duplicate_id_message("warm")
            )]
        );
    }

    #[test]
    fn the_files_of_an_include_cycle_are_still_checked() {
        let tree = TempTree::new();
        tree.write("a.jsonl", "[\"Include\",{\"path\":\"b.jsonl\"}]\n");
        tree.write("b.jsonl", "[\"Include\",{\"path\":\"a.jsonl\"}]\n");
        let files = ["a.jsonl", "b.jsonl"].map(|file| tree.join(file));
        assert_eq!(top_files(&files, &Root::at(tree.path())), files);
    }
}
