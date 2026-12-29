//! Which of a project's asset files its applications use: each application's
//! own and all it includes. The rest, such as the areas an application left
//! behind when it was deleted, are in none that is cooked.

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use concinnity_cook::authoring::world::parse_world_lines;
use concinnity_host::store::source::joined;

use super::area;
use crate::authoring::{includes, named, sourced_and_broken, top_files};
use crate::project::Layout;
use crate::project::apps_under;

/// The asset files of a project, by whether an application uses them.
pub(super) struct Used {
    /// The files to check as a whole for what the applications use.
    pub(super) tops: Vec<PathBuf>,
    /// The files an application uses, as the project names them.
    pub(super) included: BTreeSet<String>,
    /// The files no application uses.
    pub(super) unused: Vec<Unused>,
    /// The files that no application includes as far as can be told, which is
    /// when each file directly in the project's folder parses.
    pub(super) apart: Vec<Apart>,
}

/// A file no application includes, by its own name first, with those of the
/// files it includes that none does either, as the project names them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Apart {
    pub(super) top: String,
    pub(super) files: Vec<String>,
}

/// A file no application uses, with those of the files it includes that none
/// uses either.
pub(super) struct Unused {
    pub(super) top: PathBuf,
    /// All of them, as the project names them.
    pub(super) files: Vec<String>,
    /// What the user is told is not used: the area `top` is in when no
    /// application uses any of it, else the file.
    pub(super) name: String,
}

impl Used {
    /// Tell the `files` of the project at `at` apart. While a file directly in
    /// its folder does not parse, or an application's `Include` does not
    /// resolve, what is used is unknown, so every file counts as used.
    pub(super) fn of(files: &[PathBuf], at: &Layout) -> Self {
        let root = at.root();
        let held = &at.held();
        let canonical = |file: &Path| std::fs::canonicalize(file).ok();
        let apps: Vec<PathBuf> = apps_under(root).into_iter().map(|app| app.path).collect();
        let mut reach: HashSet<PathBuf> = apps.iter().filter_map(|app| canonical(app)).collect();
        for app in &apps {
            reach.extend(includes(app, held));
        }
        let (used, rest): (Vec<&PathBuf>, Vec<&PathBuf>) = files
            .iter()
            .partition(|file| canonical(file).is_none_or(|file| reach.contains(&file)));
        let names = used.iter().map(|file| named(root, file)).collect();
        // A top file that does not parse may be an application.
        let parsed = apps.iter().all(|app| parses(app))
            && rest
                .iter()
                .filter(|file| file.parent() == Some(root))
                .all(|file| parses(file));
        let known = parsed
            && apps.iter().all(|app| {
                sourced_and_broken(app, Some(held)).is_ok_and(|(_, broken)| broken.is_empty())
            });
        let used_areas: HashSet<String> = used
            .iter()
            .filter_map(|file| area::area_of(at, &named(root, file)))
            .collect();
        let rest: Vec<PathBuf> = rest.into_iter().cloned().collect();
        let tops = if parsed {
            top_files(&rest, held)
        } else {
            Vec::new()
        };
        let unused: Vec<Unused> = tops
            .into_iter()
            .map(|top| {
                let under = includes(&top, held);
                let files = rest
                    .iter()
                    .filter(|file| {
                        **file == top || canonical(file).is_some_and(|f| under.contains(&f))
                    })
                    .map(|file| named(root, file))
                    .collect();
                let file = named(root, &top);
                let name = area::area_of(at, &file)
                    .filter(|area| !used_areas.contains(area))
                    .map_or(file, |area| area::folder_of(at, &area));
                Unused { top, files, name }
            })
            .collect();
        let apart = unused
            .iter()
            .map(|unused| Apart {
                top: named(root, &unused.top),
                files: unused.files.clone(),
            })
            .collect();
        if !known {
            return Self {
                tops: top_files(files, held),
                included: names,
                unused: Vec::new(),
                apart,
            };
        }
        Self {
            tops: apps,
            included: names,
            unused,
            apart,
        }
    }
}

// How deep into an entry's arguments a path is looked for.
const DEPTH: usize = 16;

/// The project's files that the applications' entries name, such as a story,
/// a shader or a picture, as the project names them: every text in an entry's
/// arguments that is the path of a file there, as the entry's own paths are
/// read. An entry that cannot be read names none.
pub(super) fn sources(at: &Layout) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let Ok(root) = std::fs::canonicalize(at.root()) else {
        return found;
    };
    let held = &at.held();
    for app in apps_under(at.root()) {
        let Ok((entries, _)) = sourced_and_broken(&app.path, Some(held)) else {
            continue;
        };
        for sourced in entries {
            let mut note = |text: &str| {
                let file = joined(text, sourced.root.as_deref());
                if let Ok(file) = std::fs::canonicalize(file)
                    && file.is_file()
                    && file.starts_with(&root)
                {
                    found.insert(named(&root, &file));
                }
            };
            texts(&sourced.entry, DEPTH, &mut note);
        }
    }
    found
}

// Hand each text in `value`, down to `depth` levels, to `each`.
fn texts(value: &serde_json::Value, depth: usize, each: &mut impl FnMut(&str)) {
    match value {
        serde_json::Value::String(text) if !text.is_empty() && text.len() < 4096 => each(text),
        serde_json::Value::Array(items) if depth > 0 => {
            for item in items {
                texts(item, depth - 1, each);
            }
        }
        serde_json::Value::Object(fields) if depth > 0 => {
            for item in fields.values() {
                texts(item, depth - 1, each);
            }
        }
        _ => {}
    }
}

// Whether every line of `file` can be read.
fn parses(file: &Path) -> bool {
    std::fs::read_to_string(file).is_ok_and(|text| parse_world_lines(&text).is_ok())
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    fn include(path: &str) -> String {
        format!("[\"Include\",{{\"path\":\"{path}\"}}]\n")
    }

    fn unused(tree: &TempTree) -> Vec<(String, Vec<String>)> {
        let at = Layout::of(tree.path()).unwrap();
        Used::of(&at.files().files, &at)
            .unused
            .into_iter()
            .map(|unused| (unused.name, unused.files))
            .collect()
    }

    #[test]
    fn the_sources_are_the_files_an_applications_entries_name() {
        let tree = TempTree::new();
        let app = "[\"AppConfig\",{\"name\":\"arena\"}]\n";
        let story = "[\"StoryImport\",{\"$id\":\"intro\",\"source\":\"story/intro.md\"}]\n";
        tree.write(
            "app.jsonl",
            format!("{app}{story}{}", include("assets/kit.jsonl")),
        );
        tree.write(
            "assets/kit.jsonl",
            "[\"Shader\",{\"$id\":\"w\",\"fragment\":\"shaders/water.hlsl\",\"params\":[\"art/a.png\"]}]\n\
             [\"Texture\",{\"$id\":\"gone\",\"source\":\"art/missing.png\"}]\n",
        );
        for file in [
            "story/intro.md",
            "shaders/water.hlsl",
            "art/a.png",
            "notes.md",
        ] {
            tree.write(file, "");
        }
        let at = Layout::of(tree.path()).unwrap();
        let found: Vec<String> = sources(&at).into_iter().collect();
        let named = [
            "art/a.png",
            "assets/kit.jsonl",
            "shaders/water.hlsl",
            "story/intro.md",
        ];
        assert_eq!(found, named);
    }

    #[test]
    fn a_file_is_unused_when_no_application_includes_it_however_deep() {
        let tree = TempTree::new();
        let app = "[\"AppConfig\",{\"name\":\"arena\"}]\n";
        tree.write(
            "app.jsonl",
            format!("{app}{}", include("assets/areas/hall/hall.jsonl")),
        );
        tree.write(
            "assets/areas/hall/hall.jsonl",
            include("assets/areas/hall/lamps.jsonl"),
        );
        tree.write("assets/areas/hall/lamps.jsonl", "");
        assert_eq!(unused(&tree), []);
        tree.write("assets/areas/hall/spare.jsonl", "");
        tree.write(
            "assets/areas/old/old.jsonl",
            include("assets/areas/old/coins.jsonl"),
        );
        tree.write("assets/areas/old/coins.jsonl", "");
        // An application stays one though an unused file includes it.
        tree.write("assets/scenes/demo.jsonl", include("app.jsonl"));
        let expected = [
            (
                "assets/areas/hall/spare.jsonl",
                vec!["assets/areas/hall/spare.jsonl"],
            ),
            (
                "assets/areas/old",
                vec!["assets/areas/old/coins.jsonl", "assets/areas/old/old.jsonl"],
            ),
            ("assets/scenes/demo.jsonl", vec!["assets/scenes/demo.jsonl"]),
        ];
        let found = unused(&tree);
        assert_eq!(found.len(), expected.len(), "{found:?}");
        for ((name, files), (want, held)) in found.iter().zip(&expected) {
            assert_eq!(
                (name.as_str(), files.len()),
                (*want, held.len()),
                "{found:?}"
            );
            assert!(
                held.iter().all(|file| files.iter().any(|f| f == file)),
                "{found:?}"
            );
        }
        // What a file that does not parse includes is unknown, whether it is
        // an application or one it includes.
        for broken in ["app.jsonl", "assets/areas/hall/hall.jsonl"] {
            let whole = std::fs::read_to_string(tree.join(broken)).unwrap();
            tree.write(broken, format!("{whole}[\"Prop\",\n"));
            assert_eq!(unused(&tree), [], "{broken}");
            tree.write(broken, whole);
        }
        assert_eq!(unused(&tree).len(), 3);
    }
}
