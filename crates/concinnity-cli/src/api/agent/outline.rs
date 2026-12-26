//! The project as the planner is first shown it: its applications, its
//! areas, and each asset file's entries by type and the ids it declares, so
//! a plan needs few reads. The coordinator is shown its parts alone.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::Path;

use concinnity_cook::authoring::world::{entry_id, entry_type_name, parse_world_lines};

use super::area;
use crate::authoring::named;
use crate::command::apps_under;
use crate::project::Layout;

// The most files the outline names, then how many more.
const FILES: usize = 200;

// The most ids it names in all, then how many more in each file.
const IDS: usize = 400;

// The most files outside the areas the parts name, then how many more.
const LOOSE: usize = 50;

/// The parts of the project at `at`, its applications, its areas and its
/// other asset files, as a section of the coordinator's instructions.
pub(super) fn parts(at: &Layout) -> String {
    let root = at.root();
    let mut text = String::from("## The project's parts\n\n");
    let apps: Vec<String> = apps_under(root)
        .iter()
        .map(|app| format!("{} (`{}`)", app.name, named(root, &app.path)))
        .collect();
    if apps.is_empty() {
        text.push_str("No application yet.\n");
        return text;
    }
    let _infallible = writeln!(text, "Applications: {}.", apps.join(", "));
    let files: Vec<String> = at
        .files()
        .files
        .iter()
        .map(|file| named(root, file))
        .collect();
    let areas: BTreeSet<String> = files.iter().filter_map(|f| area::area_of(at, f)).collect();
    if areas.is_empty() {
        let _infallible = writeln!(text, "No areas yet under `{}/`.", area::areas_in(at));
    } else {
        let areas: Vec<String> = areas.into_iter().collect();
        let _infallible = writeln!(text, "Areas: {}.", areas.join(", "));
    }
    let loose: Vec<String> = files
        .iter()
        .filter(|f| area::area_of(at, f).is_none())
        .map(|f| format!("`{f}`"))
        .collect();
    if !loose.is_empty() {
        let shown = loose.len().min(LOOSE);
        let _infallible = write!(text, "Other files: {}", loose[..shown].join(", "));
        if loose.len() > shown {
            let _infallible = write!(text, " and {} more", loose.len() - shown);
        }
        text.push_str(".\n");
    }
    text
}

/// The outline of the project at `at`, as a section of the planner's
/// instructions.
pub(super) fn outline(at: &Layout) -> String {
    let root = at.root();
    let name = |path: &Path| named(root, path);
    let mut text = String::from("## The project now\n\n");
    let apps: Vec<String> = apps_under(root)
        .iter()
        .map(|app| format!("{} (`{}`)", app.name, name(&app.path)))
        .collect();
    if apps.is_empty() {
        text.push_str(
            "This is a new project, with no application yet. The server starts one before the \
             first task does, so plan the request as for any project. Never ask the user to make \
             one.\n",
        );
    } else {
        let _infallible = writeln!(text, "Applications: {}.", apps.join(", "));
    }
    let found = at.files();
    let files: Vec<String> = found.files.iter().map(|file| name(file)).collect();
    let areas: Vec<String> = files
        .iter()
        .filter_map(|f| area::area_of(at, f))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if areas.is_empty() {
        let _infallible = writeln!(text, "No areas yet under `{}/`.", area::areas_in(at));
    } else {
        let _infallible = writeln!(text, "Areas: {}.", areas.join(", "));
    }
    if files.is_empty() {
        return text;
    }
    text.push_str("\nEach asset file, its entries by type, and the ids it declares:\n\n");
    let mut ids_left = IDS;
    for (file, path) in files.iter().zip(&found.files).take(FILES) {
        let Ok(content) = std::fs::read_to_string(path) else {
            let _infallible = writeln!(text, "- `{file}`: unreadable");
            continue;
        };
        let Ok(entries) = parse_world_lines(&content) else {
            let _infallible = writeln!(text, "- `{file}`: does not parse");
            continue;
        };
        let mut types: BTreeMap<&str, usize> = BTreeMap::new();
        let mut ids = Vec::new();
        for (_, entry) in &entries {
            if let Some(kind) = entry_type_name(entry) {
                *types.entry(kind).or_default() += 1;
            }
            if let Some(id) = entry_id(entry) {
                ids.push(id);
            }
        }
        let types: Vec<String> = types
            .into_iter()
            .map(|(kind, n)| {
                if n == 1 {
                    kind.to_string()
                } else {
                    format!("{n} {kind}")
                }
            })
            .collect();
        let _infallible = write!(
            text,
            "- `{file}`: {}",
            if types.is_empty() {
                "empty".to_string()
            } else {
                types.join(", ")
            }
        );
        if !ids.is_empty() {
            let shown = ids.len().min(ids_left);
            ids_left -= shown;
            let named: Vec<String> = ids[..shown].iter().map(|id| format!("`{id}`")).collect();
            let more = ids.len() - shown;
            let _infallible = match (shown, more) {
                (0, _) => write!(text, "; {more} ids"),
                (_, 0) => write!(text, "; ids {}", named.join(", ")),
                _ => write!(text, "; ids {} and {more} more", named.join(", ")),
            };
        }
        text.push('\n');
    }
    if files.len() > FILES {
        let _infallible = writeln!(text, "- and {} more files", files.len() - FILES);
    }
    text
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::agent::scope::tests::layout;

    #[test]
    fn the_outline_names_the_application_areas_types_and_ids() {
        let tree = TempTree::new();
        tree.write(
            "app.jsonl",
            "[\"AppConfig\",{\"name\":\"arena\"}]\n[\"Include\",{\"path\":\"assets/areas/market/market.jsonl\"}]\n",
        );
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"PointLight\",{\"$id\":\"market.lamp\"}]\n[\"PointLight\",{}]\n[\"Prop\",{}]\n",
        );
        let root = tree.path().canonicalize().unwrap();
        let text = outline(&layout(&root));
        assert!(
            text.contains("Applications: arena (`app.jsonl`)."),
            "{text}"
        );
        assert!(text.contains("Areas: market."), "{text}");
        assert!(
            text.contains(
                "- `assets/areas/market/market.jsonl`: 2 PointLight, Prop; ids `market.lamp`"
            ),
            "{text}"
        );
        assert!(
            text.contains("- `app.jsonl`: AppConfig, Include\n"),
            "{text}"
        );
    }

    #[test]
    fn an_empty_project_says_so() {
        let tree = TempTree::new();
        let text = outline(&layout(tree.path()));
        assert!(text.contains("This is a new project"), "{text}");
        assert!(text.contains("No areas yet"), "{text}");
    }
}
