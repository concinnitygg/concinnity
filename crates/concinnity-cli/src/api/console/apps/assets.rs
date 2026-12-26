//! What an application is made of: every asset its file and the files it
//! includes declare, which the page lists by type.

use std::path::MAIN_SEPARATOR;

use concinnity_cook::authoring::world::{entry_handles, entry_id, entry_type_name};
use concinnity_cook::build_only::include::BrokenLine;
use serde_json::{Value, json};

use super::asked;
use crate::api::agent::area_of;
use crate::api::host::projects::Projects;
use crate::authoring::{named, sourced_and_broken};
use crate::project::Layout;

// The args that say what an asset with no name of its own shows, in the order
// they are looked for.
const SHOWS: [&str; 2] = ["model", "mesh"];

/// Every asset of the application in the `file` `params` names, in the order
/// the build reads them, the `Include` lines themselves left out. Each has its
/// `type`; its `id`, or the `<Type>#<n>` label the build gives one without;
/// whether it is `named`; the model or mesh it `shows`, or null; the `area` its
/// file is in, or null; and that `file`, as the project names it. Beside the
/// `assets` are the `problems` that leave some out: what is in a file that is
/// included but does not read is not among them.
///
/// # Errors
///
/// When no application in the folder is in that file, or a line of it is no
/// asset.
pub(in crate::api::console) fn assets(
    projects: &Projects,
    params: &Value,
) -> Result<Value, String> {
    let (root, app) = asked(projects, params)?;
    let at = Layout::of(&root).map_err(|e| e.to_string())?;
    // A problem names its file in full, where the page names one from the project.
    let folder = format!("{}{MAIN_SEPARATOR}", root.display());
    let short = |problem: &str| problem.replace(&folder, "");
    let (sourced, broken) = sourced_and_broken(&app.path, Some(&crate::project::root_of(&root)))
        .map_err(|e| short(&e.to_string()))?;
    let entries: Vec<Value> = sourced.iter().map(|one| one.entry.clone()).collect();
    let assets: Vec<Value> = sourced
        .iter()
        .zip(entry_handles(&entries))
        .filter_map(|(one, id)| {
            let kind = entry_type_name(&one.entry)?;
            if kind == "Include" {
                return None;
            }
            let path = one.file.as_deref().unwrap_or(&app.path);
            let args = &one.entry["args"];
            let shows = SHOWS.iter().find_map(|arg| args[arg].as_str());
            Some(json!({
                "type": kind,
                "id": id,
                "named": entry_id(&one.entry).is_some(),
                "shows": shows,
                "area": area_of(&at, &named(&root, path)),
                "file": named(&root, path),
            }))
        })
        .collect();
    // An asset whose own line has the problem is listed all the same.
    let listed = |problem: &BrokenLine| {
        sourced.iter().any(|one| {
            one.line == problem.line
                && one.file.as_deref().unwrap_or(&app.path)
                    == problem.file.as_deref().unwrap_or(&app.path)
        })
    };
    let problems: Vec<String> = broken
        .iter()
        .filter(|one| !listed(one))
        .map(|one| short(&one.message))
        .collect();
    Ok(json!({ "assets": assets, "problems": problems }))
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    fn ask(tree: &TempTree, file: &str) -> Result<Value, String> {
        let projects = Projects::new([tree.path().to_path_buf()]);
        let folder = tree.path().to_string_lossy();
        assets(&projects, &json!({ "folder": folder, "file": file }))
    }

    #[test]
    fn an_applications_assets_are_those_of_every_file_it_includes() {
        let tree = TempTree::new();
        tree.write(
            "arena.jsonl",
            concat!(
                "[\"AppConfig\",{\"name\":\"Arena\"}]\n",
                "[\"Include\",{\"path\":\"assets/areas/car/car.jsonl\"}]\n",
                "[\"Include\",{\"path\":\"gone.jsonl\"}]\n",
                "[\"Prop\",{\"model\":\"car.body\"}]\n",
            ),
        );
        tree.write(
            "assets/areas/car/car.jsonl",
            "[\"Prop\",{}]\n[\"Model\",{\"$id\":\"car.body\"}]\n[\"Texture\",{\"source\":\"/out.png\"}]\n",
        );
        tree.write("assets/areas/tree/tree.jsonl", "[\"Prop\",{}]\n");
        let top = "arena.jsonl";
        let car = "assets/areas/car/car.jsonl";
        let answer = ask(&tree, top).unwrap();
        let problems = answer["problems"].as_array().unwrap();
        assert_eq!(problems.len(), 1, "{problems:?}");
        let problem = problems[0].as_str().unwrap();
        let folder = tree.path().canonicalize().unwrap();
        assert!(problem.contains("gone.jsonl"), "{problem}");
        assert!(!problem.contains(&*folder.to_string_lossy()), "{problem}");
        assert_eq!(
            answer["assets"],
            json!([
                { "type": "AppConfig", "id": "AppConfig#0", "named": false, "shows": null, "area": null, "file": top },
                { "type": "Prop", "id": "Prop#0", "named": false, "shows": null, "area": "car", "file": car },
                { "type": "Model", "id": "car.body", "named": true, "shows": null, "area": "car", "file": car },
                { "type": "Texture", "id": "Texture#0", "named": false, "shows": null, "area": "car", "file": car },
                { "type": "Prop", "id": "Prop#1", "named": false, "shows": "car.body", "area": null, "file": top },
            ])
        );
        let refused = ask(&tree, car).unwrap_err();
        assert!(refused.contains("no application is in"), "{refused}");
    }
}
