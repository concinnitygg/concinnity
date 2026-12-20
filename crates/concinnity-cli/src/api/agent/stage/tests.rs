use std::collections::BTreeSet;

use concinnity_cook::authoring::world::parse_world_lines;
use concinnity_testing::TempTree;

use super::*;
use crate::api::agent::check::check;
use crate::api::agent::journal::{Journal, folders};
use crate::api::agent::outline::outline;
use crate::api::agent::scope::Scope;

const STAGE: &str = ".concinnity/preview/market.jsonl";
const DEPS: &str = ".concinnity/preview/market.deps.jsonl";

// An application with a `market` area: `app` is the application's own lines
// after its name, and `market` the area's.
fn project(app: &[&str], market: &[&str]) -> TempTree {
    let tree = TempTree::new();
    let mut lines = vec![r#"["AppConfig",{"name":"arena"}]"#];
    lines.extend(app);
    lines.push(r#"["Include",{"path":"areas/market/market.jsonl"}]"#);
    tree.write("app.jsonl", lines.join("\n"));
    tree.write("areas/market/market.jsonl", market.join("\n"));
    tree
}

fn holding(areas: &[&str], files: &[&str]) -> Claim {
    let set = |names: &[&str]| -> BTreeSet<String> { names.iter().map(|n| (*n).into()).collect() };
    Claim {
        areas: set(areas),
        files: set(files),
    }
}

fn market(tree: &TempTree) -> Stage {
    prepare(tree.path(), &holding(&["market"], &[])).unwrap()
}

// The ids of the copies beside the stage, in order.
fn copied(tree: &TempTree) -> Vec<String> {
    let text = std::fs::read_to_string(tree.join(DEPS)).unwrap();
    parse_world_lines(&text)
        .unwrap()
        .iter()
        .map(|(_, e)| e["args"]["$id"].as_str().unwrap().to_string())
        .collect()
}

// Why the stage does not load, if it does not.
fn problems(tree: &TempTree) -> Vec<String> {
    match crate::authoring::validate(&tree.join(STAGE), Some(tree.path())).unwrap() {
        Ok(_) => Vec::new(),
        Err(errors) => errors.iter().map(ToString::to_string).collect(),
    }
}

const STALL: &str = r#"["Prop",{"$id":"market.stall","mesh":"market.box","material":"brick"}]"#;
const BOX: &str =
    r#"["ProceduralMesh",{"$id":"market.box","generator":"box","half_extents":[1.0,1.0,1.0]}]"#;

#[test]
fn what_an_area_uses_of_the_application_is_copied_with_what_that_uses() {
    let tree = project(
        &[
            r#"["Material",{"$id":"unused"}]"#,
            r#"["Material",{"$id":"brick","albedo":"brick_map"}]"#,
            r#"["Texture",{"$id":"brick_map","generator":"puff"}]"#,
            r#"["ProceduralMesh",{"$id":"lid","generator":"box","half_extents":[1.0,0.1,1.0]}]"#,
            r#"["Model",{"$id":"crate","meshes":[{"mesh":"lid","material":"brick"}]}]"#,
        ],
        &[BOX, r#"["Prop",{"model":"crate"}]"#],
    );
    let stage = market(&tree);
    assert_eq!(stage.file, STAGE);
    assert_eq!(copied(&tree), ["brick", "brick_map", "lid", "crate"]);
    assert_eq!(stage.names, ["market.box", "Prop#0"]);
    assert_eq!(problems(&tree), Vec::<String>::new());
}

#[test]
fn a_copy_lets_go_of_the_applications_camera_and_parents_end() {
    let tree = project(
        &[
            r#"["Camera3D",{"$id":"eye"}]"#,
            r#"["Scene",{"$id":"day","camera_shot":"eye"}]"#,
            r#"["Prop",{"$id":"a","parent":"b","scene":"day"}]"#,
            r#"["Prop",{"$id":"b","parent":"a"}]"#,
            r#"["Behavior",{"$id":"spin","on":"tick"}]"#,
            r#"["PointLight",{"$id":"lamp"}]"#,
        ],
        &[r#"["Prop",{"$id":"market.sign","parent":"a","mesh":"nowhere"}]"#],
    );
    market(&tree);
    assert_eq!(copied(&tree), ["day", "a", "b"], "a cycle ends");
    let deps = std::fs::read_to_string(tree.join(DEPS)).unwrap();
    assert!(!deps.contains("eye"), "{deps}");
    // The name nothing declares stays the area's own problem.
    assert!(
        problems(&tree).iter().any(|p| p.contains("nowhere")),
        "{:?}",
        problems(&tree)
    );
}

#[test]
fn the_stage_holds_a_floor_and_a_sky_unless_the_area_does() {
    let tree = project(&[r#"["Material",{"$id":"brick"}]"#], &[BOX, STALL]);
    let types = |tree: &TempTree| -> Vec<String> {
        parse_world_lines(&std::fs::read_to_string(tree.join(STAGE)).unwrap())
            .unwrap()
            .iter()
            .map(|(_, e)| e["type"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(market(&tree).names, ["market.box", "market.stall"]);
    assert_eq!(
        types(&tree),
        [
            "Camera3D",
            "DirectionalLight",
            "Atmosphere",
            "ProceduralMesh",
            "Material",
            "Prop",
            "Include",
            "Include"
        ]
    );
    tree.write(
        "areas/market/market.jsonl",
        "[\"Atmosphere\",{}]\n[\"Planet\",{}]\n",
    );
    market(&tree);
    assert_eq!(
        types(&tree),
        ["Camera3D", "DirectionalLight", "Include", "Include"]
    );
}

#[test]
fn a_refresh_follows_the_area_once_it_has_a_stage() {
    let tree = project(&[r#"["Material",{"$id":"brick"}]"#], &[BOX]);
    let claim = holding(&["market"], &[]);
    refresh(tree.path(), &claim).unwrap();
    assert!(!tree.join(STAGE).exists(), "nobody asked for one");
    market(&tree);
    assert!(copied(&tree).is_empty());
    tree.write("areas/market/market.jsonl", format!("{BOX}\n{STALL}\n"));
    refresh(tree.path(), &claim).unwrap();
    assert_eq!(copied(&tree), ["brick"]);
}

#[test]
fn a_task_with_only_loose_files_is_shown_in_the_application() {
    let tree = project(
        &[
            r#"["Include",{"path":"lamps.jsonl"}]"#,
            r#"["Prop",{"$id":"tower"}]"#,
        ],
        &[],
    );
    tree.write("lamps.jsonl", r#"["PointLight",{}]"#);
    let claim = holding(&[], &["lamps.jsonl"]);
    let stage = prepare(tree.path(), &claim).unwrap();
    assert_eq!(
        stage,
        Stage {
            file: "app.jsonl".into(),
            names: vec!["PointLight#0".into()],
            alone: false,
        }
    );
    assert!(!previews(tree.path(), &claim));
    assert!(previews(tree.path(), &holding(&["market"], &[])));
    assert!(!tree.join(".concinnity").exists());
}

// The check, the outline, the journal and the agents' scope all pass the
// stage by.
#[test]
fn nothing_else_of_the_agents_sees_the_stage() {
    let tree = project(&[r#"["Material",{"$id":"brick"}]"#], &[BOX, STALL]);
    let journal = TempTree::new();
    let journal = Journal::at(journal.path().to_path_buf());
    let seen = || {
        let scope = Scope::of(tree.path());
        (
            check(tree.path()),
            outline(tree.path()),
            journal.snapshot(tree.path(), &scope).unwrap(),
            folders(tree.path()).unwrap(),
        )
    };
    let before = seen();
    market(&tree);
    assert!(tree.join(STAGE).exists());
    assert_eq!(seen(), before);
    for file in [STAGE, DEPS] {
        assert!(!Scope::of(tree.path()).allows(file), "{file}");
    }
}

#[test]
fn tasks_holding_different_areas_have_stages_of_their_own() {
    let tree = project(&[], &[BOX]);
    let long: Vec<String> = (0..9).map(|n| format!("{}{n}", "a".repeat(30))).collect();
    let mut all = vec!["lamps", "well"];
    all.extend(long.iter().map(String::as_str));
    for area in &all {
        tree.write(&format!("areas/{area}/{area}.jsonl"), "");
    }
    let file = |areas: &[&str]| prepare(tree.path(), &holding(areas, &[])).unwrap().file;
    assert_eq!(
        file(&["market", "lamps"]),
        ".concinnity/preview/lamps+market.jsonl"
    );
    assert_eq!(
        file(&["lamps", "well"]),
        ".concinnity/preview/lamps+well.jsonl"
    );
    // Too many to spell out still differ by any one of them.
    assert_ne!(file(&all[2..]), file(&all[2..10]));
}

#[cfg(unix)]
#[test]
fn a_stage_is_never_written_through_a_link() {
    use std::os::unix::fs::symlink;

    let outside = TempTree::new();
    let kept = outside.write("kept", "mine");
    let tree = project(&[], &[BOX]);
    std::fs::create_dir_all(tree.join(".concinnity/preview")).unwrap();
    for file in [STAGE, DEPS, ".concinnity/preview/.gitignore"] {
        symlink(&kept, tree.join(file)).unwrap();
    }
    market(&tree);
    assert!(problems(&tree).is_empty());
    assert_eq!(std::fs::read(&kept).unwrap(), b"mine");

    let tree = project(&[], &[BOX]);
    std::fs::create_dir_all(tree.join(".concinnity")).unwrap();
    symlink(outside.path(), tree.join(".concinnity/preview")).unwrap();
    assert!(prepare(tree.path(), &holding(&["market"], &[])).is_err());
    assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 1);
}
