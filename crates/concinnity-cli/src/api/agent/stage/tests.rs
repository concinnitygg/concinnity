use std::collections::BTreeSet;

use concinnity_cook::authoring::world::parse_world_lines;
use concinnity_testing::TempTree;

use super::*;
use crate::project::previews_of;

const AREA: &str = "assets/areas/market/market.jsonl";

// A project whose application has a `market` area: `app` is the application's
// own lines after its name, and `market` the area's.
fn project(app: &[&str], market: &[&str]) -> TempTree {
    let tree = TempTree::new();
    let mut lines = vec![r#"["AppConfig",{"name":"arena"}]"#];
    lines.extend(app);
    lines.push(r#"["Include",{"path":"assets/areas/market/market.jsonl"}]"#);
    tree.write("app.jsonl", lines.join("\n"));
    tree.write(AREA, market.join("\n"));
    tree
}

// Where the stage of the `market` area of the project in `tree` is kept.
fn stage_of(tree: &TempTree) -> PathBuf {
    previews_of(tree.path()).join("market.jsonl")
}

fn holding(areas: &[&str], files: &[&str]) -> Claim {
    let set = |names: &[&str]| -> BTreeSet<String> { names.iter().map(|n| (*n).into()).collect() };
    Claim {
        areas: areas
            .iter()
            .map(|name| format!("assets/areas/{name}"))
            .collect(),
        files: set(files),
    }
}

fn market(tree: &TempTree) -> Stage {
    prepare(
        &Layout::of(tree.path()).unwrap(),
        None,
        &holding(&["market"], &[]),
        false,
    )
    .unwrap()
}

// The ids of the copies the stage holds, in order.
fn copied(tree: &TempTree) -> Vec<String> {
    let text = std::fs::read_to_string(stage_of(tree)).unwrap();
    parse_world_lines(&text)
        .unwrap()
        .iter()
        .filter_map(|(_, e)| e["args"]["$id"].as_str())
        .filter(|id| !id.starts_with("_stage."))
        .map(str::to_string)
        .collect()
}

// Why the stage does not load, if it does not.
fn problems(tree: &TempTree) -> Vec<String> {
    match crate::authoring::validate(&stage_of(tree), Some(&Root::at(tree.path()))).unwrap() {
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
    // It is kept out of the project, which is given nothing.
    assert_eq!(Path::new(&stage.file), stage_of(&tree));
    assert!(!stage_of(&tree).starts_with(tree.path()));
    assert!(!tree.join(".concinnity").exists());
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
    let stage = std::fs::read_to_string(stage_of(&tree)).unwrap();
    assert!(!stage.contains("eye"), "{stage}");
    // The name nothing declares stays the area's own problem.
    assert!(
        problems(&tree).iter().any(|p| p.contains("nowhere")),
        "{:?}",
        problems(&tree)
    );
}

#[test]
fn an_area_whose_behavior_uses_the_applications_variables_loads() {
    let shared =
        r#"["Variables",{"$id":"rules.vars","vars":[{"name":"heat","value":{"float":0}}]}]"#;
    let warm = r#"["Behavior",{"$id":"market.warm","on":"tick","do":[{"set":{"var":"heat","value":{"float":1.5}}}]}]"#;
    let tree = project(&[shared], &[BOX, warm]);
    market(&tree);
    assert_eq!(copied(&tree), ["rules.vars"]);
    assert_eq!(problems(&tree), Vec::<String>::new());
    // A world has one, so an area's own stands alone, as the application
    // that declares both does not load either.
    let own = shared.replace("rules.vars", "market.vars");
    tree.write(AREA, [BOX, warm, &own].join("\n"));
    market(&tree);
    assert_eq!(copied(&tree), Vec::<String>::new());
    assert_eq!(problems(&tree), Vec::<String>::new());
}

#[test]
fn the_stage_holds_a_floor_and_a_sky_unless_the_area_does() {
    let tree = project(&[r#"["Material",{"$id":"brick"}]"#], &[BOX, STALL]);
    let types = |tree: &TempTree| -> Vec<String> {
        parse_world_lines(&std::fs::read_to_string(stage_of(tree)).unwrap())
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
            "Material",
            "Include"
        ]
    );
    tree.write(AREA, "[\"Atmosphere\",{}]\n[\"Planet\",{}]\n");
    market(&tree);
    assert_eq!(types(&tree), ["Camera3D", "DirectionalLight", "Include"]);
}

#[test]
fn a_stage_prepared_again_follows_the_area() {
    let tree = project(&[r#"["Material",{"$id":"brick"}]"#], &[BOX]);
    market(&tree);
    assert!(copied(&tree).is_empty());
    tree.write(AREA, format!("{BOX}\n{STALL}\n"));
    market(&tree);
    assert_eq!(copied(&tree), ["brick"]);
}

#[test]
fn an_area_two_applications_include_is_staged_in_the_one_the_prompt_is_about() {
    let tree = project(&[r#"["Material",{"$id":"brick"}]"#], &[BOX, STALL]);
    tree.write(
        "bench.jsonl",
        [
            r#"["AppConfig",{"name":"bench"}]"#,
            r#"["Material",{"$id":"brick","albedo":"brick_map"}]"#,
            r#"["Texture",{"$id":"brick_map","generator":"puff"}]"#,
            r#"["Include",{"path":"assets/areas/market/market.jsonl"}]"#,
        ]
        .join("\n"),
    );
    let claim = holding(&["market"], &[]);
    market(&tree);
    assert_eq!(copied(&tree), ["brick"]);
    prepare(
        &Layout::of(tree.path()).unwrap(),
        Some("bench.jsonl"),
        &claim,
        false,
    )
    .unwrap();
    assert_eq!(copied(&tree), ["brick", "brick_map"]);
    prepare(
        &Layout::of(tree.path()).unwrap(),
        Some("app.jsonl"),
        &claim,
        false,
    )
    .unwrap();
    assert_eq!(copied(&tree), ["brick"]);
}

#[test]
fn a_task_with_only_loose_files_is_shown_in_the_application() {
    let tree = project(
        &[
            r#"["Include",{"path":"assets/lamps.jsonl"}]"#,
            r#"["Prop",{"$id":"tower"}]"#,
        ],
        &[],
    );
    tree.write("assets/lamps.jsonl", r#"["PointLight",{}]"#);
    let claim = holding(&[], &["assets/lamps.jsonl"]);
    let stage = prepare(&Layout::of(tree.path()).unwrap(), None, &claim, false).unwrap();
    assert_eq!(
        stage,
        Stage {
            file: "app.jsonl".into(),
            names: vec!["PointLight#0".into()],
            alone: false,
            camera: false,
        }
    );
    // Among several applications, it is the one the prompt is about.
    tree.write(
        "bench.jsonl",
        "[\"AppConfig\",{\"name\":\"bench\"}]\n[\"Include\",{\"path\":\"assets/lamps.jsonl\"}]\n",
    );
    let refused = prepare(&Layout::of(tree.path()).unwrap(), None, &claim, false).unwrap_err();
    assert!(refused.contains("several applications"), "{refused}");
    let stage = prepare(
        &Layout::of(tree.path()).unwrap(),
        Some("bench.jsonl"),
        &claim,
        false,
    )
    .unwrap();
    assert_eq!(stage.file, "bench.jsonl");
}

#[test]
fn a_look_at_the_whole_application_names_what_the_tasks_areas_and_files_declare() {
    let tree = project(
        &[
            r#"["Include",{"path":"assets/lamps.jsonl"}]"#,
            r#"["Prop",{"$id":"tower"}]"#,
            r#"["Camera3D",{"$id":"eye"}]"#,
        ],
        &[
            r#"["Include",{"path":"assets/areas/market/stalls.jsonl"}]"#,
            r#"["Prop",{"$id":"market.well"}]"#,
        ],
    );
    tree.write(
        "assets/areas/market/stalls.jsonl",
        r#"["Prop",{"$id":"market.stall"}]"#,
    );
    tree.write("assets/lamps.jsonl", r#"["Prop",{"$id":"lamp"}]"#);
    let stage = prepare(
        &Layout::of(tree.path()).unwrap(),
        None,
        &holding(&["market"], &[]),
        true,
    )
    .unwrap();
    assert_eq!(
        stage,
        Stage {
            file: "app.jsonl".into(),
            names: vec!["market.stall".into(), "market.well".into()],
            alone: false,
            camera: true,
        }
    );
    assert!(!stage_of(&tree).exists(), "no stage is written for it");
    let both = holding(&["market"], &["assets/lamps.jsonl"]);
    let stage = prepare(&Layout::of(tree.path()).unwrap(), None, &both, true).unwrap();
    assert_eq!(stage.names, ["lamp", "market.stall", "market.well"]);
}

#[test]
fn tasks_holding_different_areas_have_stages_of_their_own() {
    let tree = project(&[], &[BOX]);
    let long: Vec<String> = (0..9).map(|n| format!("{}{n}", "a".repeat(30))).collect();
    let mut all = vec!["lamps", "well"];
    all.extend(long.iter().map(String::as_str));
    for area in &all {
        tree.write(&format!("assets/areas/{area}/{area}.jsonl"), "");
    }
    let file = |areas: &[&str]| {
        let stage = prepare(
            &Layout::of(tree.path()).unwrap(),
            None,
            &holding(areas, &[]),
            false,
        )
        .unwrap()
        .file;
        let name = Path::new(&stage).file_name().unwrap();
        name.to_string_lossy().into_owned()
    };
    assert_eq!(file(&["market", "lamps"]), "lamps+market.jsonl");
    assert_eq!(file(&["lamps", "well"]), "lamps+well.jsonl");
    // Too many to spell out still differ by any one of them.
    assert_ne!(file(&all[2..]), file(&all[2..10]));
}

#[cfg(unix)]
#[test]
fn a_stage_is_never_written_through_a_link() {
    let outside = TempTree::new();
    let kept = outside.write("kept", "mine");
    let tree = project(&[], &[BOX]);
    std::fs::create_dir_all(previews_of(tree.path())).unwrap();
    std::os::unix::fs::symlink(&kept, stage_of(&tree)).unwrap();
    market(&tree);
    assert!(problems(&tree).is_empty());
    assert_eq!(std::fs::read(&kept).unwrap(), b"mine");
}
