//! What a link in a project does to the commands that change its application.

use super::{add, rm};
use concinnity_api::project::Target;

#[test]
fn an_application_a_link_leads_out_is_read_but_not_changed() {
    use std::os::unix::fs::symlink;

    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    let text = "[\"AppConfig\",{\"name\":\"Arena\"}]\n[\"Window\",{\"$id\":\"hud\"}]\n";
    dir.write("outside/arena.jsonl", text);
    let root = dir.join("project");
    let link = root.join("arena.jsonl");
    std::fs::create_dir_all(&root).unwrap();
    symlink("../outside/arena.jsonl", &link).unwrap();
    crate::test_support::open_at(&root);
    let read = Target::default().resolve();
    let changed = Target::default().resolve_to_change();
    let added = add(Target::default(), None, &["Logger".to_string()], None, None);
    let removed = rm(Target::default(), "hud");
    let path = read.as_ref().unwrap().to_string_lossy().into_owned();
    let named = Target::file(&path).resolve_to_change();
    let window = ["Window".to_string()];
    add(Target::file(&path), Some("lamp"), &window, None, None).unwrap();
    let there = std::fs::read_to_string(dir.join("outside/arena.jsonl")).unwrap();
    rm(Target::file(&path), "lamp").unwrap();
    crate::test_support::isolate_state_dir();
    assert!(there.contains("\"lamp\""), "{there}");

    let err = changed.unwrap_err().to_string();
    assert!(
        err.contains("leads out of") && err.contains("`-f`"),
        "{err}"
    );
    assert!(added.is_err() && removed.is_err());
    assert_eq!(named.unwrap(), read.unwrap());
    assert!(link.is_symlink());
    let outside = dir.join("outside");
    assert_eq!(
        std::fs::read_to_string(outside.join("arena.jsonl")).unwrap(),
        text
    );
    assert_eq!(std::fs::read_dir(outside).unwrap().count(), 1);
}

#[test]
fn an_application_linked_inside_the_project_is_changed_where_it_is() {
    use std::os::unix::fs::symlink;

    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    dir.write(
        "assets/shared/real.jsonl",
        "[\"AppConfig\",{\"name\":\"Arena\"}]\n",
    );
    let app = dir.join("app.jsonl");
    symlink("assets/shared/real.jsonl", &app).unwrap();
    crate::test_support::open_at(dir.path());
    let window = ["Window".to_string()];
    let added = add(Target::default(), Some("hud"), &window, None, None);
    let there = std::fs::read_to_string(dir.join("assets/shared/real.jsonl")).unwrap();
    let removed = rm(Target::default(), "hud");
    crate::test_support::isolate_state_dir();

    added.unwrap();
    removed.unwrap();
    assert!(there.contains("\"hud\""), "{there}");
    assert!(app.is_symlink());
    let now = std::fs::read_to_string(dir.join("assets/shared/real.jsonl")).unwrap();
    assert!(!now.contains("\"hud\""), "{now}");
}

#[test]
fn an_app_file_linked_to_nothing_is_named() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    let app = dir.write("x", "").with_file_name("app.jsonl");
    std::os::unix::fs::symlink("gone.jsonl", &app).unwrap();
    crate::test_support::open_at(dir.path());
    let link = app.to_string_lossy().into_owned();
    let found = rm(Target::default(), "hud");
    let named = rm(Target::file(&link), "hud");
    crate::test_support::isolate_state_dir();
    for refused in [found, named] {
        let err = refused.unwrap_err().to_string();
        assert!(err.contains("app.jsonl is a link to nothing"), "{err}");
    }
}
