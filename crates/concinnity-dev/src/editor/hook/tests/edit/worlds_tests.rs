//! Tests for the Worlds panel's actions: the listing the hook builds, what
//! opening a world retargets, the naming rules a New has to pass, and the two
//! confirmations (delete, and switching away from unsaved edits). The start
//! screen's own behavior is next door in `worlds_start_tests.rs`, which shares
//! these fixtures.

use concinnity_cook::authoring::world::parse_world_jsonl;
use concinnity_engine::ecs::World;

use crate::editor::hook::tests::fixtures::{
    button_index, hook_at, open_project, press_modal, prop_entry, select, selected, set_world_name,
    world_names, world_row_index, write_world,
};
use crate::editor::panels::registry::PanelKey;
use crate::editor::session_store;
use crate::editor::worlds::WorldsAction;

// The listing is the project's worlds newest-edited first, the root world
// included, with the session's own world marked.
#[test]
fn the_listing_is_newest_first_and_marks_the_open_world() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    open_project(dir.path());
    let root = dir.path();
    let arena = write_world(root, "arena", &[], 1_000);
    write_world(root, "lobby", &[], 3_000);
    write_world(dir.path(), "world", &[], 2_000);

    let h = hook_at(&arena, Vec::new());
    assert_eq!(world_names(&h), ["lobby", "world", "arena"]);
    assert!(h.worlds.rows[world_row_index(&h, "arena")].open);
    assert!(!h.worlds.rows[world_row_index(&h, "lobby")].open);

    crate::test_support::isolate_state_dir();
}

// Opening a world moves the whole session onto it: the path a SAVE writes, the
// working entries with a clean history, and every piece of state that indexed
// the world left behind. The compiled world follows on the rebuild this asks
// for.
#[test]
fn opening_a_world_retargets_the_whole_session() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    open_project(dir.path());
    let root = dir.path();
    let arena = write_world(root, "arena", &[prop_entry("crate_a")], 1_000);
    write_world(
        root,
        "lobby",
        &[prop_entry("desk"), prop_entry("lamp")],
        2_000,
    );

    let mut h = hook_at(&arena, vec![prop_entry("crate_a")]);
    h.open[PanelKey::Worlds] = true;
    // A session with history, a selection, and per-world hide state behind it.
    h.entries.push(prop_entry("crate_b"));
    h.mark_changed();
    h.saved = h.entries.clone();
    h.dirty = false;
    select(&mut h, &["crate_a"]);
    h.hidden_assets.insert(h.handle_for("crate_b"));
    h.rebuild_preview = false;
    assert!(h.can_undo());

    let mut world = World::new();
    let i = world_row_index(&h, "lobby");
    h.apply_worlds_action(WorldsAction::Open(i), &mut world);

    assert_eq!(h.world_path, root.join("lobby.jsonl").to_string_lossy());
    assert_eq!(h.entries.len(), 2);
    assert_eq!(h.entries[0]["args"]["$id"], "desk");
    assert_eq!(h.saved, h.entries, "the loaded list is what is on disk");
    assert_eq!(h.baseline, h.entries);
    assert!(!h.dirty);
    assert!(
        !h.can_undo(),
        "the history belonged to the world left behind"
    );
    assert!(
        h.rebuild_preview && h.rebuild_required,
        "the compiled world is swapped on the next frame"
    );
    assert!(h.world_shadows.is_none());
    assert!(h.assets.stale && h.assets.groups.is_empty());
    assert_eq!(selected(&h).len(), 0);
    assert!(h.hidden_assets.is_empty());
    assert!(!h.open[PanelKey::Worlds], "the panel has done its job");
    assert!(h.worlds.rows[world_row_index(&h, "lobby")].open);

    crate::test_support::isolate_state_dir();
}

// A world file that will not parse leaves the session on the world it has, and
// says why on the panel's status line.
#[test]
fn opening_an_unparseable_world_keeps_the_open_one() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    open_project(dir.path());
    let root = dir.path();
    let arena = write_world(root, "arena", &[prop_entry("crate_a")], 1_000);
    write_world(root, "broken", &[], 2_000);
    std::fs::write(root.join("broken.jsonl"), "{not json").unwrap();

    let mut h = hook_at(&arena, vec![prop_entry("crate_a")]);
    let mut world = World::new();
    let i = world_row_index(&h, "broken");
    h.apply_worlds_action(WorldsAction::Open(i), &mut world);

    assert_eq!(h.world_path, arena.to_string_lossy());
    assert_eq!(h.entries.len(), 1);
    assert!(h.worlds.status.is_some(), "the failure is reported");

    crate::test_support::isolate_state_dir();
}

// `+` opens the editor on an empty world straight away, with nothing on disk
// and nothing named. The first SAVE asks what to call it, and only then does a
// file appear and list.
#[test]
fn plus_opens_an_untitled_world_that_the_first_save_names() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    open_project(dir.path());
    let root = dir.path();
    let arena = write_world(root, "arena", &[prop_entry("crate_a")], 1_000);

    let mut h = hook_at(&arena, vec![prop_entry("crate_a")]);
    h.open[PanelKey::Worlds] = true;
    let mut world = World::new();
    h.apply_worlds_action(WorldsAction::New, &mut world);

    assert!(h.untitled, "the session is on a world with no home yet");
    assert!(h.entries.is_empty() && !h.dirty);
    assert!(
        !h.open[PanelKey::Worlds],
        "the panel steps aside for the empty world"
    );
    assert!(h.modal.is_none(), "nothing is asked until a save");
    assert_eq!(world_names(&h), ["arena"], "and nothing is on disk");

    // SAVE asks for the name rather than writing.
    h.save();
    assert!(h.prompting(), "the prompt is up with its field");

    set_world_name(&mut h, " lobby ");
    press_modal(&mut h, &mut world, "Save");
    let created = root.join("lobby.jsonl");
    assert!(created.exists());
    assert_eq!(h.world_path, created.to_string_lossy());
    assert!(!h.untitled && !h.dirty);
    assert!(world_names(&h).contains(&"lobby".to_string()));
    // The new file is an application, named as it was.
    let text = std::fs::read_to_string(&created).unwrap();
    assert_eq!(
        concinnity_cook::authoring::world::declared_app_name(&text).as_deref(),
        Some("lobby"),
        "{text}"
    );

    crate::test_support::isolate_state_dir();
}

// A name that cannot become a world brings the prompt back saying why, with the
// session still untitled and nothing written.
#[test]
fn the_name_prompt_reopens_on_a_name_it_cannot_use() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    open_project(dir.path());
    let root = dir.path();
    let arena = write_world(root, "arena", &[], 1_000);

    let mut h = hook_at(&arena, Vec::new());
    let mut world = World::new();
    h.apply_worlds_action(WorldsAction::New, &mut world);

    for (typed, expect) in [("   ", "name"), ("arena", "exists"), ("a/b", "/")] {
        h.save();
        set_world_name(&mut h, typed);
        press_modal(&mut h, &mut world, "Save");
        let message = h.modal.as_ref().map_or_default(|m| m.message.clone());
        assert!(
            h.prompting() && message.contains(expect),
            "'{typed}' was rejected as: {message}"
        );
        assert!(h.untitled, "'{typed}' left the session untitled");
        assert_eq!(world_names(&h), ["arena"], "nothing was created");
        h.modal = None;
    }

    crate::test_support::isolate_state_dir();
}

// Delete asks first: the file survives a Cancel, and a confirm takes both it
// and the session state kept under its name.
#[test]
fn delete_asks_first_then_removes_the_file_and_its_session_entry() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    open_project(dir.path());
    let root = dir.path();
    let arena = write_world(root, "arena", &[], 1_000);
    let lobby = write_world(root, "lobby", &[], 2_000);

    // A session prop_entry for the world about to go.
    let store_path = session_store::default_path().expect("the temp project has a store");
    let mut store = session_store::SessionStore::default();
    store
        .worlds
        .insert("lobby".to_string(), session_store::WorldSession::default());
    store
        .worlds
        .insert("arena".to_string(), session_store::WorldSession::default());
    session_store::save(&store_path, &store).unwrap();

    let mut h = hook_at(&arena, Vec::new());
    let mut world = World::new();
    let i = world_row_index(&h, "lobby");

    // Cancel leaves everything alone.
    h.apply_worlds_action(WorldsAction::Delete(i), &mut world);
    let buttons = &h.modal.as_ref().expect("a dialog is open").buttons;
    assert_eq!(buttons.len(), 2);
    assert!(
        buttons[button_index(&h, "Delete")].danger,
        "the destructive button is marked"
    );
    press_modal(&mut h, &mut world, "Cancel");
    assert!(h.modal.is_none() && lobby.exists());

    // Confirming takes the file and the store entry.
    h.apply_worlds_action(WorldsAction::Delete(i), &mut world);
    press_modal(&mut h, &mut world, "Delete");
    assert!(h.modal.is_none());
    assert!(!lobby.exists());
    assert_eq!(world_names(&h), ["arena"]);
    let back = session_store::load(&store_path);
    assert!(!back.worlds.contains_key("lobby"));
    assert!(
        back.worlds.contains_key("arena"),
        "only the deleted one goes"
    );

    crate::test_support::isolate_state_dir();
}

// Deleting the world the session has open is allowed: it keeps running on the
// entries it holds, and since none of them are on disk any more it reads as
// unsaved, so a later SAVE writes the file back.
#[test]
fn deleting_the_open_world_keeps_the_session_and_marks_it_unsaved() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    open_project(dir.path());
    let root = dir.path();
    let arena = write_world(root, "arena", &[prop_entry("crate_a")], 1_000);

    let mut h = hook_at(&arena, vec![prop_entry("crate_a")]);
    let mut world = World::new();
    let i = world_row_index(&h, "arena");
    h.apply_worlds_action(WorldsAction::Delete(i), &mut world);
    press_modal(&mut h, &mut world, "Delete");

    assert!(!arena.exists());
    assert_eq!(
        h.world_path,
        arena.to_string_lossy(),
        "still the edit target"
    );
    assert_eq!(h.entries.len(), 1, "the session keeps its entries");
    assert!(h.dirty, "nothing of the world is on disk any more");
    assert!(h.worlds.rows.is_empty());

    // A save writes it back.
    h.save();
    assert!(arena.exists() && !h.dirty);

    crate::test_support::isolate_state_dir();
}

// Switching away from unsaved edits asks first, with all three answers.
#[test]
fn a_dirty_switch_asks_and_cancel_stays_put() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    open_project(dir.path());
    let root = dir.path();
    let arena = write_world(root, "arena", &[prop_entry("crate_a")], 1_000);
    write_world(root, "lobby", &[prop_entry("desk")], 2_000);

    let mut h = hook_at(&arena, vec![prop_entry("crate_a")]);
    h.entries.push(prop_entry("crate_b"));
    h.mark_changed();
    assert!(h.dirty);

    let mut world = World::new();
    let i = world_row_index(&h, "lobby");
    h.apply_worlds_action(WorldsAction::Open(i), &mut world);
    assert_eq!(h.modal.as_ref().unwrap().buttons.len(), 3);
    assert!(h.modal.as_ref().unwrap().buttons[button_index(&h, "Discard")].danger);

    press_modal(&mut h, &mut world, "Cancel");
    assert_eq!(h.world_path, arena.to_string_lossy(), "nothing switched");
    assert!(h.dirty, "the edits are still only in memory");
    assert_eq!(h.entries.len(), 2);

    crate::test_support::isolate_state_dir();
}

#[test]
fn a_dirty_switch_saves_before_switching() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    open_project(dir.path());
    let root = dir.path();
    let arena = write_world(root, "arena", &[prop_entry("crate_a")], 1_000);
    let lobby = write_world(root, "lobby", &[prop_entry("desk")], 2_000);

    let mut h = hook_at(&arena, vec![prop_entry("crate_a")]);
    h.entries.push(prop_entry("crate_b"));
    h.mark_changed();

    let mut world = World::new();
    let i = world_row_index(&h, "lobby");
    h.apply_worlds_action(WorldsAction::Open(i), &mut world);
    press_modal(&mut h, &mut world, "Save");

    let written = parse_world_jsonl(&std::fs::read_to_string(&arena).unwrap())
        .expect("the edits were written before the switch");
    assert_eq!(written.len(), 2);
    assert_eq!(h.world_path, lobby.to_string_lossy());
    assert_eq!(h.entries.len(), 1, "and the switch happened");
    assert!(!h.dirty);

    crate::test_support::isolate_state_dir();
}

#[test]
fn a_dirty_switch_can_discard_the_edits() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    open_project(dir.path());
    let root = dir.path();
    let arena = write_world(root, "arena", &[prop_entry("crate_a")], 1_000);
    let lobby = write_world(root, "lobby", &[prop_entry("desk")], 2_000);

    let mut h = hook_at(&arena, vec![prop_entry("crate_a")]);
    h.entries.push(prop_entry("crate_b"));
    h.mark_changed();

    let mut world = World::new();
    let i = world_row_index(&h, "lobby");
    h.apply_worlds_action(WorldsAction::Open(i), &mut world);
    press_modal(&mut h, &mut world, "Discard");

    let untouched = parse_world_jsonl(&std::fs::read_to_string(&arena).unwrap())
        .expect("the world left behind still parses");
    assert_eq!(untouched.len(), 1, "the edits were dropped, not written");
    assert_eq!(h.world_path, lobby.to_string_lossy());
    assert!(!h.dirty);

    crate::test_support::isolate_state_dir();
}

// The triple-dot opens a row's menu, held by path so a refreshed listing cannot
// slide it onto another world; every other press closes it again.
#[test]
fn the_row_menu_opens_on_the_dot_and_closes_on_anything_else() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    open_project(dir.path());
    let root = dir.path();
    let arena = write_world(root, "arena", &[], 1_000);
    write_world(root, "lobby", &[], 3_000);

    let mut h = hook_at(&arena, Vec::new());
    h.open[PanelKey::Worlds] = true;
    let mut world = World::new();
    let i = world_row_index(&h, "arena");
    h.apply_worlds_action(WorldsAction::OpenMenu(i), &mut world);
    assert_eq!(
        h.worlds.menu.as_deref(),
        Some(arena.to_string_lossy().as_ref())
    );
    assert_eq!(h.make_worlds_view().menu, Some(i));

    // Picking Delete from it closes the menu and raises the confirmation.
    h.apply_worlds_action(WorldsAction::OpenMenu(i), &mut world);
    h.apply_worlds_action(WorldsAction::Delete(i), &mut world);
    assert!(
        h.worlds.menu.is_none(),
        "the menu is done once it has picked"
    );
    assert!(h.modal.is_some(), "and the delete still asks first");

    crate::test_support::isolate_state_dir();
}

// `+` while the open world is dirty takes the same guard as any other switch.
#[test]
fn a_dirty_plus_asks_before_leaving_the_world() {
    crate::test_support::own_process();
    let dir = concinnity_testing::TempTree::new();
    open_project(dir.path());
    let root = dir.path();
    let arena = write_world(root, "arena", &[prop_entry("crate_a")], 1_000);

    let mut h = hook_at(&arena, vec![prop_entry("crate_a")]);
    h.entries.push(prop_entry("crate_b"));
    h.mark_changed();

    let mut world = World::new();
    h.apply_worlds_action(WorldsAction::New, &mut world);
    assert_eq!(h.modal.as_ref().unwrap().buttons.len(), 3);
    assert!(!h.untitled, "the world is not left until the guard clears");

    press_modal(&mut h, &mut world, "Discard");
    assert!(h.untitled && h.entries.is_empty());

    crate::test_support::isolate_state_dir();
}

// The recent-projects screen, with stand-ins for its dialogs and restart: each
// records what it was asked to open and reports a failed restart.
mod projects_screen {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    use crate::editor::hook::EditorHook;
    use crate::editor::projects::{self, Ops};
    use crate::editor::worlds::WorldsAction;

    static RELAUNCHED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    static PICKED: Mutex<Option<PathBuf>> = Mutex::new(None);

    fn relaunch(_home: &Path, project: &Path) -> std::io::Error {
        RELAUNCHED.lock().unwrap().push(project.to_path_buf());
        std::io::Error::other("restart refused")
    }
    #[expect(
        clippy::unnecessary_wraps,
        reason = "stands in for a dialog, which can fail"
    )]
    fn pick() -> std::io::Result<Option<PathBuf>> {
        Ok(PICKED.lock().unwrap().clone())
    }
    fn refuse() -> std::io::Result<Option<PathBuf>> {
        Err(std::io::Error::other("no app there"))
    }
    const OPS: Ops = Ops {
        create: pick,
        open: pick,
        relaunch,
    };

    fn screen(home: &Path) -> EditorHook {
        EditorHook::new("app.jsonl".into(), Vec::new()).with_projects_screen(home.to_path_buf())
    }

    fn listed(h: &EditorHook) -> Vec<String> {
        h.worlds.rows.iter().map(|r| r.path.clone()).collect()
    }

    // Remove takes a project off the list and leaves its folder alone.
    #[test]
    fn remove_takes_a_project_off_the_list_only() {
        crate::test_support::own_process();
        let tree = concinnity_testing::TempTree::new();
        let home = tree.join("home");
        let (a, b) = (tree.join("a"), tree.join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        projects::remember(&home, &a).unwrap();
        projects::remember(&home, &b).unwrap();

        let mut h = screen(&home);
        let b_row = listed(&h).iter().position(|p| Path::new(p) == b).unwrap();
        h.apply_projects_action_with(WorldsAction::Delete(b_row), OPS);
        assert_eq!(listed(&h), [a.to_string_lossy()]);
        assert!(b.is_dir());
        assert_eq!(projects::recent_projects(&home), [a]);
        assert_eq!(h.worlds.status, None);
    }

    // Remove, clicked through the engine's own menu: the click closes the menu
    // and sends the pick in one step, before the hook reads that pick, and the
    // next frame of the hook still removes the row the menu was opened on.
    #[test]
    fn remove_works_through_the_real_menu() {
        use crate::editor::hook::tests::fixtures::{RealUi, ui_event};
        use crate::editor::worlds::panel::{CONTEXT, MENU_PICK};

        crate::test_support::own_process();
        let tree = concinnity_testing::TempTree::new();
        let home = tree.join("home");
        let (a, b) = (tree.join("a"), tree.join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        projects::remember(&home, &a).unwrap();
        projects::remember(&home, &b).unwrap();
        let mut h = screen(&home);
        let mut ui = RealUi::start(&mut h);

        // `b` leads the list; its menu opens as the list's right click asks.
        assert_eq!(listed(&h)[0], b.to_string_lossy());
        ui.send(ui_event(CONTEXT, 0));
        ui.idle(&mut h);
        ui.pick(&mut h, MENU_PICK, 1);
        ui.idle(&mut h);
        assert_eq!(listed(&h), [a.to_string_lossy()]);
        assert!(b.is_dir());
        assert_eq!(h.worlds.menu, None);
    }

    // A row, Open folder and Create app each restart on their project; a
    // failure shows on the status line, and the next action that does not
    // fail clears it.
    #[test]
    fn opening_restarts_on_the_project_and_a_failure_shows_until_the_next_action() {
        crate::test_support::own_process();
        RELAUNCHED.lock().unwrap().clear();
        let tree = concinnity_testing::TempTree::new();
        let home = tree.join("home");
        let (a, picked) = (tree.join("a"), tree.join("picked"));
        std::fs::create_dir_all(&a).unwrap();
        projects::remember(&home, &a).unwrap();
        *PICKED.lock().unwrap() = Some(picked.clone());

        let mut h = screen(&home);
        h.apply_projects_action_with(WorldsAction::Open(0), OPS);
        h.apply_projects_action_with(WorldsAction::OpenFolder, OPS);
        h.apply_projects_action_with(WorldsAction::New, OPS);
        assert_eq!(*RELAUNCHED.lock().unwrap(), [a, picked.clone(), picked]);
        let status = h.worlds.status.clone().expect("the failed restart shows");
        assert!(status.contains("restart refused"), "{status}");

        // A cancelled dialog clears it, and a refused folder replaces it.
        *PICKED.lock().unwrap() = None;
        h.apply_projects_action_with(WorldsAction::OpenFolder, OPS);
        assert_eq!(h.worlds.status, None);
        let refusing = Ops {
            open: refuse,
            ..OPS
        };
        h.apply_projects_action_with(WorldsAction::OpenFolder, refusing);
        let status = h.worlds.status.clone().unwrap();
        assert!(status.contains("no app there"), "{status}");
        h.apply_projects_action_with(WorldsAction::New, OPS);
        assert_eq!(h.worlds.status, None);
    }
}
