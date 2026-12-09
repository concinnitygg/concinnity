//! `EditorHook`: the Worlds panel's actions. Opening a world retargets the whole
//! session -- the path SAVE writes, the working entries and their history, the
//! hot-reload watcher, and the per-world session state -- then asks for the
//! preview rebuild that swaps the compiled world under the live backend, the
//! same machinery every other rebuild takes. `+` retargets the same way onto an
//! empty world that is not on disk yet, so the editor comes up in full on it and
//! the first SAVE asks for a name; deleting removes the file and the session
//! store's entry for it. Both switches run behind the confirmation dialog
//! whenever the open world has unsaved edits.

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::entry_type_name;
use concinnity_engine::components::UiEvent;
use concinnity_engine::ecs::World;
use std::path::{Path, PathBuf};

use super::worlds_state::ItemsKey;

use crate::editor::entry_list::EntryList;
use crate::editor::history::History;
use crate::editor::hook::EditorHook;
use crate::editor::hook::worlds_start::Adopt;
use crate::editor::panels::registry::PanelKey;
use crate::editor::worlds::panel::WorldsView;
use crate::editor::worlds::{WorldRow, WorldTarget, WorldsAction, WorldsConfirm};
use crate::editor::{modal, projects, session_store, worlds};

impl EditorHook {
    // Re-read the project's worlds. The listing changes only when the panel
    // acts on it (or when it opens), so the draw and press paths resolve
    // against this rather than reading the directory every frame.
    pub(in crate::editor::hook) fn refresh_worlds(&mut self) {
        if let Some(home) = &self.projects_home {
            self.worlds.rows = projects::recent_projects(home)
                .into_iter()
                .map(|path| WorldRow {
                    name: path
                        .file_name()
                        .map_or_else(|| path.to_string_lossy(), |n| n.to_string_lossy())
                        .into_owned(),
                    path: path.to_string_lossy().into_owned(),
                    open: false,
                })
                .collect();
            return;
        }
        let open = Path::new(&self.world_path);
        self.worlds.rows = worlds::files::list(crate::project::content_root().as_deref())
            .into_iter()
            .map(|w| WorldRow {
                open: w.path == open,
                name: w.name,
                path: w.path.to_string_lossy().into_owned(),
            })
            .collect();
    }

    // Show the panel, with a fresh listing.
    pub(in crate::editor::hook) fn open_worlds_panel(&mut self) {
        self.open[PanelKey::Worlds] = true;
        self.worlds.reset_view();
        self.refresh_worlds();
    }

    // Rebuild the list items when the listing, the presentation, or the row
    // it marks changed.
    pub(in crate::editor::hook) fn prepare_worlds(&mut self) {
        let selected = self.worlds_row_of(self.worlds.selected.as_ref());
        let current = self.worlds.items_key.as_ref().is_some_and(|k| {
            k.rows == self.worlds.rows && k.start == self.start_mode && k.selected == selected
        });
        if current {
            return;
        }
        let mode = self.worlds_mode();
        self.worlds.items = worlds::panel::rows(&self.worlds.rows, mode, selected);
        self.worlds.items_key = Some(ItemsKey {
            rows: self.worlds.rows.clone(),
            start: self.start_mode,
            selected,
        });
        self.worlds.items_rev += 1;
    }

    pub(in crate::editor::hook) fn make_worlds_view(&self) -> WorldsView<'_> {
        WorldsView {
            rows_rev: self.worlds.items_rev,
            rows: &self.worlds.items,
            layout: self.worlds_layout(),
            status: self.worlds.status.as_deref(),
            menu: self.worlds_row_of(self.worlds.menu.as_ref()),
            projects: self.projects_home.is_some(),
        }
    }

    // A press off the open row menu, or Escape, closed it.
    pub(in crate::editor::hook) fn observe_worlds(&mut self, world: &World) {
        if self.worlds.menu.is_some()
            && !worlds::panel::menu_open(world)
            && !self.pick_pending(world, worlds::panel::MENU_PICK)
        {
            self.worlds.menu = None;
        }
    }

    // The action a Worlds event asks for, if it is one.
    pub(in crate::editor::hook) fn worlds_event(&self, event: &UiEvent) -> Option<WorldsAction> {
        worlds::panel::action(
            event,
            self.worlds_mode(),
            self.projects_home.is_some(),
            self.worlds_row_of(self.worlds.preview.as_ref()),
            self.worlds_row_of(self.worlds.menu.as_ref()),
        )
    }

    // Act on what the user asked of the panel. Every action but opening the
    // menu closes it, so no menu is left over a list it no longer describes.
    pub(in crate::editor::hook) fn apply_worlds_action(
        &mut self,
        action: WorldsAction,
        world: &mut World,
    ) {
        let opening_menu = matches!(action, WorldsAction::OpenMenu(_));
        if self.projects_home.is_some() {
            self.apply_projects_action(action);
            if !opening_menu {
                self.worlds.menu = None;
            }
            return;
        }
        match action {
            WorldsAction::New => self.request_world(WorldTarget::Untitled, world),
            WorldsAction::Select(i) => self.select_world(i),
            WorldsAction::Open(i) if self.start_mode => self.open_from_start(i, world),
            WorldsAction::Open(i) => {
                if let Some(row) = self.worlds.rows.get(i) {
                    let target = WorldTarget::Open(row.path.clone());
                    self.request_world(target, world);
                }
            }
            WorldsAction::OpenMenu(i) => {
                self.worlds.menu = self.worlds.rows.get(i).map(|r| r.path.clone());
            }
            WorldsAction::Delete(i) => self.confirm_delete_world(i),
            WorldsAction::OpenFolder => {}
        }
        if !opening_menu {
            self.worlds.menu = None;
        }
    }

    // The recent-projects screen's actions: Create app makes an app and opens
    // it, Open folder opens an existing one, a row opens its project, and the
    // menu's Remove takes a project off the list without touching it. Opening
    // restarts the process on the project, so a failure is all that comes back
    // to show; any other outcome clears the last one.
    fn apply_projects_action(&mut self, action: WorldsAction) {
        self.apply_projects_action_with(action, projects::Ops::SYSTEM);
    }

    // [`Self::apply_projects_action`] through `ops`.
    pub(in crate::editor::hook) fn apply_projects_action_with(
        &mut self,
        action: WorldsAction,
        ops: projects::Ops,
    ) {
        let home = self.projects_home.clone().unwrap_or_default();
        let open = |dir: &Path| {
            format!(
                "Could not open {}: {}",
                projects::folder_name(dir),
                (ops.relaunch)(&home, dir)
            )
        };
        let picked = |result: std::io::Result<Option<PathBuf>>, what: &str| match result {
            Ok(Some(dir)) => Some(open(&dir)),
            Ok(None) => None,
            Err(e) => Some(format!("Could not {what}: {e}")),
        };
        let failure = match action {
            WorldsAction::New => picked((ops.create)(), "create the app"),
            WorldsAction::OpenFolder => picked((ops.open)(), "open the folder"),
            WorldsAction::Select(i) | WorldsAction::Open(i) => {
                self.worlds.rows.get(i).map(|r| open(Path::new(&r.path)))
            }
            WorldsAction::OpenMenu(i) => {
                self.worlds.menu = self.worlds.rows.get(i).map(|r| r.path.clone());
                return;
            }
            WorldsAction::Delete(i) => {
                let row = self.worlds.rows.get(i).map(|r| PathBuf::from(&r.path));
                let forgot = row.and_then(|dir| {
                    projects::forget(&home, &dir)
                        .err()
                        .map(|e| format!("Could not update the list: {e}"))
                });
                self.refresh_worlds();
                forgot
            }
        };
        self.worlds.status = failure;
    }

    // Guard a switch behind the confirmation dialog while the open world has
    // edits that are not on disk; a clean world switches straight away.
    fn request_world(&mut self, target: WorldTarget, world: &mut World) {
        // Nothing is open to be dirty on the start screen: the world it shows
        // is a preview the session never edited.
        if !self.dirty || self.start_mode {
            self.go_to_world(target, world);
            return;
        }
        let name = session_store::world_key(Path::new(&self.world_path));
        self.open_modal(
            &format!("'{name}' has unsaved changes. Save them before switching worlds?"),
            vec![
                modal::Button {
                    label: "Discard".to_string(),
                    danger: true,
                    action: modal::Action::Worlds(WorldsConfirm::Discard(target.clone())),
                },
                modal::Button {
                    label: "Cancel".to_string(),
                    danger: false,
                    action: modal::Action::Dismiss,
                },
                modal::Button {
                    label: "Save".to_string(),
                    danger: false,
                    action: modal::Action::Worlds(WorldsConfirm::Save(target)),
                },
            ],
        );
    }

    // Carry out a dialog button's Worlds decision.
    pub(in crate::editor::hook) fn apply_worlds_confirm(
        &mut self,
        confirm: WorldsConfirm,
        world: &mut World,
    ) {
        match confirm {
            WorldsConfirm::Delete(path) => self.delete_world(&path),
            WorldsConfirm::Save(target) => {
                self.save();
                // A failed save leaves the world dirty and nothing switches:
                // the edits the dialog was guarding are still only in memory.
                if !self.dirty {
                    self.go_to_world(target, world);
                }
            }
            WorldsConfirm::Discard(target) => self.go_to_world(target, world),
        }
    }

    pub(super) fn go_to_world(&mut self, target: WorldTarget, world: &mut World) {
        // Whatever the start screen was showing is being replaced, so its
        // attract camera stops, handing that world its own pose back in case a
        // failed compile leaves it standing.
        self.stop_cinematic(world);
        match target {
            WorldTarget::Open(path) => self.open_world(path),
            WorldTarget::Untitled => self.new_untitled_world(),
        }
    }

    // Start on an empty world that has no file yet. The session retargets as it
    // would onto any other world, so the top bar and the panels come straight
    // up on it; only the naming is deferred, to the first SAVE.
    fn new_untitled_world(&mut self) {
        self.retarget(
            crate::editor::unsaved_world_path(),
            EntryList::default(),
            Adopt::No,
        );
        self.untitled = true;
    }

    // Open an existing world file. A file that will not parse is reported on
    // the status line and nothing is retargeted, so the session keeps the world
    // it has.
    fn open_world(&mut self, path: String) {
        match worlds::files::read_entries(Path::new(&path), &self.content_root) {
            Ok(entries) => self.retarget(path, entries, Adopt::No),
            Err(e) => self.worlds.status = Some(e),
        }
    }

    // Ask what to call the untitled world the session is on. `rejected` carries
    // back why the last attempt was turned down, so the dialog reopens saying
    // so rather than dismissing the work.
    pub(in crate::editor::hook) fn prompt_world_name(&mut self, rejected: Option<String>) {
        let message = rejected.unwrap_or_else(|| "Name this world to save it.".to_string());
        self.open_prompt(
            &message,
            vec![
                modal::Button {
                    label: "Cancel".to_string(),
                    danger: false,
                    action: modal::Action::Dismiss,
                },
                modal::Button {
                    label: "Save".to_string(),
                    danger: false,
                    action: modal::Action::NameWorld,
                },
            ],
        );
    }

    // Take the name typed into the prompt: on a usable one the session moves
    // onto `<name>.jsonl` at the project root and saves there, and on a rejected one the
    // prompt comes back carrying the reason.
    pub(in crate::editor::hook) fn name_untitled_world(&mut self, typed: &str) {
        let existing: Vec<String> = self.worlds.rows.iter().map(|r| r.name.clone()).collect();
        let name = match worlds::files::validate_name(typed, &existing) {
            Ok(name) => name,
            Err(reason) => return self.prompt_world_name(Some(reason)),
        };
        let Some(dir) = crate::project::content_root() else {
            return self.prompt_world_name(Some("No project is open".to_string()));
        };
        // Claim the file before writing to it: the listing the name was checked
        // against is only as fresh as the last refresh, and `create` refuses a
        // path something already sits at rather than clobbering it.
        let path = match worlds::files::create(&dir, &name) {
            Ok(path) => path.to_string_lossy().into_owned(),
            Err(e) => return self.prompt_world_name(Some(format!("Create failed: {e}"))),
        };
        self.world_path_handle.set(path.as_str());
        self.world_path = path;
        self.untitled = false;
        self.declare_app(&name);
        self.save();
        self.refresh_worlds();
    }

    // Make the file the editor is starting an application, named `name`, unless
    // its entries already hold an AppConfig: the cook takes at most one.
    fn declare_app(&mut self, name: &str) {
        let app_config = RegisteredType::AppConfig.as_str();
        if self
            .entries
            .iter()
            .any(|e| entry_type_name(e) == Some(app_config))
        {
            return;
        }
        self.entries
            .push(serde_json::json!({"type": app_config, "args": {"name": name}}));
        self.entries.move_entry(self.entries.len() - 1, 0);
    }

    // Ask before removing a world file: it is the authored source, and nothing
    // else in the project holds a copy of it.
    fn confirm_delete_world(&mut self, i: usize) {
        let Some(row) = self.worlds.rows.get(i) else {
            return;
        };
        let (name, path) = (row.name.clone(), row.path.clone());
        self.open_modal(
            &format!("Delete the world '{name}'? Its file is removed from disk."),
            vec![
                modal::Button {
                    label: "Cancel".to_string(),
                    danger: false,
                    action: modal::Action::Dismiss,
                },
                modal::Button {
                    label: "Delete".to_string(),
                    danger: true,
                    action: modal::Action::Worlds(WorldsConfirm::Delete(path)),
                },
            ],
        );
    }

    // Remove a world file and forget the session state kept under its name.
    // Deleting the world the session has open is allowed: the running session
    // keeps its entries, and since nothing of it is on disk any more it reads
    // as unsaved, so a later SAVE writes the file back.
    pub(in crate::editor::hook) fn delete_world(&mut self, path: &str) {
        if let Err(e) = worlds::files::delete(Path::new(path)) {
            self.worlds.status = Some(format!("Delete failed: {e}"));
            return;
        }
        let key = session_store::world_key(Path::new(path));
        if let Some(store) = session_store::default_path()
            && let Err(e) = session_store::forget(&store, &key)
        {
            tracing::warn!("editor: could not clear the session entry for {key}: {e}");
        }
        // Where the selection lands once the row is gone.
        let was_at = self.worlds.rows.iter().position(|r| r.path == path);
        if !self.start_mode && path == self.world_path {
            self.saved = EntryList::default();
            self.dirty = !self.entries.is_empty();
        }
        self.refresh_worlds();
        if self.start_mode {
            self.reselect_after_delete(path, was_at);
        }
        self.notifier.success(&format!("Deleted world '{key}'"));
    }

    // Point the session at another world: SAVE's path, the entries and a fresh
    // history, the watcher, and per-world state. The next rebuild swaps it in.
    pub(in crate::editor::hook) fn retarget(
        &mut self,
        path: String,
        entries: EntryList,
        adopt: Adopt,
    ) {
        self.world_path_handle.set(path.as_str());
        self.bookmarks = session_store::default_path()
            .and_then(|store| {
                session_store::load(&store)
                    .worlds
                    .get(&session_store::world_key(Path::new(&path)))
                    .map(|w| w.bookmarks)
            })
            .unwrap_or_default();
        self.world_path = path;
        self.entries_from = None;
        self.history = History::default();
        self.baseline = entries.clone();
        self.saved = entries.clone();
        // The start screen's preview compiled these very entries and swapped
        // the result in, so opening adopts the world already showing instead of
        // building it a second time. Any other switch is showing some other
        // world, and a preview whose compile failed still owes one.
        let showing = adopt == Adopt::Showing && self.world_entries == entries;
        self.entries = entries;
        self.dirty = false;
        if !showing {
            self.world_shadows = None;
            self.require_rebuild();
        }

        // Everything below indexes, names, or was read out of the world that
        // is being left behind.
        self.assets.groups.clear();
        self.assets.unfolded.clear();
        self.assets.status = None;
        self.assets.stale = true;
        self.template_index = None;
        self.form.close();
        self.assets.row_menu = None;
        self.assets.picker_open = false;
        self.selection.clear();
        self.pick_last = None;
        self.marquee = None;
        self.gizmo_drag = None;
        self.shape.drag = None;
        self.shape.status = None;
        self.content.drag = None;
        self.create_menu = None;
        self.hidden_assets.clear();
        self.locked_assets.clear();
        self.isolate = None;
        self.behavior.reset_for_world();
        self.map.reset_for_world();
        self.variables.row = None;
        self.lighting.focus = None;
        self.lighting.status = None;
        if self.open[PanelKey::Story] {
            self.load_story();
        } else {
            self.story.reset();
        }
        self.shaders.reset_for_world();
        self.lighting.touched = false;
        self.planet.reset_for_world();
        self.planet_tool.put_down();

        // The panel has done its job; it stays a registered panel, so the View
        // row reopens it as a switcher. The session owns a world now, so the
        // start screen is over for good and the rest of the editor comes back.
        self.leave_start_screen();
        self.open[PanelKey::Worlds] = false;
        self.worlds.reset_view();
        self.untitled = false;
        self.refresh_worlds();
    }
}
