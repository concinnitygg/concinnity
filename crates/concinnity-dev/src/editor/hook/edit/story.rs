//! `EditorHook`: the Story panel's actions. The panel is a code text area over
//! the Markdown source file of the world's first `StoryImport` entry. Because
//! the cook reads story sources from disk, Apply (or the save shortcut)
//! VALIDATES the text with the real story parser and then writes the file (the
//! one editor action that persists outside SAVE -- an in-memory preview of a
//! file-backed source is impossible), then refreshes the live preview. The
//! hook keeps the source's editor and lends it to the panel's text area each
//! frame, which takes the keys and pointer while it holds focus.

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_engine::ecs::World;
use concinnity_host::store::atomic;
use std::path::Path;

use super::story_state::story_area;
use crate::editor::hook::{EditorHook, entry_type, short_status};
use crate::editor::notify;
use crate::editor::panels::registry::PanelKey;
use crate::editor::panels::story;
use crate::editor::panels::story_panel::{self, StoryAction, StoryBody, StoryView};
use crate::editor::text_area;
use crate::editor::ui::BuiltPanel;

impl EditorHook {
    // The `entries` index of the first StoryImport (the panel's subject).
    pub(super) fn story_import_index(&self) -> Option<usize> {
        self.entries
            .iter()
            .position(|e| entry_type(e) == Some(RegisteredType::StoryImport))
    }

    // The import's source path, if an import with a source exists.
    pub(super) fn story_source(&self) -> Option<&str> {
        let idx = self.story_import_index()?;
        self.entries[idx]
            .get("args")
            .and_then(|a| a.get("source"))
            .and_then(|s| s.as_str())
            .filter(|s| !s.is_empty())
    }

    // Report a failure: the start of `reason` on the status line, all of it in
    // a notification.
    fn story_failed(&mut self, what: &str, reason: &str) {
        self.story.status = Some(short_status(reason));
        self.notifier
            .error_with(&format!("{what}: {reason}"), notify::Action::OpenConsole);
    }

    // (Re)load the story from its source file: on panel open, after Create, on
    // a world switch, and never implicitly in between (in-progress edits are
    // not clobbered). A source that cannot be read leaves no file loaded, with
    // the reason on the status line.
    pub(in crate::editor::hook) fn load_story(&mut self) {
        self.story.reset();
        let Some(path) = self.story_source().map(String::from) else {
            return;
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                self.story.area = story_area(&text);
                self.story.path = path;
            }
            Err(e) => self.story_failed("Story not loaded", &format!("{path}: {e}")),
        }
    }

    // Whether the text area holds the keyboard: focused by a press and the
    // panel frontmost.
    pub(in crate::editor::hook) fn story_typing(&self) -> bool {
        self.open[PanelKey::Story]
            && self.story.focus
            && self.panel_order.last() == Some(&PanelKey::Story)
    }

    pub(in crate::editor::hook) fn story_view(&self) -> StoryView<'_> {
        let body = if self.story_import_index().is_none() {
            StoryBody::Create
        } else if self.story.path.is_empty() {
            StoryBody::NotLoaded
        } else {
            StoryBody::Text
        };
        let hint = match (body, self.story_source()) {
            (StoryBody::NotLoaded, Some(_)) => Some("No story loaded; reopen the panel to load it"),
            (StoryBody::NotLoaded, None) => {
                Some("The StoryImport has no source; set one, then reopen the panel")
            }
            _ => None,
        };
        StoryView {
            focus: self.story_typing(),
            dirty: body == StoryBody::Text && self.story.area.is_dirty(),
            path: &self.story.path,
            status: self.story.status.as_deref().or(hint),
            markers: &self.story.markers,
            body,
        }
    }

    // Take in a press that focused the text area, or left it: its focus
    // differs from what was last shown.
    pub(in crate::editor::hook) fn observe_story(&mut self, world: &World, built: &BuiltPanel) {
        let focused = text_area::focused(world, built, story_panel::AREA_SLOT);
        if focused != self.story_view().focus {
            self.story.focus = focused;
        }
    }

    pub(in crate::editor::hook) fn apply_story_action(&mut self, action: StoryAction) {
        match action {
            StoryAction::Create => self.create_story(),
            StoryAction::Apply => self.apply_story(),
        }
    }

    // Validate the story and, if it parses, write its source and refresh the
    // preview. The cook reads stories from disk, so this saves at once. Only
    // the file the text was loaded from is written.
    pub(in crate::editor::hook) fn apply_story(&mut self) {
        let Some(path) = self.story_source().map(String::from) else {
            return;
        };
        if path != self.story.path {
            self.notifier.error_with(
                &format!(
                    "Story not applied: {path} is not loaded; reopening the panel loads it \
                     and discards the current edits"
                ),
                notify::Action::OpenConsole,
            );
            return;
        }
        self.story.status = None;
        self.story.markers.clear();
        let content = self.story.area.text();
        if let Err(e) = concinnity_cook::build_only::validate_story_source(&content) {
            self.story_failed("Story rejected", &e);
            if let Some(marker) = story::error_marker(&e) {
                self.story.area.go_to(marker.line, 0);
                self.story.markers.push(marker);
            }
            return;
        }
        if let Err(e) = atomic::replace_durable(Path::new(&path), content.as_bytes()) {
            self.story_failed("Story write failed", &format!("{path}: {e}"));
            return;
        }
        self.notifier.success(&format!("Applied story {path}"));
        self.story.area.mark_saved();
        // The cook reads the story from disk, so nothing in the entry list
        // describes what changed: only a rebuild picks the new source up.
        self.require_rebuild();
    }

    // Write the starter story to a fresh file and add its StoryImport entry,
    // then load it for editing. The entry addition is a normal world edit
    // (dirty + live preview); the file itself is created immediately.
    pub(in crate::editor::hook) fn create_story(&mut self) {
        if self.story_import_index().is_some() {
            return;
        }
        let path = free_story_path();
        if let Err(e) = std::fs::write(&path, story::STARTER_STORY) {
            self.story_failed("Story not created", &format!("{path}: {e}"));
            return;
        }
        let name = self.unique_name("story");
        self.entries.push(serde_json::json!({
            "type": "StoryImport", "args": { "$id": name, "source": path },
        }));
        self.mark_changed();
        self.load_story();
        self.story.focus = true;
    }
}

// The first unused `story.md` / `story_<n>.md` name in the project root (the
// directory story sources resolve against).
fn free_story_path() -> String {
    if !Path::new("story.md").exists() {
        return "story.md".to_string();
    }
    let mut i = 1;
    loop {
        let candidate = format!("story_{i}.md");
        if !Path::new(&candidate).exists() {
            return candidate;
        }
        i += 1;
    }
}
