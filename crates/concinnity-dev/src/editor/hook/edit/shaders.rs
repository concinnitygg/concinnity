//! `EditorHook`: the Shaders panel's actions. The panel lists every Shader the
//! working entries declare, then every distance field their `SdfVolumes` read; a
//! heading or its menu's Edit opens the Shader's form and "+ New Shader" an
//! empty one (`shader_form.rs`, or `sdf_form.rs` for a field kind), a file row
//! opens the source panel on that file (`shader_source.rs`), a Materials row
//! selects the Materials naming the Shader, a heading's Duplicate copies it
//! with its files, a volume row opens that volume's form, and the rest (a
//! delete, adding or removing a vertex file) are edits in `shader_edits.rs`
//! and `sdf_edits.rs`.

use concinnity_engine::ecs::World;
use std::path::Path;

use super::shaders_state::RowsKey;
use crate::editor::asset_handle::AssetHandle;
use crate::editor::entry_list::Origin;
use crate::editor::hook::{EditorHook, FormTarget};
use crate::editor::panels::registry::PanelKey;
use crate::editor::panels::sdf;
use crate::editor::panels::sdf::field_list::{FieldDecl, SDF_VOLUME};
use crate::editor::panels::shader;
use crate::editor::panels::shader::list::{MenuItem, Row, RowKind, ShaderDecl};
use crate::editor::panels::shader::list_panel::{ShadersAction, ShadersView};
use crate::editor::panels::shader::source::SourceKey;
use crate::hot_reload::ReloadReports;

impl EditorHook {
    // A clone of the board the hot-reload driver publishes each subject's
    // latest outcome to (see `run_editor`).
    pub(crate) fn reload_reports(&self) -> ReloadReports {
        self.shaders.reports.clone()
    }

    // Every Shader the working entries declare, each file resolved under the
    // root of the file declaring it.
    pub(in crate::editor::hook) fn declared_shaders(&mut self) -> Vec<ShaderDecl> {
        let origin = Origin {
            world: Path::new(self.entries_from.as_deref().unwrap_or(&self.world_path)),
            root: &self.content_root,
        };
        let entries = &self.entries;
        let state = &mut self.shaders;
        shader::list::declared(entries, |i, declared| {
            let root = state.root_for(entries, entries.included_from(i), origin);
            shader::source::resolve_path(declared, Some(&root))
        })
    }

    // Every distance field the working entries' SdfVolumes read, each file
    // resolved under the root of the file declaring it.
    pub(in crate::editor::hook) fn declared_fields(&mut self) -> Vec<FieldDecl> {
        let origin = Origin {
            world: Path::new(self.entries_from.as_deref().unwrap_or(&self.world_path)),
            root: &self.content_root,
        };
        let entries = &self.entries;
        let state = &mut self.shaders;
        sdf::field_list::declared_fields(entries, |i, declared| {
            let root = state.root_for(entries, entries.included_from(i), origin);
            shader::source::resolve_path(declared, Some(&root))
        })
    }

    // A field path the world file declares, on disk.
    pub(in crate::editor::hook) fn resolved_field(&mut self, declared: &str) -> String {
        let origin = Origin {
            world: Path::new(self.entries_from.as_deref().unwrap_or(&self.world_path)),
            root: &self.content_root,
        };
        let root = self.shaders.root_for(&self.entries, None, origin);
        shader::source::resolve_path(declared, Some(&root))
    }

    // The list's rows, rebuilt only when the declared Shaders or fields, the
    // board, or the open file changed since they were last built: a row's
    // status compares paths on disk, which is no work for every frame.
    pub(in crate::editor::hook) fn shader_rows(&mut self) -> &[Row] {
        let key = RowsKey {
            shaders: self.declared_shaders(),
            fields: self.declared_fields(),
            seq: self.shaders.reports.seq(),
            open: self.shaders.source.as_ref().map(|s| s.key.clone()),
        };
        let state = &mut self.shaders;
        if state.rows_key.as_ref() != Some(&key) {
            // A row stands for a Shader or field by its place among them, so an
            // open menu could act on another one once they change.
            let renumbered = state
                .rows_key
                .as_ref()
                .is_some_and(|k| k.shaders != key.shaders || k.fields != key.fields);
            if renumbered {
                state.menu = None;
            }
            state.rows = shader::list::rows(
                &key.shaders,
                &key.fields,
                &state.reports.snapshot(),
                key.open.as_ref(),
            );
            state.rows_key = Some(key);
            state.rows_rev += 1;
        }
        &state.rows
    }

    pub(in crate::editor::hook) fn make_shaders_view(&self) -> ShadersView<'_> {
        let rows = &self.shaders.rows;
        let menu = self.shaders.menu.as_ref();
        ShadersView {
            rows,
            rows_rev: self.shaders.rows_rev,
            menu: menu.and_then(|kind| rows.iter().position(|r| &r.kind == kind)),
        }
    }

    // A press off the open context menu, or Escape, closed it.
    pub(in crate::editor::hook) fn observe_shaders(&mut self, world: &World) {
        if self.shaders.menu.is_some()
            && !shader::list_panel::menu_open(world)
            && !self.pick_pending(world, shader::list_panel::MENU_PICK)
        {
            self.shaders.menu = None;
        }
    }

    // Act on what the user asked of the list.
    pub(in crate::editor::hook) fn apply_shaders_action(
        &mut self,
        action: ShadersAction,
        world: &World,
    ) {
        let rows = self.shader_rows().to_vec();
        let i = match action {
            ShadersAction::Row(i) => i,
            ShadersAction::Context(i) => {
                self.shaders.menu = rows
                    .get(i)
                    .filter(|r| !r.menu().is_empty())
                    .map(|r| r.kind.clone());
                return;
            }
            ShadersAction::Menu(k) => {
                if let Some(kind) = self.shaders.menu.take() {
                    let item = rows
                        .iter()
                        .find(|r| r.kind == kind)
                        .and_then(|r| r.menu().get(k).copied());
                    if let Some(item) = item {
                        self.apply_menu_item(item, kind);
                    }
                }
                return;
            }
        };
        match rows.get(i).filter(|r| r.clickable()).map(|r| &r.kind) {
            Some(RowKind::File(key)) => self.open_shader_file(key.clone()),
            Some(&RowKind::Materials(shader)) => self.select_shader_materials(shader),
            Some(&RowKind::AddVertex(shader)) => self.add_vertex_file(shader),
            Some(RowKind::New) => self.open_new_form(world),
            Some(&RowKind::Header(shader)) => self.open_shader_form(Some(shader)),
            Some(&RowKind::Field(field)) => self.open_field(field),
            Some(RowKind::FieldVolume(name)) => self.open_volume_form(&name.clone()),
            Some(RowKind::Note | RowKind::Section) | None => {}
        }
    }

    fn apply_menu_item(&mut self, item: MenuItem, kind: RowKind) {
        match (item, kind) {
            (MenuItem::Edit, RowKind::Header(i)) => self.open_shader_form(Some(i)),
            (MenuItem::Duplicate, RowKind::Header(i)) => self.duplicate_shader(i),
            (MenuItem::Delete, RowKind::Header(i)) => self.confirm_delete_shader(i),
            (MenuItem::RemoveVertex, RowKind::File(SourceKey::Shader { name, .. })) => {
                self.remove_vertex_file(&name);
            }
            (MenuItem::Open, RowKind::Field(i)) => self.open_field(i),
            (MenuItem::SelectVolumes, RowKind::Field(i)) => self.select_field_volumes(i),
            (MenuItem::Delete, RowKind::Field(i)) => self.confirm_delete_field(i),
            _ => {}
        }
    }

    // "+ New Shader": the Shader form, or at the Shader limit the form for a
    // volume with a new field, the one kind still open.
    fn open_new_form(&mut self, world: &World) {
        let shaders = shader::list::shader_count(&self.entries);
        if shader::list::can_add_shader(shaders) {
            self.open_shader_form(None);
            return;
        }
        self.open_form(SDF_VOLUME.to_string(), FormTarget::New);
        self.form.host = PanelKey::Shaders;
        self.place_form_at_view(world);
    }

    // Open field `i`'s file in the source panel.
    fn open_field(&mut self, i: usize) {
        if let Some(field) = self.declared_fields().into_iter().nth(i) {
            self.open_shader_file(SourceKey::Field { path: field.path });
        }
    }

    // Open the form of the volume named `name`. It shows while this panel
    // does.
    fn open_volume_form(&mut self, name: &str) {
        let found = concinnity_cook::authoring::world::find_entry(&self.entries, name);
        let Some(key) = found.and_then(|idx| self.entries.key_at(idx)) else {
            return;
        };
        self.open_form(SDF_VOLUME.to_string(), FormTarget::Entry(key));
        self.form.host = PanelKey::Shaders;
    }

    // Select the volumes reading field `i`.
    fn select_field_volumes(&mut self, i: usize) {
        let Some(field) = self.declared_fields().into_iter().nth(i) else {
            return;
        };
        let positions = field
            .names()
            .into_iter()
            .filter_map(|n| concinnity_cook::authoring::world::find_entry(&self.entries, n))
            .collect();
        let handles = self.entry_handles(positions);
        if handles.is_empty() {
            return;
        }
        self.selection.set(handles);
        self.follow_active();
    }

    // Open the Shader form on declared Shader `i`, or empty for a new one. It
    // shows while this panel does.
    fn open_shader_form(&mut self, i: Option<usize>) {
        let target = match i {
            None => FormTarget::New,
            Some(i) => {
                let Some(shader) = self.declared_shaders().into_iter().nth(i) else {
                    return;
                };
                let found =
                    concinnity_cook::authoring::world::find_entry(&self.entries, &shader.name);
                let Some(key) = found.and_then(|idx| self.entries.key_at(idx)) else {
                    return;
                };
                FormTarget::Entry(key)
            }
        };
        self.open_form("Shader".to_string(), target);
        self.form.host = PanelKey::Shaders;
    }

    // Duplicate declared Shader `i` with its files, as Ctrl+D would.
    fn duplicate_shader(&mut self, i: usize) {
        let Some(shader) = self.declared_shaders().into_iter().nth(i) else {
            return;
        };
        let found = concinnity_cook::authoring::world::find_entry(&self.entries, &shader.name);
        if let Some(key) = found.and_then(|idx| self.entries.key_at(idx)) {
            self.duplicate(vec![AssetHandle::Entry(key)]);
        }
    }

    // Select the Materials naming declared Shader `i`.
    fn select_shader_materials(&mut self, i: usize) {
        let Some(shader) = self.declared_shaders().into_iter().nth(i) else {
            return;
        };
        let positions = shader.materials.iter().map(|&(m, _)| m).collect();
        let handles = self.entry_handles(positions);
        if handles.is_empty() {
            return;
        }
        self.selection.set(handles);
        self.follow_active();
    }
}
