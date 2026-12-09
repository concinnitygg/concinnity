//! The Worlds panel's widgets: a `+` that starts an untitled world, a status
//! line, the listing's caption, and the worlds as a list with a context menu.
//! One build serves both presentations; each frame brings its surface, title
//! bar, padding, and text scale in line with the presentation that is up.
//!
//! The same widgets are the recent-projects screen the editor app opens on: the
//! rows are projects, `+` reads "Create app" beside an "Open folder" button
//! that only that screen shows, and the row menu removes a project from the
//! list instead of deleting a world.

use concinnity_engine::components::{
    Binding, Button, LayoutSize, List, Menu, Sprite, TextAlign, TextLabel, UiEvent, UiItem,
    UiState, UiValue,
};
use concinnity_engine::ecs::World;

use super::geometry::{Layout, Mode};
use super::{WorldRow, WorldsAction};
use crate::editor::panels::registry::PanelKey;
use crate::editor::theme;
use crate::editor::ui::build::{emit, fill, fixed};
use crate::editor::ui::{BuiltPanel, PanelSpec, UiBuilder, state};

const NEW_SIDE: f32 = 28.0;
// The `+` button's width on the recent-projects screen, where it reads
// "Create app".
const CREATE_APP_W: f32 = 110.0;
const CREATE_APP: &str = "Create app";
// The recent-projects screen's button for an existing project.
const OPEN_FOLDER_W: f32 = 110.0;
const OPEN_FOLDER: &str = "Open folder";
const HEADER_LABEL: [f32; 3] = [0.70, 0.74, 0.84];
const STATUS_COLOR: [f32; 3] = [0.95, 0.55, 0.55];
// Delete carries its warning in the text, not in a filled red button.
const DELETE_LABEL: [f32; 3] = [0.95, 0.60, 0.58];

// The state the panel shows, and the events its controls send.
const ROWS: &str = "editor.worlds.rows";
const SHOWN: [&str; 2] = ["editor.worlds.shown.hi", "editor.worlds.shown.lo"];
const STATUS: &str = "editor.worlds.status";
const HEADING: &str = "editor.worlds.heading";
const NEW: &str = "editor.worlds.new";
const OPEN_FOLDER_EVENT: &str = "editor.worlds.open_folder";
pub(crate) const ROW: &str = "editor.worlds.row";
pub(crate) const CONTEXT: &str = "editor.worlds.context";
pub(crate) const MENU_OPEN: &str = "editor.worlds.menu_open";
const MENU_ITEMS: &str = "editor.worlds.menu_items";
pub(crate) const MENU_PICK: &str = "editor.worlds.menu_pick";

// The panel's slots.
const STATUS_SLOT: usize = 0;
const HEADING_SLOT: usize = 1;
const LIST_SLOT: usize = 2;
const NEW_SLOT: usize = 3;
const HEADER_SLOT: usize = 4;
const OPEN_FOLDER_SLOT: usize = 5;
// The header row's children: the gap, the Open folder button, then the `+`.
const OPEN_FOLDER_CHILD: usize = 1;
const NEW_CHILD: usize = 2;
// The body's children: first the spacer that clears the window's chrome, and
// third the status row.
const SPACER_CHILD: usize = 0;
const STATUS_CHILD: usize = 2;

// What a row's menu offers, by presentation. The switcher opens on the row
// click itself, so there Open would say twice what a click already does. A
// project is only ever taken off the list, never deleted.
fn menu_items(mode: Mode, projects: bool) -> &'static [MenuItem] {
    match (mode, projects) {
        (_, true) => &[MenuItem::Open, MenuItem::Remove],
        (Mode::Start, false) => &[MenuItem::Open, MenuItem::Delete],
        (Mode::Session, false) => &[MenuItem::Delete],
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MenuItem {
    Open,
    Delete,
    Remove,
}

impl MenuItem {
    fn caption(self) -> &'static str {
        match self {
            Self::Open => "Open",
            Self::Delete => "Delete",
            Self::Remove => "Remove from list",
        }
    }
}

// The action a Worlds event asks for, if `event` is one. A row click opens it
// in the switcher; the start screen previews it, and opens it only once it is
// the world showing behind the panel. A menu pick acts on `menu_row`, and
// Remove asks for the same row action as Delete, which the recent-projects
// screen takes as taking the project off its list.
pub(crate) fn action(
    event: &UiEvent,
    mode: Mode,
    projects: bool,
    previewing: Option<usize>,
    menu_row: Option<usize>,
) -> Option<WorldsAction> {
    if event.name == NEW {
        return Some(WorldsAction::New);
    }
    if event.name == OPEN_FOLDER_EVENT {
        return projects.then_some(WorldsAction::OpenFolder);
    }
    let i = match event.value {
        Some(UiValue::Int(i)) => usize::try_from(i).ok()?,
        _ => return None,
    };
    Some(match event.name.as_str() {
        ROW => match mode {
            Mode::Start if previewing != Some(i) => WorldsAction::Select(i),
            _ => WorldsAction::Open(i),
        },
        CONTEXT => WorldsAction::OpenMenu(i),
        MENU_PICK => {
            let row = menu_row?;
            match menu_items(mode, projects).get(i)? {
                MenuItem::Open => WorldsAction::Open(row),
                MenuItem::Delete | MenuItem::Remove => WorldsAction::Delete(row),
            }
        }
        _ => return None,
    })
}

pub(crate) fn build(ui: &mut UiBuilder<'_>) -> Option<BuiltPanel> {
    let spacer = ui.sprite(Sprite {
        tint: [0.0; 4],
        ..Default::default()
    })?;
    let gap = ui.sprite(Sprite {
        tint: [0.0; 4],
        ..Default::default()
    })?;
    let new = ui.button_with(
        Button {
            label: "+".to_string(),
            action: Some(emit(NEW, None)),
            ..Default::default()
        },
        [NEW_SIDE, NEW_SIDE],
    )?;
    let new_id = new.item?.id();
    let open_folder = ui.button_with(
        Button {
            label: OPEN_FOLDER.to_string(),
            action: Some(emit(OPEN_FOLDER_EVENT, None)),
            visible: false,
            ..Default::default()
        },
        [0.0, NEW_SIDE],
    )?;
    let open_folder_id = open_folder.item?.id();
    let header = ui.row(vec![fill(gap), open_folder, new], NEW_SIDE + 4.0)?;
    let header_id = header.item?.id();
    let status = ui.bound_label(STATUS, STATUS_COLOR, TextAlign::Left)?;
    let status_id = status.item?.id();
    let status = ui.row(vec![status], 26.0)?;
    let heading = ui.bound_label(HEADING, HEADER_LABEL, TextAlign::Left)?;
    let heading_id = heading.item?.id();
    let heading = ui.row(vec![heading], 24.0)?;
    let list = ui.list(List {
        items: ROWS.to_string(),
        row_height: 26.0,
        on_select: ROW.to_string(),
        on_context: CONTEXT.to_string(),
        ..Default::default()
    })?;
    let list_id = list.item?.id();
    ui.menu(Menu {
        open: Some(Binding::State(MENU_OPEN.to_string())),
        items: MENU_ITEMS.to_string(),
        on_pick: MENU_PICK.to_string(),
        at_cursor: true,
        ..Default::default()
    })?;
    let layout = Layout::new(Mode::Session, [0.0; 2], 0.0);
    let spec = PanelSpec {
        key: PanelKey::Worlds,
        title: "Worlds",
        title_state: None,
        size: layout.size(),
        min_size: None,
    };
    let body = vec![fixed(spacer, [0.0, 0.0]), header, status, heading, list];
    let mut panel = ui.panel(&spec, body)?;
    panel.slots = vec![
        status_id,
        heading_id,
        list_id,
        new_id,
        header_id,
        open_folder_id,
    ];
    Some(panel)
}

// The listing as list items: the start screen marks its selection, the
// switcher the world the session has open.
pub(crate) fn rows(rows: &[WorldRow], mode: Mode, selected: Option<usize>) -> Vec<UiItem> {
    rows.iter()
        .enumerate()
        .map(|(i, row)| UiItem {
            selected: match mode {
                Mode::Start => selected == Some(i),
                Mode::Session => row.open,
            },
            ..UiItem::new(&row.name)
        })
        .collect()
}

// What the panel shows this frame.
pub(crate) struct WorldsView<'a> {
    // Bumped whenever the items change.
    pub rows_rev: u64,
    pub rows: &'a [UiItem],
    pub layout: Layout,
    // Why the last preview or open failed, if it did.
    pub status: Option<&'a str>,
    // The row whose menu is open.
    pub menu: Option<usize>,
    // Whether the rows are recent projects rather than worlds.
    pub projects: bool,
}

pub(crate) fn sync(view: &WorldsView<'_>, world: &mut World, built: &BuiltPanel) {
    let mode = view.layout.mode;
    if !state::is_shown(world, SHOWN, view.rows_rev) {
        let items = view.rows.to_vec();
        let heading = match (items.is_empty(), mode, view.projects) {
            (true, _, true) => "No recent projects".to_string(),
            (false, _, true) => format!("Recent projects ({})", items.len()),
            (true, Mode::Start, false) => "No worlds yet".to_string(),
            (true, Mode::Session, false) => "No worlds yet - press + to start one".to_string(),
            (false, _, false) => format!("Worlds ({})", items.len()),
        };
        state::with_state(world, |s| {
            s.set_list(ROWS, items);
            s.set(HEADING, UiValue::Text(heading));
            state::mark_shown(s, SHOWN, view.rows_rev);
        });
    }
    state::set_text(world, STATUS, format_args!("{}", view.status.unwrap_or("")));
    let menu = view
        .menu
        .map_or(&[][..], |_| menu_items(mode, view.projects));
    state::with_state(world, |s| {
        let listed = s.list(MENU_ITEMS);
        let same = listed.len() == menu.len()
            && listed.iter().zip(menu).all(|(a, b)| a.text == b.caption());
        if !same {
            let items = menu.iter().map(|m| UiItem {
                color: (*m == MenuItem::Delete).then_some(DELETE_LABEL),
                ..UiItem::new(m.caption())
            });
            s.set_list(MENU_ITEMS, items.collect());
        }
        s.set(MENU_OPEN, UiValue::Bool(!menu.is_empty()));
    });
    let has_status = view.status.is_some_and(|s| !s.is_empty());
    present(&view.layout, has_status, world, built);
    present_new(view.projects, world, built);
}

// The `+` button, or "Create app" beside "Open folder" on the recent-projects
// screen.
fn present_new(projects: bool, world: &mut World, built: &BuiltPanel) {
    let (label, width) = if projects {
        (CREATE_APP, CREATE_APP_W)
    } else {
        ("+", NEW_SIDE)
    };
    let slot = |i: usize| built.slots.get(i).copied();
    if let Some(b) = slot(NEW_SLOT).and_then(|id| world.get_mut_by_id::<Button>(id)) {
        if b.label != label {
            b.label = label.to_string();
        }
        state::set_if_changed(&mut b.width, width);
    }
    let open_width = if projects { OPEN_FOLDER_W } else { 0.0 };
    if let Some(b) = slot(OPEN_FOLDER_SLOT).and_then(|id| world.get_mut_by_id::<Button>(id)) {
        state::set_if_changed(&mut b.visible, projects);
        state::set_if_changed(&mut b.width, open_width);
    }
    if let Some(row) = slot(HEADER_SLOT)
        .and_then(|id| world.get_mut_by_id::<concinnity_engine::components::Layout>(id))
    {
        if let Some(child) = row.children.get_mut(NEW_CHILD) {
            state::set_if_changed(&mut child.width, LayoutSize::Fixed(width));
        }
        if let Some(child) = row.children.get_mut(OPEN_FOLDER_CHILD) {
            state::set_if_changed(&mut child.width, LayoutSize::Fixed(open_width));
        }
    }
}

// Bring the panel's chrome in line with the presentation `layout` is in. The
// status row takes its full height only while there is a status to show, so a
// message is never clipped and no gap stands empty.
fn present(layout: &Layout, has_status: bool, world: &mut World, built: &BuiltPanel) {
    let m = *layout.metrics();
    let slot = |i: usize| built.slots.get(i).copied();
    if let Some(root) = world.get_mut_by_id::<concinnity_engine::components::Layout>(built.root) {
        state::set_if_changed(&mut root.movable, !m.docked);
    }
    if let Some(bar) = world.get_mut_by_id::<concinnity_engine::components::Layout>(built.bar) {
        state::set_if_changed(&mut bar.visible, m.has_title_bar());
    }
    if let Some(surface) = world.get_mut_by_id::<Sprite>(built.surface) {
        state::set_if_changed(&mut surface.tint, m.panel_tint);
        let radius = if m.docked { 0.0 } else { theme::PANEL_RADIUS };
        state::set_if_changed(&mut surface.corner_radius, radius);
        let border = if m.docked {
            0.0
        } else {
            theme::PANEL_BORDER_WIDTH
        };
        state::set_if_changed(&mut surface.border_width, border);
    }
    if let Some(body) = world.get_mut_by_id::<concinnity_engine::components::Layout>(built.body) {
        state::set_if_changed(&mut body.padding, m.pad);
        if let Some(spacer) = body.children.get_mut(SPACER_CHILD) {
            state::set_if_changed(
                &mut spacer.height,
                LayoutSize::Fixed(layout.content_offset()),
            );
        }
        if let Some(status) = body.children.get_mut(STATUS_CHILD) {
            let h = if has_status { m.status_h } else { 0.0 };
            state::set_if_changed(&mut status.height, LayoutSize::Fixed(h));
        }
    }
    if let Some(list) = slot(LIST_SLOT).and_then(|id| world.get_mut_by_id::<List>(id)) {
        state::set_if_changed(&mut list.row_height, m.row_h);
        state::set_if_changed(&mut list.style.scale, m.text_scale);
    }
    for label in [STATUS_SLOT, HEADING_SLOT] {
        if let Some(l) = slot(label).and_then(|id| world.get_mut_by_id::<TextLabel>(id)) {
            state::set_if_changed(&mut l.scale, m.text_scale);
            state::set_if_changed(&mut l.wrap_width, m.width - 2.0 * m.pad);
            let lines = if label == STATUS_SLOT {
                m.status_lines
            } else {
                1
            };
            state::set_if_changed(&mut l.max_lines, lines);
        }
    }
    for button in [NEW_SLOT, OPEN_FOLDER_SLOT] {
        if let Some(b) = slot(button).and_then(|id| world.get_mut_by_id::<Button>(id)) {
            state::set_if_changed(&mut b.style.scale, m.text_scale);
        }
    }
}

// Whether the row menu the hook keeps open is still open: a press off it, or
// Escape, closes it.
pub(crate) fn menu_open(world: &World) -> bool {
    world
        .resource::<UiState>()
        .is_some_and(|s| s.get(MENU_OPEN) == Some(&UiValue::Bool(true)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::components::Layout as UiLayout;
    use concinnity_engine::ecs::asset_id::AssetId;

    fn built(world: &mut World) -> BuiltPanel {
        let mut ui = UiBuilder::new(world, AssetId(9), None);
        build(&mut ui).unwrap()
    }

    fn event(name: &str, i: i32) -> UiEvent {
        UiEvent {
            name: name.into(),
            element: None,
            value: Some(UiValue::Int(i)),
        }
    }

    fn worlds(n: usize) -> Vec<WorldRow> {
        (0..n)
            .map(|i| WorldRow {
                name: format!("world{i}"),
                path: format!("/p/world{i}.jsonl"),
                open: i == 0,
            })
            .collect()
    }

    // The switcher opens on the click; the start screen previews on it and
    // opens only once that row is the one showing.
    #[test]
    fn a_row_click_opens_or_previews_by_presentation() {
        let row = event(ROW, 2);
        assert_eq!(
            action(&row, Mode::Session, false, None, None),
            Some(WorldsAction::Open(2))
        );
        assert_eq!(
            action(&row, Mode::Start, false, None, None),
            Some(WorldsAction::Select(2))
        );
        assert_eq!(
            action(&row, Mode::Start, false, Some(2), None),
            Some(WorldsAction::Open(2))
        );
        assert_eq!(
            action(&event(CONTEXT, 1), Mode::Session, false, None, None),
            Some(WorldsAction::OpenMenu(1))
        );
    }

    // The switcher's menu offers Delete alone; the start screen's offers Open
    // first.
    #[test]
    fn the_menu_acts_on_its_row() {
        let pick = |mode, k| action(&event(MENU_PICK, k), mode, false, None, Some(3));
        assert_eq!(pick(Mode::Session, 0), Some(WorldsAction::Delete(3)));
        assert_eq!(pick(Mode::Session, 1), None);
        assert_eq!(pick(Mode::Start, 0), Some(WorldsAction::Open(3)));
        assert_eq!(pick(Mode::Start, 1), Some(WorldsAction::Delete(3)));
        assert_eq!(
            action(&event(MENU_PICK, 0), Mode::Start, false, None, None),
            None
        );
        // The recent-projects screen offers Open, then Remove, which asks for
        // the row action the screen takes as removing it from the list.
        let project = |k| action(&event(MENU_PICK, k), Mode::Start, true, None, Some(3));
        assert_eq!(project(0), Some(WorldsAction::Open(3)));
        assert_eq!(project(1), Some(WorldsAction::Delete(3)));
        // Open folder asks for its action on that screen only.
        let open_folder = UiEvent {
            name: OPEN_FOLDER_EVENT.into(),
            element: None,
            value: None,
        };
        assert_eq!(
            action(&open_folder, Mode::Start, true, None, None),
            Some(WorldsAction::OpenFolder)
        );
        assert_eq!(action(&open_folder, Mode::Start, false, None, None), None);
    }

    #[test]
    fn rows_mark_the_selection_or_the_open_world() {
        let start = rows(&worlds(3), Mode::Start, Some(2));
        assert!(start[2].selected && !start[0].selected);
        let session = rows(&worlds(3), Mode::Session, Some(2));
        assert!(session[0].selected && !session[2].selected);
    }

    // The start screen's sidebar has no title bar, stays put, washes over the
    // preview, and drops its content below the window's chrome; the switcher
    // has all of its chrome back.
    #[test]
    fn each_presentation_shapes_the_chrome() {
        let mut world = World::new();
        let panel = built(&mut world);
        let items = rows(&worlds(2), Mode::Start, None);
        let start = Layout::new(Mode::Start, [1280.0, 720.0], 28.0);
        let view = WorldsView {
            rows_rev: 1,
            rows: &items,
            layout: start,
            status: None,
            menu: None,
            projects: false,
        };
        sync(&view, &mut world, &panel);
        let bar = world.get_by_id::<UiLayout>(panel.bar).unwrap();
        assert!(!bar.visible);
        assert!(!world.get_by_id::<UiLayout>(panel.root).unwrap().movable);
        let body = world.get_by_id::<UiLayout>(panel.body).unwrap();
        assert_eq!(body.children[SPACER_CHILD].height, LayoutSize::Fixed(28.0));
        let list = world.get_by_id::<List>(panel.slots[LIST_SLOT]).unwrap();
        assert_eq!(list.row_height, 34.0);
        let s = world.resource::<UiState>().unwrap();
        assert_eq!(s.get(HEADING), Some(&UiValue::Text("Worlds (2)".into())));
        let open_folder = world
            .get_by_id::<Button>(panel.slots[OPEN_FOLDER_SLOT])
            .unwrap();
        assert!(
            !open_folder.visible,
            "a project's worlds offer no Open folder"
        );

        let session = WorldsView {
            layout: Layout::new(Mode::Session, [1280.0, 720.0], 28.0),
            menu: Some(0),
            ..view
        };
        sync(&session, &mut world, &panel);
        assert!(world.get_by_id::<UiLayout>(panel.bar).unwrap().visible);
        assert!(world.get_by_id::<UiLayout>(panel.root).unwrap().movable);
        let body = world.get_by_id::<UiLayout>(panel.body).unwrap();
        assert_eq!(body.children[SPACER_CHILD].height, LayoutSize::Fixed(0.0));
        let s = world.resource::<UiState>().unwrap();
        assert_eq!(s.list(MENU_ITEMS)[0].text, "Delete");
        assert!(menu_open(&world));
    }

    // The recent-projects screen names its rows projects, says so when there
    // are none, and widens `+` into "Create app".
    #[test]
    fn the_projects_screen_reads_as_projects() {
        let mut world = World::new();
        let panel = built(&mut world);
        let view = WorldsView {
            rows_rev: 1,
            rows: &[],
            layout: Layout::new(Mode::Start, [1280.0, 720.0], 28.0),
            status: None,
            menu: None,
            projects: true,
        };
        sync(&view, &mut world, &panel);
        let s = world.resource::<UiState>().unwrap();
        assert_eq!(
            s.get(HEADING),
            Some(&UiValue::Text("No recent projects".into()))
        );
        let new = world.get_by_id::<Button>(panel.slots[NEW_SLOT]).unwrap();
        assert_eq!(new.label, CREATE_APP);
        let header = world
            .get_by_id::<UiLayout>(panel.slots[HEADER_SLOT])
            .unwrap();
        assert_eq!(
            header.children[NEW_CHILD].width,
            LayoutSize::Fixed(CREATE_APP_W)
        );
        assert_eq!(
            header.children[OPEN_FOLDER_CHILD].width,
            LayoutSize::Fixed(OPEN_FOLDER_W)
        );
        let open_folder = world
            .get_by_id::<Button>(panel.slots[OPEN_FOLDER_SLOT])
            .unwrap();
        assert!(open_folder.visible);
        assert_eq!(open_folder.label, OPEN_FOLDER);

        let items = rows(&worlds(2), Mode::Start, None);
        let listed = WorldsView {
            rows_rev: 2,
            rows: &items,
            menu: Some(0),
            ..view
        };
        sync(&listed, &mut world, &panel);
        let s = world.resource::<UiState>().unwrap();
        assert_eq!(
            s.get(HEADING),
            Some(&UiValue::Text("Recent projects (2)".into()))
        );
        assert_eq!(s.list(MENU_ITEMS)[1].text, "Remove from list");

        // The status row is folded away until there is a status, then tall
        // enough for every line the label may draw.
        let status_h = |world: &World| {
            world.get_by_id::<UiLayout>(panel.body).unwrap().children[STATUS_CHILD].height
        };
        assert_eq!(status_h(&world), LayoutSize::Fixed(0.0));
        let failed = WorldsView {
            status: Some("Could not open game: it holds no app"),
            ..listed
        };
        sync(&failed, &mut world, &panel);
        let m = *failed.layout.metrics();
        assert_eq!(status_h(&world), LayoutSize::Fixed(m.status_h));
        let label = world
            .get_by_id::<TextLabel>(panel.slots[STATUS_SLOT])
            .unwrap();
        assert_eq!(label.max_lines, m.status_lines);
        assert!(m.status_h >= m.status_lines as f32 * 20.0 * m.text_scale);
    }
}
