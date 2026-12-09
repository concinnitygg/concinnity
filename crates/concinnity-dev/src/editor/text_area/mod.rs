//! The editor's code text areas are engine `TextArea`s; this holds what their
//! panels share: lending the hook's editor to an area, reading its focus, and
//! the gutter markers pinned to its lines.

pub(crate) mod markers;

use concinnity_engine::components::TextArea;
use concinnity_engine::ecs::World;
use concinnity_engine::presentation::text_edit::TextEditor;

use crate::editor::ui::BuiltPanel;

// Whether the text area in `slot` holds the keyboard, as the widget last
// showed it.
pub(crate) fn focused(world: &World, built: &BuiltPanel, slot: usize) -> bool {
    built
        .slots
        .get(slot)
        .and_then(|&id| world.get_by_id::<TextArea>(id))
        .is_some_and(|a| a.focused)
}

// Swap `editor` with that of the text area in `slot`: lending it to the area,
// or taking it back. False when the slot holds no text area.
pub(crate) fn swap_editor(
    editor: &mut TextEditor,
    world: &mut World,
    built: &BuiltPanel,
    slot: usize,
) -> bool {
    let Some(area) = built
        .slots
        .get(slot)
        .and_then(|&id| world.get_mut_by_id::<TextArea>(id))
    else {
        return false;
    };
    std::mem::swap(editor, &mut *area.editor);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::ecs::asset_id::AssetId;

    const AREA: AssetId = AssetId(9);

    fn panel(world: &mut World) -> BuiltPanel {
        world.add_identified(TextArea::default(), AREA);
        BuiltPanel {
            slots: vec![AREA],
            ..Default::default()
        }
    }

    #[test]
    fn the_editor_lends_and_comes_back_whole() {
        let mut world = World::new();
        let built = panel(&mut world);
        let mut editor = TextEditor::from_text("# hi");
        assert!(swap_editor(&mut editor, &mut world, &built, 0));
        let area = world.get_by_id::<TextArea>(AREA).unwrap();
        assert_eq!(area.editor.text(), "# hi");
        assert_eq!(editor.text(), "");
        assert!(swap_editor(&mut editor, &mut world, &built, 0));
        assert_eq!(editor.text(), "# hi");
    }

    #[test]
    fn focus_is_read_off_the_area() {
        let mut world = World::new();
        let built = panel(&mut world);
        assert!(!focused(&world, &built, 0));
        world.get_mut_by_id::<TextArea>(AREA).unwrap().focused = true;
        assert!(focused(&world, &built, 0));
    }

    #[test]
    fn a_slot_with_no_area_leaves_the_editor_alone() {
        let mut world = World::new();
        let built = panel(&mut world);
        let mut editor = TextEditor::from_text("# hi");
        assert!(!swap_editor(&mut editor, &mut world, &built, 1));
        assert_eq!(editor.text(), "# hi");
        assert!(!focused(&world, &built, 1));
    }
}
