//! An edited `Story`: the story system swaps the new graph in and keeps its
//! play position.

use concinnity_engine::components::{Story, StoryReload};

use super::Edit;

pub(super) fn apply(edit: &mut Edit<'_>) -> Result<(), String> {
    let story: Story = edit
        .live_ids
        .component(edit.built, edit.built_id)
        .ok_or("the saved world has no such story")?;
    edit.world
        .events_mut::<StoryReload>()
        .send(StoryReload { story });
    Ok(())
}
