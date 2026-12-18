//! An added `Behavior` or `Variables`. The behavior system recompiles when
//! either changes, keeping the running variables and the behaviors it already
//! ran, so adding the component is enough. A behavior that plays sounds also
//! needs its clips, which the audio system only queues as the world starts.

use concinnity_engine::audio::system::AudioSystem;
use concinnity_engine::components::{Behavior, Variables};
use concinnity_engine::ecs::{AssetFields, ComponentSlot};
use concinnity_engine::simulation::behavior::BehaviorSystem;

use super::Addition;

pub(super) fn add(add: &mut Addition<'_>) -> Result<(), String> {
    let behavior: Behavior = add.component()?;
    let clips_queued = add
        .world
        .system::<AudioSystem>()
        .is_some_and(AudioSystem::plays_any_clip);
    if behavior.plays_sound() && !clips_queued {
        return Err(
            "it plays a sound, and the running world loaded none for behaviors".to_string(),
        );
    }
    push(add, behavior)
}

pub(super) fn add_variables(add: &mut Addition<'_>) -> Result<(), String> {
    let variables: Variables = add.component()?;
    push(add, variables)
}

fn push<C: ComponentSlot + AssetFields>(
    add: &mut Addition<'_>,
    component: C,
) -> Result<(), String> {
    if add.world.system::<BehaviorSystem>().is_none() {
        return Err("the running world runs no behaviors".to_string());
    }
    add.world.push_identified(add.live_id, component);
    Ok(())
}
