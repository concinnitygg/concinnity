use alloc::vec::Vec;

use super::*;
use crate::components::AnimationGraph;
use crate::ecs::System;
use crate::ecs::asset_id::AssetId;

const HERO: SkinnedMeshHandle = SkinnedMeshHandle::new(0);
const OTHER: SkinnedMeshHandle = SkinnedMeshHandle::new(1);

fn clip(target: SkinnedMeshHandle, weight: f32, fade_in_secs: f32) -> Animation {
    Animation {
        target: Some(target),
        weight,
        fade_in_secs,
        duration: 1.0,
        ..Default::default()
    }
}

fn weights(system: &mut AnimationSystem, target: SkinnedMeshHandle, now: f32) -> Vec<f32> {
    let Some(TargetMode::Flat(flat)) = system.targets.get_mut(&target).map(|t| &mut t.mode) else {
        panic!("a flat bucket");
    };
    crate::simulation::animation::flat_blend::advance_weights(flat, now);
    flat.current_weights.clone()
}

// A clip added to a running bucket fades in from now, and leaves the other
// clips and the other buckets where they were.
#[test]
fn an_added_clip_fades_in_beside_the_running_ones() {
    let mut world = World::new();
    world.push(clip(HERO, 0.75, 0.0));
    world.push(clip(OTHER, 1.0, 4.0));
    let mut system = AnimationSystem::new();
    system.init(&mut world.context());
    system.clip_secs = 2.0;
    assert_eq!(weights(&mut system, OTHER, 2.0), [0.5]);

    world.push(clip(HERO, 0.5, 1.0));
    system.install(&mut world.context());
    assert_eq!(weights(&mut system, HERO, 2.0), [0.75, 0.0]);
    assert_eq!(weights(&mut system, HERO, 2.5), [0.75, 0.25]);
    assert_eq!(weights(&mut system, HERO, 3.0), [0.75, 0.5]);
    assert_eq!(
        weights(&mut system, OTHER, 3.0),
        [0.75],
        "its fade carries on"
    );
}

#[test]
fn a_clip_added_mid_ramp_without_a_fade_plays_at_once() {
    let mut world = World::new();
    world.push(clip(HERO, 1.0, 4.0));
    let mut system = AnimationSystem::new();
    system.init(&mut world.context());
    world.push(clip(HERO, 0.5, 0.0));
    system.install(&mut world.context());
    assert_eq!(weights(&mut system, HERO, 2.0), [0.5, 0.5]);
    assert_eq!(weights(&mut system, HERO, 4.0), [1.0, 0.5]);
}

// A graph added later finds both the clips the system started with and the
// ones added beside it.
#[test]
fn an_added_graph_plays_clips_from_before_and_after_the_start() {
    crate::test_support::install_interner();
    let name = crate::test_support::intern;
    let (early, late): (AssetId, AssetId) = (name("install_early"), name("install_late"));
    let target = SkinnedMeshHandle::new(name("install_hero").0);
    let mut world = World::new();
    world.push_identified(early, clip(target, 1.0, 0.0));
    world
        .start(crate::schedule::HEADLESS_SYSTEMS)
        .expect("the world starts");

    let graph: AnimationGraph = serde_json::from_value(serde_json::json!({
        "target": "install_hero",
        "states": [
            {"name": "idle", "clip": "install_early"},
            {"name": "walk", "clip": "install_late"},
        ],
    }))
    .expect("the graph parses");
    world.push_identified(late, clip(target, 1.0, 0.0));
    world.push(graph);
    assert!(install_added(&mut world));
    let system = world
        .system_mut::<AnimationSystem>()
        .expect("still running");
    assert!(matches!(system.targets[&target].mode, TargetMode::Graph(_)));
    assert_eq!(system.targets[&target].clips.len(), 2);
}

#[test]
fn a_world_without_the_system_installs_nothing() {
    let mut world = World::new();
    world.push(clip(HERO, 1.0, 0.0));
    assert!(!install_added(&mut world));
    assert_eq!(world.query::<Animation>().count(), 1);
}
