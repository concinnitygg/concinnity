use crate::ecs::{FontHandle, Ref, World};
use alloc::vec::Vec;

use super::*;
use crate::components::{
    DebugHud, EngineDefaults, LoadingOverlay, PhysicsConfig, PropBody, Scene, Screen, Sprite,
    StatHud, StreamingConfig, TextLabel, UiState, Window,
};
use crate::resource::FontTable;

// Run the pass over a world, as `World::start` does.
fn complete(world: &mut World) -> Result<(), WorldError> {
    let mut ctx = world.context();
    run(&mut ctx)
}

// A world with a window, so the drawn defaults apply.
fn rendering() -> World {
    let mut world = World::new();
    world.add_component(Window::default());
    world
}

fn labels(world: &World) -> Vec<TextLabel> {
    world.query::<TextLabel>().cloned().collect()
}

// The asset ids of every `C` in the world, in column order.
fn ids<C: crate::ecs::ComponentSlot>(world: &World) -> Vec<AssetId> {
    world
        .join2::<C, crate::components::Identity>()
        .map(|(_, _, identity)| identity.id())
        .collect()
}

#[test]
fn a_rendering_world_gets_the_debug_hud_its_chips_and_a_font() {
    let mut world = rendering();
    complete(&mut world).unwrap();

    let hud = world.query::<DebugHud>().next().expect("a debug HUD");
    let named = [
        hud.passes_label,
        hud.content_label,
        hud.mouse_label,
        hud.camera_label,
        hud.sys_label,
    ];
    assert!(named.iter().all(Option::is_some), "every chip is named");

    let chips = labels(&world);
    assert_eq!(chips.len(), 5);
    // Every chip is one of the HUD's, drawn with the one baked face.
    let font = world.resource::<FontTable>().expect("a font table");
    assert_eq!(font.len(), 1);
    assert!(
        font.0[0].baked_bytes().is_some(),
        "the face is baked, not compiled"
    );
    for chip in &chips {
        assert_eq!(chip.font, Some(FontHandle::new(0)));
    }
    for id in ids::<TextLabel>(&world) {
        assert!(named.contains(&Some(Ref::new(id))));
        assert!(id.is_minted());
    }
}

#[test]
fn a_world_that_does_not_render_gets_no_hud() {
    let mut world = World::new();
    complete(&mut world).unwrap();
    assert!(world.query::<DebugHud>().next().is_none());
    assert!(labels(&world).is_empty());
    assert!(world.resource::<FontTable>().is_none());
}

#[test]
fn an_authored_debug_hud_keeps_the_labels_it_names() {
    let mut world = rendering();
    world.add_component(DebugHud {
        passes_label: Some(Ref::new(AssetId(7))),
        ..Default::default()
    });
    complete(&mut world).unwrap();

    assert_eq!(world.query::<DebugHud>().count(), 1);
    let hud = world.query::<DebugHud>().next().unwrap();
    assert_eq!(hud.passes_label, Some(Ref::new(AssetId(7))));
    // Only the four unset slots minted a chip.
    assert_eq!(labels(&world).len(), 4);
}

// The stats strip is driven by menu toggles the runtime cannot see, so it is
// completed where it is declared and never synthesized.
#[test]
fn a_stat_hud_is_completed_but_never_synthesized() {
    let mut world = rendering();
    complete(&mut world).unwrap();
    assert!(world.query::<StatHud>().next().is_none());

    let mut world = rendering();
    world.add_component(StatHud::default());
    complete(&mut world).unwrap();
    let hud = world.query::<StatHud>().next().unwrap();
    assert!(hud.fps_label.is_some() && hud.edr_label.is_some());
    assert!(hud.time_label.is_some() && hud.draws_label.is_some());
    // Seventeen stat chips plus the debug HUD's five, all on one font.
    assert_eq!(labels(&world).len(), 22);
    assert_eq!(world.resource::<FontTable>().expect("fonts").len(), 1);
}

#[test]
fn the_hud_toggles_opt_out() {
    let mut world = rendering();
    world.add_component(StatHud::default());
    world.add_component(EngineDefaults {
        hud: false,
        debug_hud: false,
        ..Default::default()
    });
    complete(&mut world).unwrap();

    assert!(world.query::<DebugHud>().next().is_none());
    assert!(labels(&world).is_empty());
    // The directive is a load-time instruction, not something a system reads.
    assert!(world.query::<EngineDefaults>().next().is_none());
}

#[test]
fn two_engine_defaults_are_an_error() {
    let mut world = rendering();
    world.add_component(EngineDefaults::default());
    world.add_component(EngineDefaults::default());
    assert!(matches!(
        complete(&mut world),
        Err(WorldError::RepeatedEngineDefaults { count: 2 })
    ));
}

#[test]
fn physics_content_gets_the_config_its_simulation_runs_on() {
    let mut world = World::new();
    world.add_component(PropBody::default());
    complete(&mut world).unwrap();

    let config = world.query::<PhysicsConfig>().next().expect("a config");
    assert_eq!(
        config.spawn_headroom,
        PhysicsConfig::default().spawn_headroom
    );
    // Physics is not a rendering concern, so the headless tier gets it too.
    assert!(world.query::<DebugHud>().next().is_none());
}

#[test]
fn an_authored_physics_config_is_left_alone() {
    let mut world = World::new();
    world.add_component(PropBody::default());
    world.add_component(PhysicsConfig {
        spawn_headroom: 8,
        ..Default::default()
    });
    complete(&mut world).unwrap();
    assert_eq!(world.query::<PhysicsConfig>().count(), 1);
    assert_eq!(
        world
            .query::<PhysicsConfig>()
            .next()
            .unwrap()
            .spawn_headroom,
        8
    );
}

#[test]
fn a_world_without_physics_content_gets_no_config() {
    let mut world = rendering();
    complete(&mut world).unwrap();
    assert!(world.query::<PhysicsConfig>().next().is_none());
}

#[test]
fn the_physics_toggle_opts_out() {
    let mut world = World::new();
    world.add_component(PropBody::default());
    world.add_component(EngineDefaults {
        physics_config: false,
        ..Default::default()
    });
    complete(&mut world).unwrap();
    assert!(world.query::<PhysicsConfig>().next().is_none());
}

fn streamed() -> World {
    let mut world = rendering();
    world.add_component(Scene::default());
    world.add_component(StreamingConfig::default());
    world
}

#[test]
fn a_streamed_world_gets_the_loading_overlay_and_its_pieces() {
    let mut world = streamed();
    complete(&mut world).unwrap();

    let overlay = world
        .query::<LoadingOverlay>()
        .next()
        .cloned()
        .expect("an overlay");
    let screen = overlay.screen.expect("a screen");
    let stacked: Vec<AssetId> = world
        .join2::<Screen, crate::components::Identity>()
        .filter(|(_, s, _)| !s.persistent)
        .map(|(_, _, identity)| identity.id())
        .collect();
    assert_eq!(stacked, [screen.id()]);

    // Backdrop, track, and fill, each on the overlay's screen.
    let sprites: Vec<Sprite> = world.query::<Sprite>().cloned().collect();
    assert_eq!(sprites.len(), 3);
    assert!(sprites.iter().all(|s| s.screen == Some(screen)));
    let named = [overlay.backdrop, overlay.track, overlay.fill];
    assert!(
        ids::<Sprite>(&world)
            .iter()
            .all(|id| named.contains(&Some(Ref::new(*id))))
    );

    let label = overlay.label.expect("a label");
    let text = world
        .get_by_id::<TextLabel>(label.id())
        .expect("the label was injected");
    assert_eq!(text.content, "Loading");
    assert_eq!(text.screen, Some(screen));
}

// Declaring an overlay is the opt-in: it is completed even where none would be
// synthesized, and every field it names is kept.
#[test]
fn an_authored_overlay_is_completed_and_keeps_what_it_names() {
    let mut world = rendering();
    world.add_component(LoadingOverlay {
        backdrop: Some(Ref::new(AssetId(4))),
        ..Default::default()
    });
    complete(&mut world).unwrap();

    let overlay = world.query::<LoadingOverlay>().next().unwrap();
    assert_eq!(overlay.backdrop, Some(Ref::new(AssetId(4))));
    assert!(overlay.screen.is_some() && overlay.track.is_some() && overlay.fill.is_some());
    // Only track and fill were minted; the authored backdrop stands.
    assert_eq!(world.query::<Sprite>().count(), 2);
}

#[test]
fn a_world_without_scenes_or_streaming_gets_no_overlay() {
    for extra in 0..2 {
        let mut world = rendering();
        if extra == 0 {
            world.add_component(Scene::default());
        } else {
            world.add_component(StreamingConfig::default());
        }
        complete(&mut world).unwrap();
        assert!(world.query::<LoadingOverlay>().next().is_none());
        assert!(
            world.query::<Screen>().all(|s| s.persistent),
            "only the HUD's"
        );
    }
}

#[test]
fn the_loading_overlay_toggle_opts_out() {
    let mut world = streamed();
    world.add_component(EngineDefaults {
        loading_overlay: false,
        ..Default::default()
    });
    complete(&mut world).unwrap();
    assert!(world.query::<LoadingOverlay>().next().is_none());
}

// Every injected name is minted from the reserved range and unique, so a
// cross-reference the pass writes cannot land on a declared asset.
#[test]
fn minted_names_are_unique_and_out_of_the_declared_range() {
    let mut world = streamed();
    world.add_component(StatHud::default());
    complete(&mut world).unwrap();

    let mut all: Vec<AssetId> = ids::<TextLabel>(&world);
    all.extend(ids::<Sprite>(&world));
    all.extend(ids::<Screen>(&world));
    assert!(all.iter().all(|id| id.is_minted()), "{all:?}");
    let mut sorted = all.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), all.len(), "minted names collide: {all:?}");
}

// Every default yields to what is already there, so a second run is a no-op.
#[test]
fn completing_an_already_completed_world_adds_nothing() {
    let mut world = streamed();
    world.add_component(PropBody::default());
    complete(&mut world).unwrap();
    let census = world.component_census();
    let fonts = world.resource::<FontTable>().expect("fonts").len();

    complete(&mut world).unwrap();
    assert_eq!(world.component_census(), census);
    assert_eq!(world.resource::<FontTable>().expect("fonts").len(), fonts);
}

// The debug HUD's chips and a label added in code join one persistent
// window-space screen; an element already on a screen keeps it.
#[test]
fn screenless_elements_join_one_persistent_hud_screen() {
    let mut world = rendering();
    world.add_component(TextLabel::default());
    world.add_component(Sprite {
        screen: Some(Ref::new(AssetId(3))),
        ..Default::default()
    });
    complete(&mut world).unwrap();

    let huds: Vec<Screen> = world.query::<Screen>().cloned().collect();
    assert_eq!(huds.len(), 1);
    assert!(huds[0].persistent && !huds[0].pauses_world);
    assert_eq!(huds[0].space, crate::components::ScreenSpace::Window);
    let hud = Some(Ref::new(ids::<Screen>(&world)[0]));
    assert!(labels(&world).iter().all(|l| l.screen == hud));
    let sprite = world.query::<Sprite>().next().unwrap();
    assert_eq!(sprite.screen, Some(Ref::new(AssetId(3))));
}

// A world whose elements all sit on screens, or that has none, gets no HUD
// screen.
#[test]
fn a_world_with_no_screenless_element_gets_no_hud_screen() {
    let mut world = World::new();
    world.add_component(Sprite {
        screen: Some(Ref::new(AssetId(3))),
        ..Default::default()
    });
    complete(&mut world).unwrap();
    assert_eq!(world.query::<Screen>().count(), 0);
}

// The debug HUD's chips stack in a column down the top-right corner.
#[test]
fn the_debug_hud_chips_are_laid_out_down_the_top_right() {
    let mut world = rendering();
    complete(&mut world).unwrap();
    let layouts: Vec<crate::components::Layout> = world
        .query::<crate::components::Layout>()
        .cloned()
        .collect();
    assert_eq!(layouts.len(), 1);
    let column = &layouts[0];
    assert_eq!(column.anchor, crate::components::LayoutAnchor::TopRight);
    let hud = world.query::<DebugHud>().next().unwrap();
    let order: Vec<AssetId> = column
        .children
        .iter()
        .filter_map(|c| c.item.map(Ref::id))
        .collect();
    let named: Vec<AssetId> = [
        hud.mouse_label,
        hud.camera_label,
        hud.sys_label,
        hud.passes_label,
        hud.content_label,
    ]
    .into_iter()
    .flatten()
    .map(Ref::id)
    .collect();
    assert_eq!(order, named);
}

// A stat HUD's chips sit in three rows, held by one column at the top left.
#[test]
fn the_stat_hud_chips_are_laid_out_in_rows_at_the_top_left() {
    let mut world = rendering();
    world.add_component(StatHud::default());
    complete(&mut world).unwrap();
    let rows = world
        .query::<crate::components::Layout>()
        .filter(|l| l.direction == crate::components::LayoutDirection::Row)
        .count();
    assert_eq!(rows, 3);
    let column = world
        .query::<crate::components::Layout>()
        .find(|l| {
            l.direction == crate::components::LayoutDirection::Column
                && l.anchor == crate::components::LayoutAnchor::TopLeft
        })
        .expect("the stat column");
    assert_eq!(column.children.len(), 3);
}

// Every started world holds UI state, so an app's systems can read and write
// it before any element does.
#[test]
fn every_world_starts_with_ui_state() {
    let mut world = World::new();
    complete(&mut world).unwrap();
    assert!(world.resource::<UiState>().is_some());
}
