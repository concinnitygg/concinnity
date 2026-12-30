use super::*;
use crate::environment::planet::test_shapes::SMOOTH_PLANET;
use alloc::string::{String, ToString};
use alloc::vec;

use crate::components::{
    Camera3D, CameraController, CharacterRig, Collider, ContactEvent, FollowController, Held,
    Pickup, PropCollider, PropColliderShape, VolumeEvent, WakeRequest,
};
use crate::ecs::{Ref, SkinnedMeshHandle, World};
use crate::simulation::controller::MoveCommand;
use crate::simulation::physics::LayerMask;
use crate::simulation::physics::capacity::{record_of, scan_counts};

// Push a decomposed prop (Transform + Collider, plus the Pickup tag when
// asked) exactly as the load-time decomposition would, and identify it as
// `id` so joints can resolve it.
fn spawn_prop(world: &mut World, id: AssetId, position: [f32; 3], pickup: bool) -> Entity {
    let entity = world.push(Transform {
        position,
        ..Default::default()
    });
    world.insert(
        entity,
        Collider(PropCollider {
            shape: PropColliderShape::Ball,
            half_extents: [0.5; 3],
            radius: 0.5,
            half_height: 0.0,
            layer: String::new(),
        }),
    );
    if pickup {
        world.insert(entity, Pickup);
    }
    world.identify(entity, id);
    entity
}

// Make a spawned prop dynamic, exactly as the load-time PropBody
// decomposition would.
fn make_dynamic(world: &mut World, entity: Entity) {
    world.insert(entity, ball_dynamics());
}

fn controlled_camera() -> Camera3D {
    Camera3D {
        fov_y_degrees: 75.0,
        near: 0.05,
        view_distance: None,
        view_matrix: [[0.0; 4]; 4],
        position: [0.0, 1.0, 0.0],
        yaw: 0.0,
        pitch: 0.0,
        up: [0.0, 1.0, 0.0],
        controller: Some(CameraController::default()),
    }
}

// A third-person camera creates no player capsule, which would overlap the
// followed rig's; a first-person camera keeps its capsule.
#[test]
fn third_person_camera_gets_no_player_capsule() {
    // Third-person (follow) camera: a virtual orbit, so no player capsule.
    let mut world = World::new();
    let mut camera = controlled_camera();
    camera.controller = Some(CameraController {
        follow: Some(FollowController {
            target: Some(SkinnedMeshHandle::new(1)),
            ..FollowController::default()
        }),
        ..CameraController::default()
    });
    world.push(camera);
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    assert!(physics.player.is_none(), "no capsule for the orbit camera");

    // First-person camera keeps its capsule.
    let mut world = World::new();
    world.push(controlled_camera());
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    assert!(
        physics.player.is_some(),
        "first-person camera keeps its capsule"
    );
}

// A walker standing on a planet's ground patch has the simulated frame
// moved under it, with the ground rebuilt in the new frame: it keeps
// standing where it was carried to, with gravity toward the carried center.
#[test]
fn a_walker_on_a_planet_stands_through_a_frame_move() {
    use crate::environment::planet::{
        FrameRebases, LocalFrame, PlanetGravity, PlanetGroundPatch, ground_patch,
    };
    let shape = SMOOTH_PLANET;
    let mut world = World::new();
    world.push(RigidBody::default());
    world.push(Camera3D {
        position: [400.0, 2.0, 0.0],
        ..controlled_camera()
    });
    let region = world.push(TriggerVolume {
        position: [404.0, 1.0, -2.0],
        rotation_deg: [0.0, 30.0, 0.0],
        ..Default::default()
    });
    let publish = |world: &mut World, frame: &LocalFrame, around: [f32; 3], revision| {
        let patch = ground_patch(&shape, frame, around, 32, 16.0).unwrap();
        world.insert_resource(PlanetGroundPatch { revision, patch });
        world.insert_resource(PlanetGravity {
            center: frame.to_local(shape.center),
            strength: 20.0,
        });
    };
    let authored = LocalFrame::AUTHORED;
    publish(&mut world, &authored, [400.0, 0.0, 0.0], 0);
    world.insert_resource(FrameRebases::default());
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    for _ in 0..180 {
        physics.step(&mut world.context());
    }
    let eye = |world: &World| world.query::<Camera3D>().next().unwrap().position;
    let height = |p: [f32; 3], frame: &LocalFrame| {
        let world_p = frame.to_world(p);
        let d = world_p
            .iter()
            .zip(shape.center)
            .map(|(a, c)| (a - c) * (a - c))
            .sum::<f64>();
        libm::sqrt(d) - shape.radius
    };
    let standing = height(eye(&world), &authored);
    assert!(
        standing > 0.5 && standing < 3.0,
        "on the ground: {standing}"
    );

    let at = eye(&world);
    let (moved, rebase) = authored.recentered(at, shape.up_at(authored.to_world(at)));
    for camera in world.context().query_mut::<Camera3D>() {
        camera.position = rebase.apply_point(camera.position);
    }
    let mut rebases = FrameRebases::default();
    rebases.push(rebase);
    world.insert_resource(rebases);
    publish(&mut world, &moved, [0.0; 3], 1);
    for _ in 0..120 {
        physics.step(&mut world.context());
    }
    let after = eye(&world);
    assert!(
        after.iter().all(|c| c.abs() < 0.05),
        "carried, not moved: {after:?}"
    );
    let still = height(after, &moved);
    assert!((still - standing).abs() < 0.02, "{still} vs {standing}");
    let volume = world.get::<TriggerVolume>(region).unwrap();
    let expected = rebase.apply_point([404.0, 1.0, -2.0]);
    assert!((0..3).all(|i| (volume.position[i] - expected[i]).abs() < 1e-3));
    assert_eq!(
        volume.rotation_deg,
        rebase.apply_euler_deg([0.0, 30.0, 0.0])
    );
}

// A frame move between two frames whose camera another system posed: the
// capsule takes the carried pose rather than writing back its own from
// before the pose.
#[test]
fn a_camera_posed_from_outside_keeps_its_pose_through_a_frame_move() {
    use crate::environment::planet::{FrameRebases, Rebase};
    let mut world = World::new();
    world.push(Camera3D {
        controller: None,
        ..controlled_camera()
    });
    world.insert_resource(FrameRebases::default());
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    physics.step(&mut world.context());

    let rebase = Rebase {
        rotation: [0.0, 0.0, 0.0, 1.0],
        translation: [-900.0, 0.0, 0.0],
    };
    for camera in world.context().query_mut::<Camera3D>() {
        camera.position = rebase.apply_point([900.0, 1.0, 0.0]);
    }
    let mut rebases = FrameRebases::default();
    rebases.push(rebase);
    world.insert_resource(rebases);
    physics.step(&mut world.context());
    let eye = world.query::<Camera3D>().next().unwrap().position;
    assert_eq!(eye, [0.0, 1.0, 0.0]);
}

// A camera flown along a track through many frame moves, beside a running
// simulation, ends where the track's legs add up to however the frames group
// and drop their ticks: no frame move costs it travel.
#[test]
fn a_tracked_camera_reaches_the_end_of_its_track_through_frame_moves() {
    use crate::components::{CameraTrack, CameraTrackArgs, CameraTravel};
    use crate::environment::planet::{FrameRebases, Rebase, needs_rebase};
    use crate::simulation::camera::track::{CameraTrackStatus, CameraTrackSystem};
    const LEGS: usize = 40;
    const LEG: f32 = 1_000.0;
    let mut world = World::new();
    world.push(Camera3D {
        controller: None,
        position: [0.0, 50.0, 0.0],
        ..controlled_camera()
    });
    let track = CameraTrack::bake(CameraTrackArgs {
        travel: (0..LEGS)
            .map(|_| CameraTravel {
                direction: [1.0, 0.0, 0.0],
                distance: LEG,
                speed: 3_000.0,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    });
    let mut track_system = CameraTrackSystem::new(&track);
    world.push(track);
    world.insert_resource(FrameRebases::default());
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    track_system.init(&mut world.context());

    // Frames that run several ticks, none, and as many as the cap allows.
    const FRAMES: [(u32, f32); 5] = [(1, 0.3), (2, 0.9), (0, 0.95), (5, 0.1), (1, 0.5)];
    let mut rebases = FrameRebases::default();
    let mut origin = 0.0_f64;
    for (ticks, alpha) in FRAMES.into_iter().cycle() {
        let at = world.query::<Camera3D>().next().unwrap().position;
        if needs_rebase(at, LEG) {
            let rebase = Rebase {
                rotation: [0.0, 0.0, 0.0, 1.0],
                translation: [-at[0], 0.0, 0.0],
            };
            origin += f64::from(at[0]);
            for camera in world.context().query_mut::<Camera3D>() {
                camera.position = rebase.apply_point(camera.position);
            }
            rebases.push(rebase);
            world.insert_resource(rebases.clone());
        }
        world.insert_resource(SimTiming {
            ticks,
            ..Default::default()
        });
        world.insert_resource(crate::protocol::SimBlend {
            alpha,
            ..Default::default()
        });
        physics.step(&mut world.context());
        track_system.step(&mut world.context());
        if world
            .resource::<CameraTrackStatus>()
            .is_some_and(|s| s.pose_seconds >= s.duration_seconds)
        {
            break;
        }
    }
    assert!(rebases.count() >= 30, "{}", rebases.count());
    let end = world.query::<Camera3D>().next().unwrap().position;
    let reached = origin + f64::from(end[0]);
    let expected = f64::from(LEG) * LEGS as f64;
    assert!((reached - expected).abs() < 0.05, "{reached} vs {expected}");
    assert!((end[1] - 50.0).abs() < 1e-3, "{end:?}");
}

fn ball_dynamics() -> BodyDynamics {
    BodyDynamics {
        mass: 1.0,
        friction: 0.5,
        linear_damping: 0.0,
        angular_damping: 0.0,
        ..Default::default()
    }
}

// A camera looking down -Z with an interact press waiting in the player's
// command, so the next PhysicsSystem tick triggers a pickup.
fn interacting_camera(world: &mut World, position: [f32; 3]) {
    world.push(Camera3D {
        controller: None,
        position,
        ..controlled_camera()
    });
    press(world, false, true);
}

// Sample a press into the player's command, as the camera controller would.
fn press(world: &mut World, jump: bool, interact: bool) {
    if world.resource::<MoveCommand>().is_none() {
        world.insert_resource(MoveCommand::default());
    }
    if let Some(command) = world.resource_mut::<MoveCommand>() {
        command.sample([0.0; 3], jump, interact);
    }
}

// The simulated pose is written back to the prop's Transform. With no
// `SimTiming` published, each step runs exactly one fixed tick.
#[test]
fn dynamic_prop_writes_transform() {
    let id = AssetId(1);
    let mut world = World::new();
    let entity = spawn_prop(&mut world, id, [0.0, 5.0, 0.0], false);
    make_dynamic(&mut world, entity);

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    for _ in 0..10 {
        physics.step(&mut world.context());
    }

    let transform_y = world.get::<Transform>(entity).unwrap().position[1];
    assert!(
        transform_y < 5.0,
        "the simulated pose falls the Transform (y={transform_y})"
    );
}

// A menu freezes the solve: while `MenuActive(true)` is published the body
// does not fall, and clearing it resumes the fall from where it froze.
// (The runtime-level simulation clock additionally holds its accumulator
// across the pause, so a live run resumes without a catch-up burst.)
#[test]
fn menu_active_freezes_then_resumes_physics() {
    let id = AssetId(1);
    let mut world = World::new();
    let entity = spawn_prop(&mut world, id, [0.0, 5.0, 0.0], false);
    make_dynamic(&mut world, entity);

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());

    // Paused: the body stays put however many frames pass.
    world.insert_resource(MenuActive(true));
    for _ in 0..5 {
        physics.step(&mut world.context());
    }
    let y_paused = world.get::<Transform>(entity).unwrap().position[1];
    assert!(
        (y_paused - 5.0).abs() < 1e-3,
        "the body must not fall while a menu is active (y={y_paused})"
    );

    // Resumed: the body falls again.
    world.insert_resource(MenuActive(false));
    for _ in 0..5 {
        physics.step(&mut world.context());
    }
    let y_resumed = world.get::<Transform>(entity).unwrap().position[1];
    assert!(
        y_resumed < y_paused - 1e-3,
        "the body must fall once the menu closes (y={y_resumed})"
    );
}

// A zero-tick frame (the accumulator has not crossed a tick) advances
// nothing; the written Transform blends between the last two ticks by the
// frame's alpha.
#[test]
fn zero_tick_frames_blend_between_the_last_two_ticks() {
    let id = AssetId(1);
    let mut world = World::new();
    let entity = spawn_prop(&mut world, id, [0.0, 5.0, 0.0], false);
    make_dynamic(&mut world, entity);

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());

    let tick = |world: &mut World, ticks, alpha| {
        world.insert_resource(SimTiming {
            ticks,
            tick_dt: SimTiming::TICK_DT,
            ..Default::default()
        });
        world.insert_resource(crate::protocol::SimBlend {
            alpha,
            ..Default::default()
        });
    };
    tick(&mut world, 1, 1.0);
    physics.step(&mut world.context());
    let y_prev = world.get::<Transform>(entity).unwrap().position[1];
    physics.step(&mut world.context());
    let y_curr = world.get::<Transform>(entity).unwrap().position[1];
    assert!(y_curr < y_prev, "the body falls tick over tick");

    // No tick, alpha 0: the write-back returns to the previous tick's pose.
    tick(&mut world, 0, 0.0);
    physics.step(&mut world.context());
    let y_alpha0 = world.get::<Transform>(entity).unwrap().position[1];
    assert!(
        (y_alpha0 - y_prev).abs() < 1e-6,
        "alpha 0 samples the previous tick"
    );

    // No tick, alpha 0.5: halfway between the two ticks.
    tick(&mut world, 0, 0.5);
    physics.step(&mut world.context());
    let y_mid = world.get::<Transform>(entity).unwrap().position[1];
    let expected = f32::midpoint(y_prev, y_curr);
    assert!(
        (y_mid - expected).abs() < 1e-6,
        "alpha 0.5 blends the tick poses (y={y_mid}, expected {expected})"
    );
}

// The same number of fixed ticks produces bit-identical world state
// however they are grouped into frames: 30 fps frames (two ticks each)
// against 120 fps frames (a tick every other frame).
#[test]
fn tick_grouping_does_not_change_the_outcome() {
    let run = |frames: &[u32]| -> ([f32; 3], [f32; 3]) {
        let id = AssetId(1);
        let mut world = World::new();
        let entity = spawn_prop(&mut world, id, [0.3, 5.0, 0.1], false);
        make_dynamic(&mut world, entity);

        let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
        physics.init(&mut world.context());
        for &ticks in frames {
            world.insert_resource(SimTiming {
                ticks,
                tick_dt: SimTiming::TICK_DT,
                ..Default::default()
            });
            physics.step(&mut world.context());
        }
        let t = world.get::<Transform>(entity).unwrap();
        (t.position, t.rotation_deg)
    };

    // One simulated second: 30 frames of 2 ticks vs 120 frames alternating
    // 0 and 1 ticks. Both run exactly 60 fixed ticks.
    let thirty: Vec<u32> = core::iter::repeat_n(2, 30).collect();
    let one_twenty: Vec<u32> = (0..120).map(|i| i % 2).collect();
    assert_eq!(
        run(&thirty),
        run(&one_twenty),
        "the fixed-tick outcome must not depend on frame grouping"
    );
}

// Despawning a decomposed prop reaps its body, so it stops simulating
// (and colliding) once its entity is gone.
#[test]
fn despawning_a_prop_reaps_its_physics_body() {
    let id = AssetId(1);
    let mut world = World::new();
    let ball = spawn_prop(&mut world, id, [0.0, 5.0, 0.0], false);
    make_dynamic(&mut world, ball);

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());

    // Settle so the body is live and falling.
    for _ in 0..2 {
        physics.step(&mut world.context());
    }
    let before = physics.physics_body_count();

    // Despawn the ball (stand-in for the renderer) and step: PhysicsSystem
    // reaps the orphaned body.
    world.despawn(ball);
    physics.step(&mut world.context());
    let after = physics.physics_body_count();
    assert_eq!(after, before - 1, "the despawned prop's body was removed");

    // The sim keeps running cleanly with the body gone (no further removals).
    physics.step(&mut world.context());
    assert_eq!(
        physics.physics_body_count(),
        after,
        "no further bodies removed"
    );
}

// Picking up a carriable prop tags its entity with Held.
#[test]
fn pickup_sets_held_tag() {
    let id = AssetId(1);
    let mut world = World::new();
    let carriable = spawn_prop(&mut world, id, [0.0, 1.0, -2.0], true);
    make_dynamic(&mut world, carriable);
    interacting_camera(&mut world, [0.0, 1.0, 0.0]);

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());

    physics.step(&mut world.context());

    assert_eq!(
        world.context().query::<Held>().count(),
        1,
        "pickup inserts the Held tag on the entity"
    );
}

// A collider-bearing entity that appears after init (a runtime spawn) is
// adopted on the next step: it gets a body and falls like an authored one.
// The headroom is what reserves the body for it: the simulation is sized
// once at init and a spawn past the reservation is refused.
#[test]
fn runtime_spawned_prop_gets_a_body_and_falls() {
    let mut world = World::new();
    let mut physics = PhysicsSystem::new(&PhysicsConfig {
        spawn_headroom: 1,
        ..PhysicsConfig::default()
    });
    physics.init(&mut world.context());
    let baseline = physics.physics_body_count();

    let spawned = spawn_prop(&mut world, AssetId(7), [0.0, 5.0, 0.0], false);
    make_dynamic(&mut world, spawned);
    physics.step(&mut world.context());
    assert_eq!(
        physics.physics_body_count(),
        baseline + 1,
        "the spawned entity got a body on its first step"
    );
    for _ in 0..30 {
        physics.step(&mut world.context());
    }
    let y = world.get::<Transform>(spawned).unwrap().position[1];
    assert!(y < 4.5, "the spawned body falls (y = {y})");
    for _ in 0..300 {
        physics.step(&mut world.context());
    }
    let y = world.get::<Transform>(spawned).unwrap().position[1];
    assert!(
        (y - 0.5).abs() < 0.1,
        "the spawned ball rests on the flat floor (y = {y})"
    );
}

// A Transform written from outside physics (a behavior's `set_transform`,
// an editor drag) is adopted rather than overwritten: the body is moved
// there, at rest, and the pose written back is the one that was asked for.
#[test]
fn an_externally_written_transform_moves_a_tracked_prop() {
    let mut world = World::new();
    let ball = spawn_prop(&mut world, AssetId(1), [0.0, 5.0, 0.0], false);
    make_dynamic(&mut world, ball);
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    for _ in 0..30 {
        physics.step(&mut world.context());
    }
    let fallen = world.get::<Transform>(ball).unwrap().position;
    assert!(fallen[1] < 4.5, "it was falling first (y = {})", fallen[1]);

    world
        .get_mut::<Transform>(ball)
        .expect("the prop has a transform")
        .position = [2.0, 12.0, -1.0];
    physics.step(&mut world.context());

    let landed = world.get::<Transform>(ball).unwrap().position;
    assert!((landed[0] - 2.0).abs() < 1.0e-4, "x = {}", landed[0]);
    assert!((landed[2] + 1.0).abs() < 1.0e-4, "z = {}", landed[2]);
    // A tick of fall from rest is about 0.006; the speed it had built up
    // would have cost twenty times that.
    assert!((landed[1] - 12.0).abs() < 0.02, "y = {}", landed[1]);
}

// Spawn, despawn, and respawn leave no bodies or colliders behind: a
// reaped body hands its slot back, so one body's worth of headroom covers
// any number of rounds.
#[test]
fn spawn_despawn_respawn_cycle_is_leak_free() {
    let mut world = World::new();
    let mut physics = PhysicsSystem::new(&PhysicsConfig {
        spawn_headroom: 1,
        ..PhysicsConfig::default()
    });
    physics.init(&mut world.context());
    let bodies = physics.physics_body_count();
    let colliders = physics.physics_collider_count();

    for round in 0..3 {
        let spawned = spawn_prop(&mut world, AssetId(100 + round), [0.0, 3.0, 0.0], false);
        make_dynamic(&mut world, spawned);
        physics.step(&mut world.context());
        assert_eq!(physics.physics_body_count(), bodies + 1, "round {round}");
        world.despawn(spawned);
        physics.step(&mut world.context());
        assert_eq!(
            physics.physics_body_count(),
            bodies,
            "round {round} reaped the body"
        );
        assert_eq!(
            physics.physics_collider_count(),
            colliders,
            "round {round} reaped the collider"
        );
    }
}

// A world whose shipped budget was counted from the same content it holds
// passes the init assert, and reserves the cap that budget implies.
#[test]
fn a_shipped_budget_matching_the_world_is_adopted() {
    let mut world = World::new();
    let entity = spawn_prop(&mut world, AssetId(1), [0.0, 3.0, 0.0], false);
    make_dynamic(&mut world, entity);
    world.push(controlled_camera());

    // The record cook would have written for this world: one dynamic prop,
    // the floor, the player capsule, and room for two spawns.
    let counts = scan_counts(&world.context());
    let budget = PhysicsBudget::derive(&counts, 2);
    assert_eq!(budget.dynamic, 1);
    assert_eq!(budget.kinematic, 1, "the first-person camera capsule");
    world.insert_resource(WorldPhysicsBudget(record_of(&budget)));

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    assert_eq!(physics.body_cap, budget.body_cap());
    assert_eq!(
        physics.physics_body_count(),
        budget.body_total() as usize,
        "init built exactly the bodies the budget reserved"
    );
}

// A world with no shipped budget reserves what it holds plus its authored
// headroom and refuses spawns past that, naming the knob to raise.
#[test]
fn a_world_without_a_shipped_budget_reserves_from_what_it_holds() {
    let mut world = World::new();
    let entity = spawn_prop(&mut world, AssetId(1), [0.0, 3.0, 0.0], false);
    make_dynamic(&mut world, entity);

    let mut physics = PhysicsSystem::new(&PhysicsConfig {
        spawn_headroom: 4,
        ..PhysicsConfig::default()
    });
    physics.init(&mut world.context());

    assert_eq!(
        physics.physics_body_count(),
        2,
        "the floor and the one authored prop"
    );
    assert_eq!(physics.body_cap, 2 + 4, "plus the authored headroom");
}

// Past the cap, a spawned prop gets no body and the world keeps stepping.
// The refusal happens once: the next tick's scan passes over the entity
// rather than re-refusing it.
#[test]
fn a_spawn_past_the_shipped_budget_is_refused() {
    let mut world = World::new();
    let authored = spawn_prop(&mut world, AssetId(1), [0.0, 3.0, 0.0], false);
    make_dynamic(&mut world, authored);

    // A budget with no headroom: the floor and the one authored prop.
    let counts = scan_counts(&world.context());
    let budget = PhysicsBudget::derive(&counts, 0);
    world.insert_resource(WorldPhysicsBudget(record_of(&budget)));

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    let full = physics.physics_body_count();
    assert_eq!(full, budget.body_cap() as usize, "the budget is spent");

    let spawned = spawn_prop(&mut world, AssetId(2), [0.0, 6.0, 0.0], false);
    make_dynamic(&mut world, spawned);
    physics.step(&mut world.context());
    assert_eq!(physics.physics_body_count(), full, "no body was built");
    assert!(physics.props.is_refused(spawned));

    // Stepping on keeps the refusal: the entity is skipped, not retried,
    // and the authored prop carries on simulating.
    for _ in 0..10 {
        physics.step(&mut world.context());
    }
    assert_eq!(physics.physics_body_count(), full);
    let refused_y = world.get::<Transform>(spawned).unwrap().position[1];
    assert_eq!(refused_y, 6.0, "a refused prop is not simulated at all");
    let live_y = world.get::<Transform>(authored).unwrap().position[1];
    assert!(live_y < 3.0, "the authored prop still falls");
    assert_eq!(
        physics
            .refusals
            .in_play(&world.context(), spawned, budget.body_cap()),
        None,
        "the step reported it"
    );
}

// A rig capsule authored on the floor neither sinks nor lifts off.
#[test]
fn a_rig_capsule_spawned_on_the_floor_neither_sinks_nor_rises() {
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut world = World::new();
    world.push(CharacterRig::new(
        SkinnedMeshHandle::new(1),
        crate::gfx::render_types::SkinnedIndex(0),
        identity,
        0.6,
        0.3,
    ));

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    let rig_y = |world: &mut World| {
        world
            .context()
            .query::<CharacterRig>()
            .next()
            .expect("the rig is there")
            .position[1]
    };
    assert_eq!(
        rig_y(&mut world),
        0.0,
        "the capsule spawns at its authored position, unlifted"
    );

    for _ in 0..30 {
        physics.step(&mut world.context());
    }
    let settled = rig_y(&mut world);
    for _ in 0..300 {
        physics.step(&mut world.context());
    }
    let held = rig_y(&mut world);

    assert!(
        settled.abs() < 0.01,
        "the capsule stayed on the floor (y = {settled})"
    );
    assert!(
        (held - settled).abs() < 1.0e-4,
        "and stopped moving ({settled} -> {held})"
    );
}

// A rig standing on the floor, with nothing steering it.
fn standing_rig(world: &mut World) {
    world.push(CharacterRig::new(
        SkinnedMeshHandle::new(1),
        crate::gfx::render_types::SkinnedIndex(0),
        crate::transform::IDENTITY,
        0.6,
        0.3,
    ));
}

// Publish a frame of `ticks` fixed ticks drawn `alpha` of the way through
// the last.
fn frame_clocks(world: &mut World, ticks: u32, alpha: f32) {
    let timing = SimTiming {
        ticks,
        tick_dt: SimTiming::TICK_DT,
        ..Default::default()
    };
    world.insert_resource(timing);
    world.insert_resource(crate::protocol::SimBlend::new(&timing, alpha));
}

fn the_rig(world: &mut World) -> CharacterRig {
    world
        .context()
        .query::<CharacterRig>()
        .next()
        .cloned()
        .expect("the rig is there")
}

// The rig is drawn facing between its last two ticks, so it turns smoothly
// on frames that run no tick.
#[test]
fn zero_tick_frames_draw_the_rig_facing_between_ticks() {
    let mut world = World::new();
    standing_rig(&mut world);
    if let Some(rig) = world.context().query_mut::<CharacterRig>().next() {
        rig.steer = crate::components::RigSteer {
            heading: [1.0, 0.0, 0.0],
            turn_speed: 6.0,
            ..Default::default()
        };
    }
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());

    frame_clocks(&mut world, 1, 1.0);
    physics.step(&mut world.context());
    let previous = the_rig(&mut world).yaw;
    physics.step(&mut world.context());
    let rig = the_rig(&mut world);
    assert!(previous > 0.0 && rig.yaw > previous, "the rig turns");
    assert_eq!(rig.drawn_yaw, rig.yaw, "alpha 1 draws the last tick");

    frame_clocks(&mut world, 0, 0.0);
    physics.step(&mut world.context());
    let rig = the_rig(&mut world);
    assert!(
        (rig.drawn_yaw - previous).abs() < 1e-6,
        "alpha 0 draws the previous tick's facing: {}",
        rig.drawn_yaw
    );
    assert!(rig.moved, "a new drawn facing marks the render follow");

    frame_clocks(&mut world, 0, 0.5);
    physics.step(&mut world.context());
    let rig = the_rig(&mut world);
    let midpoint = f32::midpoint(previous, rig.yaw);
    assert!(
        (rig.drawn_yaw - midpoint).abs() < 1e-6,
        "alpha 0.5 draws the midpoint: {} vs {midpoint}",
        rig.drawn_yaw
    );
}

// Root motion published on a frame that runs no tick waits for the next
// tick, so the rig travels the whole of it at any frame rate.
#[test]
fn root_motion_carries_across_frames_with_no_tick() {
    let travel = |frames: &[u32]| -> f32 {
        let mut world = World::new();
        standing_rig(&mut world);
        let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
        physics.init(&mut world.context());
        for &ticks in frames {
            world
                .context()
                .events_mut::<crate::components::RootMotionEvent>()
                .send(crate::components::RootMotionEvent {
                    target: SkinnedMeshHandle::new(1),
                    delta: [0.05, 0.0, 0.0],
                });
            frame_clocks(&mut world, ticks, 1.0);
            physics.step(&mut world.context());
        }
        the_rig(&mut world).position[0]
    };

    let alternating: Vec<u32> = (0..20).map(|i| i % 2).collect();
    let every_frame = travel(&[1; 20]);
    assert!((every_frame - 1.0).abs() < 1e-3, "{every_frame}");
    let alternating = travel(&alternating);
    assert!(
        (alternating - every_frame).abs() < 1e-5,
        "{alternating} vs {every_frame}"
    );
}

// A rig moved from outside drops the root motion still waiting for a tick,
// so the move lands exactly where it was put.
#[test]
fn a_snapped_rig_drops_its_pending_root_motion() {
    let mut world = World::new();
    standing_rig(&mut world);
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    frame_clocks(&mut world, 1, 1.0);
    physics.step(&mut world.context());

    world
        .context()
        .events_mut::<crate::components::RootMotionEvent>()
        .send(crate::components::RootMotionEvent {
            target: SkinnedMeshHandle::new(1),
            delta: [0.5, 0.0, 0.0],
        });
    frame_clocks(&mut world, 0, 1.0);
    physics.step(&mut world.context());
    if let Some(rig) = world.context().query_mut::<CharacterRig>().next() {
        rig.position[0] = 4.0;
    }
    frame_clocks(&mut world, 1, 1.0);
    physics.step(&mut world.context());
    let x = the_rig(&mut world).position[0];
    assert!((x - 4.0).abs() < 1e-4, "{x}");
}

// A walking, falling rig moved from outside stands at rest where it was put,
// its body teleported there; one only turned keeps its place and is drawn
// facing the new way at once, even on a frame that runs no tick.
#[test]
fn a_rig_placed_from_outside_snaps_at_rest() {
    let mut world = World::new();
    standing_rig(&mut world);
    if let Some(rig) = world.context().query_mut::<CharacterRig>().next() {
        rig.position[1] = 50.0;
        rig.steer = crate::components::RigSteer {
            heading: [1.0, 0.0, 0.0],
            target_speed: 4.0,
            turn_speed: 6.0,
            direct: true,
        };
    }
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    frame_clocks(&mut world, 1, 1.0);
    for _ in 0..30 {
        physics.step(&mut world.context());
    }
    assert!(physics.rigs[0].vy < -1.0 && the_rig(&mut world).speed > 1.0);

    let place = |world: &mut World, transform: &Transform| {
        if let Some(rig) = world.context().query_mut::<CharacterRig>().next() {
            rig.place(transform);
        }
    };
    let start = Transform {
        position: [3.0, 0.0, 4.0],
        rotation_deg: [0.0, 90.0, 0.0],
        ..Transform::default()
    };
    place(&mut world, &start);
    frame_clocks(&mut world, 0, 0.5);
    physics.step(&mut world.context());
    let rig = the_rig(&mut world);
    assert!((0..3).all(|i| (rig.position[i] - start.position[i]).abs() < 1e-5));
    assert_eq!((physics.rigs[0].vy, rig.speed), (0.0, 0.0));
    assert_eq!(rig.drawn_yaw, 90f32.to_radians());
    let body = physics
        .world
        .as_ref()
        .and_then(|w| w.body_pose_quat(physics.rigs[0].handle))
        .expect("the capsule");
    assert!((body.0[0] - 3.0).abs() < 1e-5, "{body:?}");

    let turned = Transform {
        rotation_deg: [0.0, -90.0, 0.0],
        ..rig.placement()
    };
    place(&mut world, &turned);
    physics.step(&mut world.context());
    let after = the_rig(&mut world);
    assert_eq!(after.position, rig.position);
    assert_eq!(after.drawn_yaw, (-90f32).to_radians());
}

// A rig moved from outside drops a jump pressed before the move.
#[test]
fn a_snapped_rig_drops_its_pending_jump() {
    let mut world = World::new();
    standing_rig(&mut world);
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    for _ in 0..5 {
        physics.step(&mut world.context());
    }
    if let Some(rig) = world.context().query_mut::<CharacterRig>().next() {
        assert!(rig.grounded);
        rig.jump_velocity = 5.0;
        rig.position[0] = 4.0;
    }
    physics.step(&mut world.context());
    assert_eq!(the_rig(&mut world).jump_velocity, 0.0);
    assert!(physics.rigs[0].vy <= 0.0, "{}", physics.rigs[0].vy);
}

// A falling rig keeps falling through frame moves, however the carried
// positions round, while one moved from outside right after a frame move
// stays where it was put.
#[test]
fn a_rig_moved_on_the_tick_of_a_frame_move_stays_there() {
    use crate::environment::planet::{FrameRebases, Rebase};
    let mut world = World::new();
    standing_rig(&mut world);
    if let Some(rig) = world.context().query_mut::<CharacterRig>().next() {
        rig.position = [7.3, 50.0, -3.1];
    }
    let mut rebases = FrameRebases::default();
    world.insert_resource(rebases.clone());
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    physics.step(&mut world.context());

    let mut recenter = |world: &mut World, angle: f32| {
        let rebase = Rebase {
            rotation: concinnity_core::math::quat_from_axis_angle([1.0, 0.0, 0.3], angle),
            translation: [-8.1 * angle.signum(), 0.3, 4.2 * angle.signum()],
        };
        if let Some(rig) = world.context().query_mut::<CharacterRig>().next() {
            rig.position = rebase.apply_point(rig.position);
        }
        rebases.push(rebase);
        world.insert_resource(rebases.clone());
    };
    for i in 1_u8..=40 {
        let falling = physics.rigs[0].vy;
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        recenter(&mut world, side * 0.001 * f32::from(i));
        physics.step(&mut world.context());
        assert!(physics.rigs[0].vy < falling, "move {i} stopped the fall");
    }

    recenter(&mut world, 0.02);
    let there = [5.0, 60.0, 7.0];
    if let Some(rig) = world.context().query_mut::<CharacterRig>().next() {
        rig.position = there;
    }
    frame_clocks(&mut world, 0, 1.0);
    physics.step(&mut world.context());
    let at = the_rig(&mut world).position;
    assert!((0..3).all(|i| (at[i] - there[i]).abs() < 1e-3), "{at:?}");
    assert_eq!(physics.rigs[0].vy, 0.0);
}

// The capsule of a despawned rig goes with it.
#[test]
fn a_despawned_rig_takes_its_capsule_along() {
    let mut world = World::new();
    standing_rig(&mut world);
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    physics.step(&mut world.context());
    let bodies = physics.physics_body_count();
    let entity = world
        .query_with_entity::<CharacterRig>()
        .next()
        .map(|(entity, _)| entity)
        .expect("the rig");
    world.despawn(entity);
    physics.step(&mut world.context());
    assert_eq!(physics.physics_body_count(), bodies - 1);
    assert!(physics.rigs.is_empty());
}

// Resetting the player's motion stops its walk and its fall.
#[test]
fn reset_player_motion_brings_the_player_to_rest() {
    let mut world = World::new();
    world.push(RigidBody {
        jump_height: 1.0,
        ..RigidBody::default()
    });
    world.push(controlled_camera());
    world.insert_resource(MoveCommand::default());
    if let Some(command) = world.resource_mut::<MoveCommand>() {
        command.sample([0.0, 0.0, -5.0], true, false);
    }
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    for _ in 0..5 {
        physics.step(&mut world.context());
    }
    let player = physics.player.as_ref().expect("a capsule");
    assert!(
        player.walk[2] < 0.0 && player.vy > 0.0,
        "walking and rising"
    );

    physics.reset_player_motion();
    let player = physics.player.as_ref().expect("a capsule");
    assert_eq!((player.walk, player.vy), ([0.0; 3], 0.0));
}

// A hard landing publishes one ContactEvent naming the prop; resting
// afterwards stays silent.
#[test]
fn contact_event_fires_on_impact_and_not_at_rest() {
    let id = AssetId(1);
    let mut world = World::new();
    let entity = spawn_prop(&mut world, id, [0.0, 5.0, 0.0], false);
    make_dynamic(&mut world, entity);

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());

    let mut cursor = EventCursor::default();
    let mut impacts: Vec<ContactEvent> = Vec::new();
    for _ in 0..120 {
        physics.step(&mut world.context());
        let ctx = world.context();
        if let Some(events) = ctx.events::<ContactEvent>() {
            impacts.extend(events.read(&mut cursor).copied());
        }
    }
    assert_eq!(impacts.len(), 1, "one landing, one event: {impacts:?}");
    let impact = impacts[0];
    assert_eq!(impact.a, entity);
    assert_eq!(impact.b, None, "the floor slab has no entity");
    assert!(
        impact.impulse > 3.0 && impact.impulse < 50.0,
        "impulse {} out of the plausible landing range",
        impact.impulse
    );

    // Settled: hundreds of resting ticks publish nothing further.
    for _ in 0..300 {
        physics.step(&mut world.context());
        let ctx = world.context();
        if let Some(events) = ctx.events::<ContactEvent>() {
            assert_eq!(
                events.read(&mut cursor).count(),
                0,
                "resting contact must not publish events"
            );
        }
    }
}

// A sensor region reports a prop crossing it, in and then out, naming the
// volume that saw it.
#[test]
fn a_trigger_volume_reports_a_prop_crossing_it() {
    let volume_id = AssetId(9);
    let mut world = World::new();
    world.context().push_identified(
        volume_id,
        TriggerVolume {
            position: [0.0, 3.0, 0.0],
            rotation_deg: [0.0; 3],
            collider: PropCollider {
                shape: PropColliderShape::Cuboid,
                half_extents: [1.0, 0.5, 1.0],
                ..Default::default()
            },
            detects: TriggerFilter::Props,
        },
    );
    let ball = spawn_prop(&mut world, AssetId(1), [0.0, 6.0, 0.0], false);
    make_dynamic(&mut world, ball);

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());

    let mut cursor = EventCursor::default();
    let mut crossings: Vec<VolumeEvent> = Vec::new();
    for _ in 0..180 {
        physics.step(&mut world.context());
        let ctx = world.context();
        if let Some(events) = ctx.events::<VolumeEvent>() {
            crossings.extend(events.read(&mut cursor).copied());
        }
    }
    assert_eq!(crossings.len(), 2, "in, then out: {crossings:?}");
    assert!(crossings.iter().all(|c| c.volume == volume_id));
    assert!(crossings[0].entered, "the ball entered first");
    assert!(!crossings[1].entered, "and left afterwards");
}

// A joint anchored to the world holds its body up: the hidden anchor body
// the driver mints for it is part of the reservation, and the prop hangs
// off it instead of falling.
#[test]
fn a_world_anchored_joint_holds_its_prop_up() {
    let bob_id = AssetId(1);
    let mut world = World::new();
    let bob = spawn_prop(&mut world, bob_id, [1.0, 4.0, 0.0], false);
    make_dynamic(&mut world, bob);
    world.push(PhysicsJoint {
        kind: crate::components::PhysicsJointKind::Spherical,
        body_a: Some(Ref::new(bob_id)),
        body_b: None,
        // The bob's own center hangs one unit from the anchor point.
        anchor_a: [-1.0, 0.0, 0.0],
        anchor_b: [0.0, 4.0, 0.0],
        ..Default::default()
    });

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    for _ in 0..240 {
        physics.step(&mut world.context());
    }

    let position = world.get::<Transform>(bob).unwrap().position;
    let reach =
        ((position[0]).powi(2) + (position[1] - 4.0).powi(2) + (position[2]).powi(2)).sqrt();
    assert!(
        (reach - 1.0).abs() < 0.05,
        "the bob hangs one unit from the anchor, at {position:?} ({reach})"
    );
    assert!(
        position[1] > 2.5,
        "and is held up rather than falling ({position:?})"
    );
}

// The config's no_collide pairs reach the built colliders: a prop on a
// layer that ignores `world` falls straight through the floor.
#[test]
fn no_collide_config_lets_a_layered_prop_fall_through_the_floor() {
    let config = PhysicsConfig {
        layers: vec!["ghost".to_string()],
        no_collide: vec![["ghost".to_string(), "world".to_string()]],
        ..PhysicsConfig::default()
    };

    let mut world = World::new();
    let entity = spawn_prop(&mut world, AssetId(1), [0.0, 2.0, 0.0], false);
    make_dynamic(&mut world, entity);
    world.get_mut::<Collider>(entity).unwrap().0.layer = "ghost".to_string();

    let mut physics = PhysicsSystem::new(&config);
    physics.init(&mut world.context());
    for _ in 0..240 {
        physics.step(&mut world.context());
    }
    let y = world.get::<Transform>(entity).unwrap().position[1];
    assert!(
        y < -10.0,
        "the ghost-layer prop fell through the floor (y = {y})"
    );
}

// Where the floor sits under (x, z), by dropping a ray onto it.
fn floor_height(physics: &PhysicsSystem, x: f32, z: f32) -> Option<f32> {
    physics
        .world
        .as_ref()?
        .raycast([x, 100.0, z], [0.0, -1.0, 0.0], 200.0, None, LayerMask::ALL)
        .map(|hit| hit.point[1])
}

#[test]
fn a_world_without_terrain_stands_on_a_level_slab() {
    let mut world = World::new();
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());

    let a = floor_height(&physics, 0.0, 0.0).expect("the ray meets the floor");
    let b = floor_height(&physics, 12.0, -7.0).expect("the ray meets the floor");
    assert_eq!(a, b, "a slab is level");
    assert_eq!(a, 0.0);
}

// A terrain that cannot be read still leaves the world a floor to stand
// on rather than none at all.
#[test]
fn an_unreadable_terrain_falls_back_to_the_slab() {
    let mut world = World::new();
    world.push(crate::components::Terrain::default());
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    assert_eq!(floor_height(&physics, 3.0, 4.0), Some(0.0));
}

// A jumping capsule leaves the ground, lands without accumulating downward
// velocity, and publishes its grounded state to the RigidBody.
#[test]
fn a_grounded_player_jumps_and_lands() {
    let mut world = World::new();
    world.push(RigidBody {
        gravity_scale: 1.0,
        capsule_radius: 0.3,
        capsule_height: 1.8,
        jump_height: 1.0,
        ..RigidBody::default()
    });
    world.push(controlled_camera());
    press(&mut world, true, false);

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    assert!(
        physics.player.as_ref().expect("a capsule").has_gravity,
        "a RigidBody in the world is what makes the capsule fall"
    );

    physics.step(&mut world.context());
    let launched = physics.player.as_ref().expect("a capsule").vy;
    assert!(
        launched > 0.0,
        "the jump did not lift the capsule: {launched}"
    );

    // The press was taken, so it comes back down.
    for _ in 0..240 {
        physics.step(&mut world.context());
    }

    let player = physics.player.as_ref().expect("a capsule");
    assert!(player.grounded, "the capsule never landed");
    assert_eq!(player.vy, 0.0, "landing clears the downward velocity");
    assert!(
        world
            .context()
            .query::<RigidBody>()
            .all(|body| body.is_grounded),
        "the grounded state that gates the next jump was not published"
    );
}

// Interacting twice picks the prop up and then throws it: the second
// interaction hands it back to dynamic simulation and drops the Held tag,
// so a carried prop cannot be left tagged after it has been released.
#[test]
fn interacting_twice_picks_up_then_throws_the_prop() {
    let id = AssetId(1);
    let mut world = World::new();
    let carriable = spawn_prop(&mut world, id, [0.0, 1.0, -2.0], true);
    make_dynamic(&mut world, carriable);
    interacting_camera(&mut world, [0.0, 1.0, 0.0]);

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());

    physics.step(&mut world.context());
    assert_eq!(world.context().query::<Held>().count(), 1, "picked up");
    assert!(physics.held.is_some());

    // A second press is the drop.
    press(&mut world, false, true);
    physics.step(&mut world.context());
    assert!(physics.held.is_none(), "the prop was not released");
    assert_eq!(
        world.context().query::<Held>().count(),
        0,
        "the Held tag outlived the throw"
    );
}

// Build a world holding one trigger volume with the given filter, plus a
// falling prop, and report the crossings `steps` steps produce.
fn crossings_through(detects: TriggerFilter, steps: usize) -> Vec<VolumeEvent> {
    let volume_id = AssetId(9);
    let mut world = World::new();
    world.context().push_identified(
        volume_id,
        TriggerVolume {
            position: [0.0, 3.0, 0.0],
            rotation_deg: [0.0; 3],
            collider: PropCollider {
                shape: PropColliderShape::Cuboid,
                half_extents: [1.0, 0.5, 1.0],
                ..Default::default()
            },
            detects,
        },
    );
    let ball = spawn_prop(&mut world, AssetId(1), [0.0, 6.0, 0.0], false);
    make_dynamic(&mut world, ball);

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());

    let mut cursor = EventCursor::default();
    let mut crossings = Vec::new();
    for _ in 0..steps {
        physics.step(&mut world.context());
        let ctx = world.context();
        if let Some(events) = ctx.events::<VolumeEvent>() {
            crossings.extend(events.read(&mut cursor).copied());
        }
    }
    crossings
}

// An `any` volume takes whatever crosses it, so the same prop that a
// `props` volume reports is reported here too.
#[test]
fn an_any_volume_reports_a_prop_crossing_it() {
    let crossings = crossings_through(TriggerFilter::Any, 180);
    assert_eq!(crossings.len(), 2, "in, then out: {crossings:?}");
}

// A camera nothing controls, moved from outside physics the way a camera
// track moves it, carries its capsule along: a `player` volume reports the
// camera arriving.
#[test]
fn a_camera_moved_from_outside_sets_off_a_player_volume() {
    let volume_id = AssetId(9);
    let mut world = World::new();
    world.context().push_identified(
        volume_id,
        TriggerVolume {
            position: [0.0, 5.0, -10.0],
            collider: PropCollider {
                shape: PropColliderShape::Cuboid,
                half_extents: [2.0; 3],
                ..Default::default()
            },
            detects: TriggerFilter::Player,
            ..Default::default()
        },
    );
    world.push(Camera3D {
        controller: None,
        position: [0.0, 5.0, 0.0],
        ..controlled_camera()
    });

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());

    let mut cursor = EventCursor::default();
    let mut entered = Vec::new();
    for step in 0..60 {
        for camera in world.context().query_mut::<Camera3D>() {
            camera.position[2] = -(step as f32) * 0.25;
        }
        physics.step(&mut world.context());
        let ctx = world.context();
        if let Some(events) = ctx.events::<VolumeEvent>() {
            entered.extend(
                events
                    .read(&mut cursor)
                    .filter(|e| e.entered)
                    .map(|e| e.volume),
            );
        }
    }
    assert_eq!(entered, vec![volume_id]);
}

// A prop authored asleep hangs where it was placed until a wake request
// names it, and falls from there.
#[test]
fn a_wake_request_drops_a_prop_authored_asleep() {
    let mut world = World::new();
    let ball = spawn_prop(&mut world, AssetId(1), [0.0, 6.0, 0.0], false);
    world.insert(
        ball,
        BodyDynamics {
            asleep: true,
            ..ball_dynamics()
        },
    );

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    let height = |world: &mut World| {
        world
            .context()
            .get::<Transform>(ball)
            .map(|t| t.position[1])
    };

    for _ in 0..60 {
        physics.step(&mut world.context());
    }
    assert_eq!(height(&mut world), Some(6.0), "it hung where it was placed");

    world
        .context()
        .events_mut::<WakeRequest>()
        .send(WakeRequest { target: ball });
    for _ in 0..30 {
        physics.step(&mut world.context());
    }
    assert!(height(&mut world).is_some_and(|y| y < 5.5), "it fell");
}

// A `player` volume classifies by body: a prop is not the player, so the
// same crossing that an `any` volume reports is filtered out here.
#[test]
fn a_player_volume_ignores_a_prop_crossing_it() {
    let crossings = crossings_through(TriggerFilter::Player, 180);
    assert!(
        crossings.is_empty(),
        "a prop is not the player: {crossings:?}"
    );
}

// A buoyant prop in a world's pond floats at its draft: a ball half as
// dense as the water rides with its center at the waterline, and one with no
// buoyancy sinks to the floor beneath.
#[test]
fn a_buoyant_prop_floats_in_the_worlds_water() {
    use crate::components::{Buoyancy, WaterSurface};
    let mut world = World::new();
    world.push(WaterSurface {
        center: [0.0, 2.0, 0.0],
        extent: [20.0, 20.0],
        density: 1000.0,
        ..Default::default()
    });
    let volume = 4.0 / 3.0 * core::f32::consts::PI * 0.125;
    let floats = spawn_prop(&mut world, AssetId(1), [0.0, 2.3, 0.0], false);
    world.insert(
        floats,
        BodyDynamics {
            mass: 500.0 * volume,
            linear_damping: 0.0,
            buoyancy: Some(Buoyancy::default()),
            ..Default::default()
        },
    );
    let sinks = spawn_prop(&mut world, AssetId(2), [4.0, 2.3, 0.0], false);
    world.insert(
        sinks,
        BodyDynamics {
            mass: 500.0 * volume,
            ..Default::default()
        },
    );
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default()).with_water(water_of(&world));
    physics.init(&mut world.context());
    for n in 1..=900 {
        world.insert_resource(SimTiming {
            time: f64::from(n) * f64::from(SimTiming::TICK_DT),
            ..Default::default()
        });
        physics.step(&mut world.context());
    }
    let y = |e: Entity| world.get::<Transform>(e).unwrap().position[1];
    assert!((y(floats) - 2.0).abs() < 0.02, "{}", y(floats));
    assert!((y(sinks) - 0.5).abs() < 0.05, "{}", y(sinks));
}

// A camera a track drives has no capsule, and gets one once the track lets
// it go; a track that takes over a camera drops the capsule it had.
#[test]
fn only_a_camera_no_track_drives_is_collided_as_a_capsule() {
    use crate::components::{CameraTrack, CameraTrackArgs};
    let track = || CameraTrack::bake(CameraTrackArgs::default());

    let mut world = World::new();
    world.push(controlled_camera());
    let tracked = world.push(track());
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    assert!(physics.player.is_none());
    let bodies = physics.physics_body_count();
    physics.step(&mut world.context());
    assert_eq!(physics.physics_body_count(), bodies, "still tracked");

    world.despawn(tracked);
    physics.step(&mut world.context());
    assert!(physics.player.is_some(), "handed back");
    assert_eq!(physics.physics_body_count(), bodies + 1);

    world.push(track());
    physics.step(&mut world.context());
    assert!(physics.player.is_none(), "taken over");
    assert_eq!(physics.physics_body_count(), bodies);
}

// A track leaves the player's body unused, but still reserved: a prop spawned
// meanwhile is refused it, and the camera is collided once the track ends.
#[test]
fn a_spawn_during_a_track_leaves_the_player_its_body() {
    use crate::components::{CameraTrack, CameraTrackArgs};
    let mut world = World::new();
    world.push(controlled_camera());
    let track = world.push(CameraTrack::bake(CameraTrackArgs::default()));
    let mut physics = PhysicsSystem::new(&PhysicsConfig {
        spawn_headroom: 1,
        ..PhysicsConfig::default()
    });
    physics.init(&mut world.context());

    let fits = spawn_prop(&mut world, AssetId(1), [4.0, 6.0, 0.0], false);
    let refused = spawn_prop(&mut world, AssetId(2), [8.0, 6.0, 0.0], false);
    physics.step(&mut world.context());
    assert!(physics.props.is_tracked(fits), "the headroom is a spawn's");
    assert!(
        physics.props.is_refused(refused),
        "the player's body is not"
    );
    let body_cap = physics.body_cap;
    assert_eq!(
        physics
            .refusals
            .in_play(&world.context(), refused, body_cap),
        None,
        "the step reported it"
    );

    world.despawn(track);
    physics.step(&mut world.context());
    assert!(physics.player.is_some(), "the camera collides again");
}

// The physics never writes the pose of a camera a track drives.
#[test]
fn a_tracked_camera_keeps_the_pose_the_track_wrote() {
    use crate::components::{CameraTrack, CameraTrackArgs};
    let mut world = World::new();
    world.push(controlled_camera());
    world.push(CameraTrack::bake(CameraTrackArgs::default()));
    world.push(RigidBody::default());
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    for camera in world.context().query_mut::<Camera3D>() {
        camera.position = [3.0, 7.0, -2.0];
    }
    for _ in 0..30 {
        physics.step(&mut world.context());
    }
    let camera = world.query::<Camera3D>().next().unwrap();
    assert_eq!(
        camera.position,
        [3.0, 7.0, -2.0],
        "no gravity pulled it down"
    );
}

// Each terrain is a body of its own and none may take a prop's: with two of
// them, the last declared ball still falls.
#[test]
fn a_ball_over_several_terrains_falls() {
    use crate::components::Terrain;
    use crate::environment::terrain::TerrainGrid;
    use crate::environment::terrain::payload::TerrainPayload;
    use crate::test_support::OneSection;

    let extent = [8.0, 8.0];
    let mut section = OneSection::default();
    let locator = section.payload(
        &TerrainPayload {
            grid: TerrainGrid::new(4, extent, vec![0.0; 25]).unwrap(),
            masks: Vec::new(),
        }
        .encode(),
    );
    let mut world = World::from_payloads(Box::new(section));
    for x in [0.0, 16.0] {
        world.push(Terrain {
            center: [x, 0.0, 0.0],
            extent,
            resolution: 4,
            locator: Some(locator.clone()),
            ..Terrain::default()
        });
    }
    let ball = spawn_prop(&mut world, AssetId(1), [0.0, 3.0, 0.0], false);
    make_dynamic(&mut world, ball);

    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    assert_eq!(physics.physics_body_count(), 3, "two terrains and the ball");
    for _ in 0..30 {
        physics.step(&mut world.context());
    }
    let y = world.get::<Transform>(ball).unwrap().position[1];
    assert!(y < 2.5, "the ball falls: {y}");
}
