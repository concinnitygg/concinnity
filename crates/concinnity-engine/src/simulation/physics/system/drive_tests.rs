use super::*;
use alloc::string::String;

use crate::components::{
    Camera3D, CameraController, CameraTrackArgs, CameraTravel, FollowController, FrameInput,
    PropCollider, PropColliderShape, RollingDrive,
};
use crate::ecs::World;
use crate::environment::planet::{
    FrameRebases, LocalFrame, PlanetGravity, PlanetGroundPatch, PlanetShape, PlanetSystem, Rebase,
    ground_patch, inline_ground,
};
use crate::protocol::FrameTime;
use crate::simulation::controller::third_person::ThirdPersonSystem;
use concinnity_core::math::narrow_f32;
use concinnity_core::math::vec3::{dot, length, scale, sub};

const RADIUS: f32 = 0.5;

// A driven half-meter ball standing on the ground at `position`.
fn driven_ball(world: &mut World, position: [f32; 3]) -> Entity {
    let entity = world.push(Transform {
        position,
        ..Default::default()
    });
    world.insert(
        entity,
        Collider(PropCollider {
            shape: PropColliderShape::Ball,
            half_extents: [RADIUS; 3],
            radius: RADIUS,
            half_height: 0.0,
            layer: String::new(),
        }),
    );
    world.insert(
        entity,
        BodyDynamics {
            mass: 10.0,
            friction: 0.9,
            ..Default::default()
        },
    );
    world.insert(
        entity,
        RollingControl::new(&RollingDrive {
            acceleration: 6.0,
            max_speed: 4.0,
            jump_speed: 5.0,
            ..RollingDrive::default()
        }),
    );
    world.identify(entity, AssetId(7));
    entity
}

fn started(world: &mut World) -> PhysicsSystem {
    world.insert_resource(FrameRebases::default());
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
    physics.init(&mut world.context());
    physics
}

fn steps(physics: &mut PhysicsSystem, world: &mut World, count: usize) {
    for _ in 0..count {
        physics.step(&mut world.context());
    }
}

fn control(world: &World, entity: Entity) -> RollingControl {
    *world.get::<RollingControl>(entity).unwrap()
}

fn steer(world: &mut World, entity: Entity, heading: [f32; 3]) {
    world
        .context()
        .get_mut::<RollingControl>(entity)
        .unwrap()
        .heading = heading;
}

fn velocity(physics: &PhysicsSystem, entity: Entity) -> [f32; 3] {
    let handle = physics.props.handle_of(entity).unwrap();
    let world = physics.world.as_ref().unwrap();
    world.body_state(handle).unwrap().linear_velocity
}

// Steered along +X on level ground the ball rolls there, grounded, picking
// up speed toward the drive's top speed and not past it.
#[test]
fn a_driven_ball_rolls_along_its_heading_to_its_top_speed() {
    let mut world = World::new();
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 30);
    steer(&mut world, ball, [1.0, 0.0, 0.0]);
    steps(&mut physics, &mut world, 30);
    let v = velocity(&physics, ball);
    assert!(v[0] > 1.5, "picking up speed: {v:?}");
    assert!(v[2].abs() < 1e-3, "straight along the heading: {v:?}");
    assert!(control(&world, ball).grounded);
    steps(&mut physics, &mut world, 600);
    let top = velocity(&physics, ball)[0];
    assert!((3.0..4.05).contains(&top), "held at the top speed: {top}");
    let at = world.get::<Transform>(ball).unwrap().position;
    assert!(
        (at[1] - RADIUS).abs() < 0.03,
        "rolling, not hopping: {at:?}"
    );
}

fn tune(world: &mut World, entity: Entity, tuned: impl FnOnce(&mut RollingControl)) {
    tuned(world.context().get_mut::<RollingControl>(entity).unwrap());
}

fn height(world: &World, entity: Entity) -> f32 {
    world.get::<Transform>(entity).unwrap().position[1] - RADIUS
}

// A direction held long enough carries the ball past the drive's base top
// speed, toward the ramped one.
#[test]
fn a_held_direction_rolls_past_the_base_top_speed() {
    let mut world = World::new();
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    tune(&mut world, ball, |c| {
        c.ramp = 0.5;
        c.ramp_limit = 3.0;
    });
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 30);
    steer(&mut world, ball, [1.0, 0.0, 0.0]);
    steps(&mut physics, &mut world, 900);
    let top = velocity(&physics, ball)[0];
    assert!((8.0..12.05).contains(&top), "ramped past 4 m/s: {top}");
}

// A held jump flies the ball up ever faster; let go, the climb eases to a
// stop and gravity takes it back down to the ground.
#[test]
fn a_held_jump_climbs_and_gravity_brings_it_down() {
    let mut world = World::new();
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    tune(&mut world, ball, |c| {
        c.climb_rate = 1.0;
        c.climb_max_speed = 40.0;
    });
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 30);
    tune(&mut world, ball, |c| {
        c.jump = true;
        c.climb = true;
    });
    steps(&mut physics, &mut world, 240);
    let high = height(&world, ball);
    assert!(high > 30.0, "climbed: {high}");
    let rising = velocity(&physics, ball)[1];
    assert!(rising > 20.0, "faster as it rises: {rising}");
    assert!(!control(&world, ball).grounded);

    tune(&mut world, ball, |c| c.climb = false);
    steps(&mut physics, &mut world, 1);
    let let_go = velocity(&physics, ball)[1];
    assert!(
        let_go > 0.8 * rising && let_go < rising,
        "the climb eases off rather than halting: {let_go} of {rising}"
    );
    let mut previous = let_go;
    for _ in 0..60 {
        steps(&mut physics, &mut world, 1);
        let now = velocity(&physics, ball)[1];
        assert!(
            now < previous && previous - now < 0.3 * rising,
            "{previous} -> {now}"
        );
        previous = now;
        if now < 0.0 {
            break;
        }
    }
    assert!(
        previous < 0.0,
        "and turns into a fall within a second: {previous}"
    );
    steps(&mut physics, &mut world, 60);
    let a = velocity(&physics, ball)[1];
    steps(&mut physics, &mut world, 30);
    let gained = a - velocity(&physics, ball)[1];
    assert!(
        (9.0..10.5).contains(&gained),
        "falling under gravity alone: {gained}"
    );
    steps(&mut physics, &mut world, 900);
    assert!(
        height(&world, ball) < 0.05,
        "down: {}",
        height(&world, ball)
    );
    assert!(control(&world, ball).grounded);
}

// High in the air, holding descend flies the ball down faster than it would
// fall, slowing as it nears the ground to land about as fast as it jumps; on
// the ground it does nothing.
#[test]
fn holding_descend_flies_the_ball_down_and_lands_it_softly() {
    let mut world = World::new();
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    tune(&mut world, ball, |c| {
        c.climb_rate = 1.0;
        c.climb_max_speed = 40.0;
        c.descend = true;
    });
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 30);
    assert!(height(&world, ball) < 0.05, "nothing on the ground");
    tune(&mut world, ball, |c| {
        c.descend = false;
        c.jump = true;
        c.climb = true;
    });
    steps(&mut physics, &mut world, 240);
    tune(&mut world, ball, |c| c.climb = false);
    steps(&mut physics, &mut world, 60);
    let high = height(&world, ball);
    assert!(high > 40.0, "{high}");

    tune(&mut world, ball, |c| c.descend = true);
    steps(&mut physics, &mut world, 30);
    let diving = -velocity(&physics, ball)[1];
    assert!(diving > 30.0, "faster than a fall from rest: {diving}");
    let mut fastest_landing = 0.0f32;
    for _ in 0..600 {
        steps(&mut physics, &mut world, 1);
        if height(&world, ball) < 0.5 {
            fastest_landing = fastest_landing.max(-velocity(&physics, ball)[1]);
        }
    }
    assert!(
        height(&world, ball) < 0.05,
        "down: {}",
        height(&world, ball)
    );
    assert!(fastest_landing < 8.0, "landed softly: {fastest_landing}");
}

// Forward and a held jump fly the ball up and ahead together, about as fast
// along the ground as it climbs.
#[test]
fn forward_and_a_held_jump_fly_up_and_ahead() {
    let mut world = World::new();
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    tune(&mut world, ball, |c| {
        c.climb_rate = 1.0;
        c.climb_max_speed = 40.0;
    });
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 30);
    steer(&mut world, ball, [1.0, 0.0, 0.0]);
    tune(&mut world, ball, |c| {
        c.jump = true;
        c.climb = true;
    });
    steps(&mut physics, &mut world, 240);
    let v = velocity(&physics, ball);
    assert!(v[1] > 20.0, "climbing: {v:?}");
    assert!(v[0] > 0.6 * v[1], "and ahead: {v:?}");
    assert!(v[2].abs() < 0.1, "along the heading: {v:?}");
}

// A tapped jump is only a jump: it lands as soon as one without a climb.
#[test]
fn a_tapped_jump_does_not_fly() {
    let mut world = World::new();
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    tune(&mut world, ball, |c| c.climb_rate = 1.0);
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 30);
    tune(&mut world, ball, |c| {
        c.jump = true;
        c.climb = true;
    });
    steps(&mut physics, &mut world, 6);
    tune(&mut world, ball, |c| c.climb = false);
    let mut peak = 0.0f32;
    for _ in 0..120 {
        steps(&mut physics, &mut world, 1);
        peak = peak.max(height(&world, ball));
    }
    assert!(peak < 1.0, "an ordinary hop: {peak}");
    assert!(height(&world, ball) < 0.05);
}

// A jump leaves the ground only from it. One asked for in the air waits a
// moment for the landing and is dropped past it, and every ask is taken from
// the control as it is read.
#[test]
fn a_jump_leaves_the_ground_only_from_it() {
    let mut world = World::new();
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 30);
    world
        .context()
        .get_mut::<RollingControl>(ball)
        .unwrap()
        .jump = true;
    steps(&mut physics, &mut world, 1);
    assert!(!control(&world, ball).jump, "taken");
    assert!(
        velocity(&physics, ball)[1] > 4.0,
        "{:?}",
        velocity(&physics, ball)
    );
    // At the top of the jump, far longer than the window from the ground.
    steps(&mut physics, &mut world, 10);
    assert!(!control(&world, ball).grounded);
    world
        .context()
        .get_mut::<RollingControl>(ball)
        .unwrap()
        .jump = true;
    steps(&mut physics, &mut world, 120);
    let y = world.get::<Transform>(ball).unwrap().position[1];
    assert!(
        (y - RADIUS).abs() < 0.03,
        "dropped, not jumped on landing: {y}"
    );
    assert!(velocity(&physics, ball)[1].abs() < 0.1);
}

// Frames that run no tick keep a jump for the next tick to take; frames
// that run several take it once.
#[test]
fn a_jump_is_taken_once_however_frames_group_their_ticks() {
    let mut world = World::new();
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 30);
    world
        .context()
        .get_mut::<RollingControl>(ball)
        .unwrap()
        .jump = true;
    let frame = |ticks| SimTiming {
        ticks,
        tick_dt: SimTiming::TICK_DT,
        alpha: 1.0,
        ..Default::default()
    };
    world.insert_resource(frame(0));
    steps(&mut physics, &mut world, 2);
    assert!(velocity(&physics, ball)[1].abs() < 0.1, "no tick, no jump");
    world.insert_resource(frame(5));
    steps(&mut physics, &mut world, 1);
    let rising = velocity(&physics, ball)[1];
    assert!(rising > 2.0 && rising < 5.0, "jumped once: {rising}");
}

// A planet small enough that its ground curves within a few hundred meters.
const SHAPE: PlanetShape = PlanetShape {
    center: [0.0, -5_000.0, 0.0],
    radius: 5_000.0,
    amplitude: 0.0,
    feature_size: 100.0,
    octaves: 1,
    seed: 0,
    continents: crate::environment::planet::Continents::NONE,
    edits: None,
};

fn publish_planet(world: &mut World, frame: &LocalFrame, around: [f32; 3], revision: u64) {
    let patch = ground_patch(&SHAPE, frame, around, 64, 32.0).unwrap();
    world.insert_resource(PlanetGroundPatch { revision, patch });
    world.insert_resource(PlanetGravity {
        center: frame.to_local(SHAPE.center),
        strength: 20.0,
    });
}

fn up_of(p: [f32; 3]) -> [f32; 3] {
    let d: [f32; 3] = core::array::from_fn(|i| p[i] - narrow_f32(SHAPE.center[i]));
    let n = length(d);
    d.map(|c| c / n)
}

// On a planet's side, where up leans well off +Y, the drive rolls the ball
// along the ground toward its heading: it keeps to the surface and goes the
// way it was steered.
#[test]
fn on_a_sphere_the_drive_rolls_along_the_ground() {
    let mut world = World::new();
    // 600 m from the pole, where up leans about 7 degrees off +Y.
    let start = [600.0, 0.0, 0.0];
    let up = up_of([600.0, 0.0, 0.0]);
    let surface: [f32; 3] =
        core::array::from_fn(|i| narrow_f32(SHAPE.center[i]) + up[i] * (5_000.0 + RADIUS));
    let ball = driven_ball(&mut world, surface);
    publish_planet(&mut world, &LocalFrame::AUTHORED, start, 0);
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 30);
    // Steer along the ground away from the pole.
    let heading = [up[1], -up[0], 0.0];
    steer(&mut world, ball, heading);
    steps(&mut physics, &mut world, 90);
    let at = world.get::<Transform>(ball).unwrap().position;
    let moved: [f32; 3] = core::array::from_fn(|i| at[i] - surface[i]);
    assert!(
        dot(moved, heading) > 2.0,
        "rolled the way it was steered: {moved:?}"
    );
    assert!(moved[2].abs() < 0.05, "and not off it: {moved:?}");
    let height = length(core::array::from_fn(|i| {
        at[i] - narrow_f32(SHAPE.center[i])
    })) - 5_000.0;
    assert!((height - RADIUS).abs() < 0.05, "on the ground: {height}");
    assert!(control(&world, ball).grounded);
}

fn planet_world() -> (World, Entity) {
    let mut world = World::new();
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    publish_planet(&mut world, &LocalFrame::AUTHORED, [0.0; 3], 0);
    world.insert_resource(PlanetFrame {
        shape: SHAPE,
        frame: LocalFrame::AUTHORED,
    });
    world.add_component(crate::components::Planet::default());
    (world, ball)
}

// Over a planet a held jump climbs far out of reach of any ground below,
// measured from the planet's surface; let go, it stops climbing and falls
// back, and flying along the ground stays slow enough to come back from.
#[test]
fn over_a_planet_a_held_jump_climbs_out_and_falls_back_when_let_go() {
    let (mut world, ball) = planet_world();
    tune(&mut world, ball, |c| {
        c.climb_rate = 1.0;
        c.climb_max_speed = 2_000.0;
    });
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 30);
    tune(&mut world, ball, |c| {
        c.jump = true;
        c.climb = true;
    });
    steps(&mut physics, &mut world, 900);
    let high = height(&world, ball);
    assert!(high > 5_000.0, "out of reach of the ground: {high}");
    let rising = velocity(&physics, ball)[1];
    assert!(
        (1_500.0..2_100.0).contains(&rising),
        "at the most it climbs: {rising}"
    );

    steer(&mut world, ball, [1.0, 0.0, 0.0]);
    steps(&mut physics, &mut world, 300);
    let at = world.get::<Transform>(ball).unwrap().position;
    let up = up_of(at);
    let v = velocity(&physics, ball);
    let along = length(sub(v, scale(up, dot(v, up))));
    let distance = length(sub(at, SHAPE.center.map(narrow_f32)));
    let ceiling = 0.5 * (20.0 * distance).sqrt();
    assert!(
        along > 0.8 * ceiling && along < ceiling * 1.01,
        "{along} vs {ceiling}"
    );

    tune(&mut world, ball, |c| c.climb = false);
    steps(&mut physics, &mut world, 120);
    let at = world.get::<Transform>(ball).unwrap().position;
    let rising = dot(velocity(&physics, ball), up_of(at));
    assert!(rising < 0.0, "falling back: {rising}");
}

// High over a planet the air is thin, so a dropped ball falls faster than
// the ground's air would let it.
#[test]
fn high_over_a_planet_the_thin_air_barely_slows_a_fall() {
    let (mut world, ball) = planet_world();
    world.get_mut::<Transform>(ball).unwrap().position = [0.0, 30_000.0, 0.0];
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 600);
    let falling = -velocity(&physics, ball)[1];
    let seconds = 600.0 * SimTiming::TICK_DT;
    let thick: f32 = 20.0 / 0.05 * (1.0 - concinnity_core::math::exp(-0.05 * seconds));
    assert!(
        falling > thick + 0.75 * (20.0 * seconds - thick),
        "{falling} vs {thick}"
    );
    assert!(
        falling < 20.0 * seconds + 0.1,
        "no faster than free fall: {falling}"
    );
}

// A frame move turns a heading set before it with the frame, so the ball
// keeps rolling the same way over the ground.
#[test]
fn a_frame_move_turns_the_heading_with_the_frame() {
    let mut world = World::new();
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    let mut physics = started(&mut world);
    steer(&mut world, ball, [1.0, 0.0, 0.0]);
    let half = 0.3_f32.to_radians() * 0.5;
    let rebase = Rebase {
        rotation: [0.0, 0.0, half.sin(), half.cos()],
        translation: [0.0; 3],
    };
    let mut rebases = FrameRebases::default();
    rebases.push(rebase);
    world.insert_resource(rebases);
    steps(&mut physics, &mut world, 1);
    let heading = control(&world, ball).heading;
    let expected = rebase.apply_vector([1.0, 0.0, 0.0]);
    assert!(
        (0..3).all(|i| (heading[i] - expected[i]).abs() < 1e-6),
        "{heading:?}"
    );
}

// A body a camera track carries follows the track kinematically: gravity
// does not pull it off the path, no drive steers it, and it pushes what it
// runs into. Released, it is simulated again at the speed it was carried.
#[test]
fn a_tracked_subject_moves_kinematically_with_the_track() {
    use crate::simulation::camera::track::CameraTrackSystem;
    let mut world = World::new();
    world.push(Camera3D::bake(crate::components::cook::Camera3D {
        position: [0.0, 5.0, 6.0],
        controller: None,
        ..Default::default()
    }));
    let ball = driven_ball(&mut world, [0.0, 3.0, 0.0]);
    steer(&mut world, ball, [0.0, 0.0, 1.0]);
    let track = CameraTrack::bake(CameraTrackArgs {
        travel: alloc::vec![CameraTravel {
            direction: [1.0, 0.0, 0.0],
            distance: 6.0,
            speed: 3.0,
            ..Default::default()
        }],
        subject: Some(crate::ecs::Ref::new(AssetId(7))),
        ..Default::default()
    });
    let mut tracking = CameraTrackSystem::new(&track);
    let track_entity = world.push(track);
    let mut physics = started(&mut world);
    tracking.init(&mut world.context());
    for _ in 0..60 {
        physics.step(&mut world.context());
        tracking.step(&mut world.context());
    }
    let handle = physics.props.handle_of(ball).unwrap();
    let sim = physics.world.as_ref().unwrap();
    assert_eq!(sim.is_kinematic(handle), Some(true));
    let (at, _) = sim.body_pose(handle).unwrap();
    assert!(
        (at[0] - 3.0).abs() < 0.1,
        "a second along the track: {at:?}"
    );
    assert!((at[1] - 3.0).abs() < 1e-4 && at[2].abs() < 1e-4, "{at:?}");

    world.despawn(track_entity);
    physics.step(&mut world.context());
    let sim = physics.world.as_ref().unwrap();
    assert_eq!(sim.is_kinematic(handle), Some(false));
    let v = velocity(&physics, ball);
    assert!(
        (v[0] - 3.0).abs() < 0.3,
        "launched at the track's speed: {v:?}"
    );
}

// Held through a hop at the top speed, the drive winds up no spin in the
// air, so the ball lands no faster than the top speed.
#[test]
fn spin_wound_up_in_the_air_does_not_land_past_the_top_speed() {
    let mut world = World::new();
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 30);
    steer(&mut world, ball, [1.0, 0.0, 0.0]);
    steps(&mut physics, &mut world, 600);
    world
        .context()
        .get_mut::<RollingControl>(ball)
        .unwrap()
        .jump = true;
    let mut fastest = 0.0_f32;
    for _ in 0..240 {
        steps(&mut physics, &mut world, 1);
        let v = velocity(&physics, ball);
        fastest = fastest.max(length([v[0], 0.0, v[2]]));
    }
    assert!(!control(&world, ball).jump);
    assert!(
        fastest < 4.0 * 1.03,
        "landed at {fastest} past the top speed"
    );
}

// A second press just after leaving the ground cannot double the jump: the
// contact it left no longer holds it up, and a jump only ever brings the
// speed away from the ground up to the jump speed.
#[test]
fn a_second_press_cannot_double_a_jump() {
    let mut world = World::new();
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    let mut physics = started(&mut world);
    steps(&mut physics, &mut world, 30);
    for _ in 0..3 {
        world
            .context()
            .get_mut::<RollingControl>(ball)
            .unwrap()
            .jump = true;
        steps(&mut physics, &mut world, 1);
    }
    let up = velocity(&physics, ball)[1];
    assert!(up <= 5.0 + 1e-3, "rising at {up}, past the jump speed");
    // One jump, then three ticks of gravity.
    assert!(up > 3.9, "{up}");
}

// A world whose camera track carries the driven ball, run with its track
// system; `parented` hangs the ball under another entity, which the track
// refuses.
fn tracked_world(
    parented: bool,
) -> (
    World,
    PhysicsSystem,
    crate::simulation::camera::track::CameraTrackSystem,
    Entity,
    Entity,
) {
    use crate::simulation::camera::track::CameraTrackSystem;
    let mut world = World::new();
    world.push(Camera3D::bake(crate::components::cook::Camera3D {
        position: [0.0, 5.0, 6.0],
        controller: None,
        ..Default::default()
    }));
    let ball = driven_ball(&mut world, [0.0, 3.0, 0.0]);
    if parented {
        let parent = world.push(Transform::default());
        world.insert(ball, crate::components::Parent(parent));
    }
    let track = CameraTrack::bake(CameraTrackArgs {
        travel: alloc::vec![CameraTravel {
            direction: [1.0, 0.0, 0.0],
            distance: 6.0,
            speed: 3.0,
            ..Default::default()
        }],
        subject: Some(crate::ecs::Ref::new(AssetId(7))),
        ..Default::default()
    });
    let mut tracking = CameraTrackSystem::new(&track);
    let track_entity = world.push(track);
    let physics = started(&mut world);
    tracking.init(&mut world.context());
    (world, physics, tracking, ball, track_entity)
}

// Frames that run no tick leave a posed body where it was; the next frame
// moves it on from there, never back, and it reaches each pose its owner
// set by the frame's last tick.
#[test]
fn a_posed_body_moves_on_only_from_where_it_got_to() {
    let (mut world, mut physics, mut tracking, ball, _) = tracked_world(false);
    let handle = physics.props.handle_of(ball).unwrap();
    let frame = |ticks| SimTiming {
        ticks,
        tick_dt: SimTiming::TICK_DT,
        alpha: 1.0,
        ..Default::default()
    };
    let mut last_x = 0.0_f32;
    for ticks in [1, 0, 0, 3, 1, 0, 2, 1, 1, 0, 4]
        .into_iter()
        .cycle()
        .take(60)
    {
        world.insert_resource(frame(ticks));
        physics.step(&mut world.context());
        let x = physics.world.as_ref().unwrap().body_pose(handle).unwrap().0[0];
        assert!(x >= last_x - 1e-5, "moved back from {last_x} to {x}");
        if ticks > 0 {
            let owned = world.get::<Transform>(ball).unwrap().position[0];
            assert!((x - owned).abs() < 1e-4, "{x} short of {owned}");
        }
        last_x = x;
        tracking.step(&mut world.context());
    }
}

// A jump asked of a body the track holds is dropped, not fired when the
// track lets go.
#[test]
fn a_jump_asked_while_posed_is_dropped() {
    let (mut world, mut physics, mut tracking, ball, track) = tracked_world(false);
    for _ in 0..10 {
        physics.step(&mut world.context());
        tracking.step(&mut world.context());
    }
    world
        .context()
        .get_mut::<RollingControl>(ball)
        .unwrap()
        .jump = true;
    physics.step(&mut world.context());
    assert!(!control(&world, ball).jump);
    world.despawn(track);
    steps(&mut physics, &mut world, 2);
    assert!(velocity(&physics, ball)[1] < 0.0, "falling, not jumping");
}

// A subject the track refuses keeps its own body: it is never posed, so it
// is not left kinematic with nothing posing it.
#[test]
fn a_subject_the_track_refuses_stays_dynamic() {
    let (mut world, mut physics, mut tracking, ball, _) = tracked_world(true);
    for _ in 0..10 {
        physics.step(&mut world.context());
        tracking.step(&mut world.context());
    }
    let handle = physics.props.handle_of(ball).unwrap();
    let sim = physics.world.as_ref().unwrap();
    assert_eq!(sim.is_kinematic(handle), Some(false));
    assert!(velocity(&physics, ball)[1] < -1.0, "it falls");
}

// A scripted roll over the planet's ground: west, then a jump turning north,
// then half throttle south, then towed east.
fn scripted_roll(world: &mut World) -> Entity {
    let ball = driven_ball(world, [0.0, RADIUS, 0.0]);
    let key = |seconds, heading_deg, throttle, jump| crate::components::DriveKey {
        seconds,
        heading_deg,
        throttle,
        sprint: true,
        jump,
        pace: 0.0,
    };
    world.insert(
        ball,
        crate::components::DriveScript::new(
            &[
                key(0.5, 270.0, 1.0, false),
                key(2.0, 0.0, 1.0, true),
                key(4.0, 180.0, 0.5, false),
                crate::components::DriveKey {
                    pace: 6.0,
                    ..key(5.0, 90.0, 1.0, false)
                },
            ],
            0.0,
        ),
    );
    ball
}

// The scripted ball's body after `frames`, each running that many ticks, on a
// planet patch, and the sim clock the frames reached.
fn roll_with(frames: &[u32]) -> ([f32; 3], [f32; 4], [f32; 3]) {
    let mut world = World::new();
    publish_planet(&mut world, &LocalFrame::AUTHORED, [0.0; 3], 0);
    let ball = scripted_roll(&mut world);
    let mut physics = started(&mut world);
    let mut time = 0.0_f64;
    for &ticks in frames {
        time += f64::from(ticks) * f64::from(SimTiming::TICK_DT);
        world.insert_resource(SimTiming {
            ticks,
            tick_dt: SimTiming::TICK_DT,
            alpha: 0.5,
            time,
        });
        physics.step(&mut world.context());
    }
    let handle = physics.props.handle_of(ball).unwrap();
    let state = physics.world.as_ref().unwrap().body_state(handle).unwrap();
    (state.position, state.rotation, state.linear_velocity)
}

// The script is read at each tick's own moment, so the roll lands on exactly
// the same state however frames group the ticks, and run after run.
#[test]
fn a_scripted_roll_repeats_exactly_however_ticks_are_grouped() {
    let even = [1; 360];
    let mut lumpy = Vec::new();
    let mut sum = 0;
    for ticks in [0, 2, 3, 1, 0, 4, 2].into_iter().cycle() {
        if sum == 360 {
            break;
        }
        let ticks = ticks.min(360 - sum);
        sum += ticks;
        lumpy.push(ticks);
    }
    assert_eq!(lumpy.iter().sum::<u32>(), 360);
    let a = roll_with(&even);
    assert_eq!(a, roll_with(&even), "the same run twice");
    assert_eq!(a, roll_with(&lumpy), "ticks grouped differently");
    // And it went somewhere: west, a hop, north, south, then east.
    assert!(length([a.0[0], 0.0, a.0[2]]) > 3.0, "{:?}", a.0);
}

// The planet example's marble, its drive and its follow camera, the ramp
// hurried so a short run reaches the top speed, on a planet whose ground and
// frame the planet system moves along.
struct PlanetDrive {
    world: World,
    planet: PlanetSystem,
    physics: PhysicsSystem,
    follow: ThirdPersonSystem,
    ball: Entity,
}

// Radians the camera turns for each unit the mouse moves.
const LOOK: f32 = 0.01;

impl PlanetDrive {
    fn smooth() -> Self {
        Self::on(crate::components::Planet {
            octaves: 1,
            amplitude: 0.0,
            ..Default::default()
        })
    }

    fn hilly() -> Self {
        Self::on(crate::components::Planet::default())
    }

    fn on(planet: crate::components::Planet) -> Self {
        let mut world = World::new();
        let ground = narrow_f32(planet.shape().height([0.0, 1.0, 0.0]));
        let ball = driven_ball(&mut world, [0.0, ground + RADIUS, 0.0]);
        *world.context().get_mut::<BodyDynamics>(ball).unwrap() = BodyDynamics {
            mass: 600.0,
            friction: 0.9,
            rolling_resistance: 0.04,
            angular_damping: 0.3,
            ..Default::default()
        };
        tune(&mut world, ball, |c| {
            *c = RollingControl::new(&RollingDrive {
                acceleration: 8.0,
                max_speed: 10.0,
                sprint_multiplier: 1.8,
                jump_speed: 6.0,
                ramp: 2.0,
                ramp_limit: 10.0,
                climb_rate: 1.0,
                climb_max_speed: 10_000.0,
                ..RollingDrive::default()
            });
        });
        let controller = CameraController {
            mouse_sensitivity: LOOK,
            follow: Some(FollowController {
                prop: Some(crate::ecs::Ref::new(AssetId(7))),
                distance: 6.0,
                height: 1.2,
                lag_seconds: 0.05,
                ..Default::default()
            }),
            ..Default::default()
        };
        world.push(Camera3D::bake(crate::components::cook::Camera3D {
            position: [0.0, ground + 2.0, 6.0],
            ..Default::default()
        }));
        world.push(planet.clone());
        world.push(FrameInput::default());
        world.insert_resource(FrameTime {
            dt: SimTiming::TICK_DT,
            elapsed: 0.0,
        });
        let mut planet = PlanetSystem::new(planet, inline_ground);
        planet.init(&mut world.context());
        let mut physics = PhysicsSystem::new(&PhysicsConfig::default());
        physics.init(&mut world.context());
        let mut follow = ThirdPersonSystem::new(&controller);
        follow.init(&mut world.context());
        let mut drive = Self {
            world,
            planet,
            physics,
            follow,
            ball,
        };
        drive.run(30, &FrameInput::default());
        drive
    }

    // Run `ticks`, one a frame, holding `input`, and return the fastest the
    // ball went along the ground, failing if it is ever held for want of
    // ground.
    fn run(&mut self, ticks: usize, input: &FrameInput) -> f32 {
        let handle = self.physics.props.handle_of(self.ball).unwrap();
        let mut fastest = 0.0_f32;
        for tick in 0..ticks {
            for held in self.world.context().query_mut::<FrameInput>() {
                held.clone_from(input);
            }
            self.planet.step(&mut self.world.context());
            steps(&mut self.physics, &mut self.world, 1);
            assert!(
                !self.physics.off_ground.is_held(handle),
                "held at tick {tick}, fastest {fastest} m/s"
            );
            self.follow.step(&mut self.world.context());
            let v = velocity(&self.physics, self.ball);
            fastest = fastest.max(v[0].hypot(v[2]));
        }
        fastest
    }

    fn height(&self) -> f32 {
        let at = self.world.get::<Transform>(self.ball).unwrap().position;
        let planet = self.world.resource::<PlanetFrame>().unwrap();
        planet.height_over_ground(at) - RADIUS
    }
}

fn sprinting() -> FrameInput {
    FrameInput {
        forward: true,
        sprint: true,
        ..Default::default()
    }
}

// Sprinting at full ramp, the ball never outruns the ground built ahead of it,
// through moves of the frame and after it is let go.
#[test]
fn a_ball_at_top_speed_stays_on_the_planets_moving_ground() {
    let mut drive = PlanetDrive::smooth();
    let fastest = drive.run(900, &sprinting());
    assert!(fastest > 115.0, "{fastest}");
    assert!(drive.world.resource::<FrameRebases>().unwrap().count() > 0);
    drive.run(120, &FrameInput::default());
}

// The camera whipped half way around the rolling ball and back, over and over,
// is not mistaken for the ball going anywhere.
#[test]
fn a_swinging_camera_leaves_the_planets_ground_under_the_ball() {
    let mut drive = PlanetDrive::smooth();
    drive.run(600, &sprinting());
    let swing = |radians: f32| FrameInput {
        mouse_dx: radians / LOOK,
        ..Default::default()
    };
    for _ in 0..30 {
        drive.run(3, &swing(core::f32::consts::FRAC_PI_3));
        drive.run(4, &swing(0.0));
        drive.run(3, &swing(-core::f32::consts::FRAC_PI_3));
    }
}

// Flown up and ahead for `ticks`, then down again still going over `speed` along
// the ground, the ball finds ground wherever it lands and does not sink into it.
fn fly_and_land(mut drive: PlanetDrive, ticks: usize, speed: f32) {
    let climbing = FrameInput {
        jump: true,
        jump_held: true,
        ..sprinting()
    };
    drive.run(1, &climbing);
    drive.run(
        ticks,
        &FrameInput {
            jump: false,
            ..climbing
        },
    );
    let descending = FrameInput {
        descend: true,
        ..sprinting()
    };
    let (mut fastest, mut lowest) = (0.0_f32, f32::INFINITY);
    for _ in 0..500 {
        fastest = fastest.max(drive.run(1, &descending));
        lowest = lowest.min(drive.height());
    }
    assert!(fastest > speed, "{fastest}");
    assert!((-0.15..0.05).contains(&lowest), "down: {lowest}");
}

#[test]
fn a_fast_flight_lands_on_the_planets_moving_ground() {
    fly_and_land(PlanetDrive::smooth(), 330, 150.0);
    fly_and_land(PlanetDrive::smooth(), 400, 400.0);
    fly_and_land(PlanetDrive::smooth(), 600, 500.0);
}

// This climb comes down skimming the slopes at speed, where a ball held back
// falls behind the ground built ahead of it.
#[test]
fn a_fast_flight_lands_on_hills() {
    fly_and_land(PlanetDrive::hilly(), 600, 300.0);
}

// A body a track picks up mid-roll stays simulated until then and becomes
// kinematic from then, without jumping.
#[test]
fn a_rolling_body_turns_kinematic_where_the_track_picks_it_up() {
    use crate::simulation::camera::track::CameraTrackSystem;
    let mut world = World::new();
    world.push(Camera3D::bake(crate::components::cook::Camera3D {
        position: [0.0, 3.0, 6.0],
        controller: None,
        ..Default::default()
    }));
    let ball = driven_ball(&mut world, [0.0, RADIUS, 0.0]);
    world.insert(
        ball,
        crate::components::DriveScript::new(
            &[crate::components::DriveKey {
                heading_deg: 90.0,
                ..Default::default()
            }],
            0.0,
        ),
    );
    let track = CameraTrack::bake(CameraTrackArgs {
        travel: alloc::vec![CameraTravel {
            direction: [1.0, 0.0, 0.0],
            distance: 60.0,
            speed: 6.0,
            ..Default::default()
        }],
        subject: Some(crate::ecs::Ref::new(AssetId(7))),
        carry_from_seconds: 2.0,
        ..Default::default()
    });
    let mut tracking = CameraTrackSystem::new(&track);
    world.push(track);
    let mut physics = started(&mut world);
    tracking.init(&mut world.context());
    let handle = physics.props.handle_of(ball).unwrap();
    let mut last = world.get::<Transform>(ball).unwrap().position;
    let mut kinematic_from = None;
    for frame in 0..240 {
        world.insert_resource(SimTiming {
            ticks: 1,
            tick_dt: SimTiming::TICK_DT,
            alpha: 1.0,
            time: f64::from(frame + 1) * f64::from(SimTiming::TICK_DT),
        });
        physics.step(&mut world.context());
        tracking.step(&mut world.context());
        let sim = physics.world.as_ref().unwrap();
        if kinematic_from.is_none() && sim.is_kinematic(handle) == Some(true) {
            kinematic_from = Some(frame);
        }
        let at = world.get::<Transform>(ball).unwrap().position;
        assert!(length(sub(at, last)) < 0.25, "jumped at frame {frame}");
        last = at;
    }
    let from = kinematic_from.expect("picked up");
    assert!((119..=122).contains(&from), "kinematic from frame {from}");
}

// The height of the towing tests' water, clear of the floor beneath.
const SEA: f32 = 5.0;

// A floating ball towed east at `pace` from a second in, through water at
// `SEA` with `waves`: its velocity two seconds into the tow and eight, how
// high over the water it sat then, and the least and most of it under water
// from six seconds on.
fn towed(
    pace: f32,
    waves: Vec<crate::components::WaterWave>,
) -> ([f32; 3], [f32; 3], f32, [f32; 2]) {
    use crate::components::{Buoyancy, DriveKey, DriveScript, WaterSurface};
    let mut world = World::new();
    world.push(WaterSurface {
        center: [0.0, SEA, 0.0],
        extent: [100.0, 100.0],
        depth_meters: 4.0,
        density: 1000.0,
        waves,
        ..Default::default()
    });
    let ball = driven_ball(&mut world, [-80.0, SEA, 0.0]);
    if let Some(body) = world.context().get_mut::<BodyDynamics>(ball) {
        body.mass = 250.0;
        body.buoyancy = Some(Buoyancy {
            linear_drag: 3.0,
            angular_drag: 3.0,
        });
    }
    world.insert(
        ball,
        DriveScript::new(
            &[DriveKey {
                seconds: 1.0,
                heading_deg: 90.0,
                pace,
                ..DriveKey::default()
            }],
            0.0,
        ),
    );
    world.insert_resource(FrameRebases::default());
    let mut physics = PhysicsSystem::new(&PhysicsConfig::default()).with_water(water_of(&world));
    physics.init(&mut world.context());
    let mut under = [1.0f32, 0.0];
    let mut early = [0.0; 3];
    for n in 1..540u32 {
        world.insert_resource(SimTiming {
            time: f64::from(n) * f64::from(SimTiming::TICK_DT),
            ..Default::default()
        });
        physics.step(&mut world.context());
        if n == 180 {
            early = velocity(&physics, ball);
        }
        if n >= 360 {
            let share = control(&world, ball).afloat;
            under = [under[0].min(share), under[1].max(share)];
        }
    }
    let y = world.get::<Transform>(ball).unwrap().position[1] - SEA;
    (early, velocity(&physics, ball), y, under)
}

// A pace tows a floating ball up to it through still water at the tow's
// steady rate, against the water's drag, along the key's heading, while the
// water still holds it up.
#[test]
fn a_pace_tows_a_floating_ball_up_to_speed() {
    let pace = 12.0;
    let (early, v, y, _) = towed(pace, Vec::new());
    assert!((4.0..8.0).contains(&early[0]), "{early:?}");
    assert!((v[0] - pace).abs() < 1.0, "{v:?}");
    assert!(v[2].abs() < 0.2, "{v:?}");
    assert!(y.abs() < RADIUS, "{y}");
}

// Towed fast across a swell whose crests pass at the ball's own heave beat,
// it rides the swell without leaping clear or going under.
#[test]
fn a_towed_ball_rides_a_swell_without_leaping() {
    let swell = crate::components::WaterWave {
        amplitude: 0.5,
        wavelength: 20.0,
        direction: [1.0, 0.0],
        ..Default::default()
    };
    let (_, v, _, under) = towed(14.0, alloc::vec![swell]);
    assert!((v[0] - 14.0).abs() < 1.5, "{v:?}");
    assert!(under[0] > 0.2 && under[1] < 0.98, "{under:?}");
}
