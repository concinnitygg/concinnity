// BehaviorSystem unit tests against a bare World with synthetic dt.
// Persistence runs through an in-memory store.

use crate::ecs::{Ref, World, asset_id::AssetId};

use crate::protocol::{ExecutionTrace, TraceEvent, TracePaths, TraceStep, TraceVal};

use crate::schedule::HEADLESS_SYSTEMS;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use concinnity_core::fanout::FanOutTiming;
use std::sync::{Arc, Mutex};

use super::*;
use crate::components::{
    Behavior, BehaviorExpr, BehaviorLiteral, BehaviorLocal, BehaviorNode, BehaviorQuery, Collider,
    DespawnRequest, EntityTarget, PropCollider, PropInstance, SpawnRequest, StoryCommand,
    StoryPlayback, Transform, VariableDecl, VisibilityRequest,
};

use super::test_world::world_with;

fn system(world: &mut World) -> BehaviorSystem {
    let mut sys = BehaviorSystem::new();
    sys.init(&mut world.context());
    sys
}

// Resolve one tag set through the production fill-in-place path.
fn entities_matching(ctx: &PipelineContext<'_>, tags: &[u8]) -> Vec<Entity> {
    let mut scratch = Vec::new();
    let mut out = Vec::new();
    BehaviorSystem::entities_matching_into(ctx, tags, &mut scratch, &mut out);
    out
}

// Simulated time accumulated by `tick`, kept in the world it ticks.
struct Elapsed(f32);

// Drive one tick with an explicit dt.
fn tick(sys: &mut BehaviorSystem, world: &mut World, dt: f32) {
    let elapsed = world.remove_resource::<Elapsed>().map_or(0.0, |e| e.0) + dt;
    world.insert_resource(Elapsed(elapsed));
    sys.tick(&mut world.context(), dt, elapsed);
}

// A prop's entity as it exists from the first tick: decomposition drains the
// authored Prop and leaves the PropInstance marker in its place, which is what
// a behavior scoped to "Prop" resolves against.
fn spawn_prop(world: &mut World, position: [f32; 3]) -> Entity {
    let entity = world.push(PropInstance);
    world.insert(
        entity,
        Transform {
            position,
            rotation_deg: [0.0; 3],
            scale: [1.0; 3],
        },
    );
    entity
}

fn set_var(var: &str, value: i32, add: bool) -> BehaviorNode {
    BehaviorNode::Set {
        var: var.to_string(),
        value: BehaviorExpr::Int(value),
        add,
    }
}

// The integer reading of a world variable, for the many tests that count.
fn var(sys: &BehaviorSystem, name: &str) -> i32 {
    match var_val(sys, name) {
        Val::Int(i) => i,
        other => panic!("variable '{name}' is {other:?}, not an int"),
    }
}

fn var_val(sys: &BehaviorSystem, name: &str) -> Val {
    sys.var_table
        .slot_of(name)
        .and_then(|s| sys.vars.get(s as usize))
        .copied()
        .unwrap_or(Val::Int(0))
}

fn count<E: 'static>(world: &mut World, cursor: &mut EventCursor) -> usize {
    world
        .context()
        .events::<E>()
        .map_or(0, |e| e.read(cursor).count())
}

#[test]
fn start_fires_once_and_writes_a_variable() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Start,
        body: vec![set_var("visits", 1, true)],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "visits"), 1);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "visits"), 1, "start fires exactly once");
}

#[test]
fn tick_source_fires_every_tick() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        body: vec![set_var("n", 1, true)],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    for _ in 0..3 {
        tick(&mut sys, &mut world, 0.016);
    }
    assert_eq!(var(&sys, "n"), 3);
}

#[test]
fn a_scoped_behavior_runs_once_per_matching_entity() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        scope: vec!["Prop".into()],
        body: vec![set_var("seen", 1, true)],
        ..Default::default()
    }]);
    spawn_prop(&mut world, [0.0; 3]);
    spawn_prop(&mut world, [1.0, 0.0, 0.0]);
    spawn_prop(&mut world, [2.0, 0.0, 0.0]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "seen"), 3, "one run per Prop");
}

#[test]
fn locals_are_per_entity() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        scope: vec!["Prop".into()],
        locals: vec![BehaviorLocal {
            name: "count".into(),
            value: BehaviorLiteral::Int(0),
        }],
        body: vec![BehaviorNode::SetLocal {
            local: "count".into(),
            value: BehaviorExpr::Int(1),
            add: true,
        }],
        ..Default::default()
    }]);
    spawn_prop(&mut world, [0.0; 3]);
    spawn_prop(&mut world, [1.0, 0.0, 0.0]);
    let mut sys = system(&mut world);

    for _ in 0..4 {
        tick(&mut sys, &mut world, 0.016);
    }
    let locals: Vec<Val> = sys.instances[0].iter().map(|i| i.locals[0]).collect();
    assert_eq!(
        locals,
        vec![Val::Int(4), Val::Int(4)],
        "each entity counts independently"
    );
}

#[test]
fn self_moves_only_its_own_entity() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        scope: vec!["Prop".into()],
        body: vec![BehaviorNode::SetTransform {
            entity: BehaviorExpr::SelfEntity,
            position: Some(BehaviorExpr::Add(
                Box::new(BehaviorExpr::Position(Box::new(BehaviorExpr::SelfEntity))),
                Box::new(BehaviorExpr::Vec3([1.0, 0.0, 0.0])),
            )),
            rotation_deg: None,
            scale: None,
            cut: false,
        }],
        ..Default::default()
    }]);
    let a = spawn_prop(&mut world, [0.0; 3]);
    let b = spawn_prop(&mut world, [10.0, 0.0, 0.0]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    let ctx = world.context();
    assert_eq!(ctx.get::<Transform>(a).unwrap().position, [1.0, 0.0, 0.0]);
    assert_eq!(ctx.get::<Transform>(b).unwrap().position, [11.0, 0.0, 0.0]);
}

// Every node in a tick starts from the same reads, so each writes only the parts
// it names and the last write of a part wins.
#[test]
fn transform_writes_in_one_tick_keep_each_others_parts() {
    let vec3 = |v| Some(BehaviorExpr::Vec3(v));
    let write = |position, rotation_deg, scale| BehaviorNode::SetTransform {
        entity: BehaviorExpr::SelfEntity,
        position,
        rotation_deg,
        scale,
        cut: false,
    };
    let rule = |body| Behavior {
        on: BehaviorSource::Tick,
        scope: vec!["Prop".into()],
        body,
        ..Default::default()
    };
    let mut world = world_with(vec![
        rule(vec![
            write(vec3([1.0; 3]), None, None),
            write(None, vec3([0.0, 90.0, 0.0]), None),
        ]),
        rule(vec![write(vec3([2.0; 3]), None, vec3([3.0; 3]))]),
    ]);
    let prop = spawn_prop(&mut world, [0.0; 3]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    let placed = *world.context().get::<Transform>(prop).unwrap();
    assert_eq!(
        (placed.position, placed.rotation_deg, placed.scale),
        ([2.0; 3], [0.0, 90.0, 0.0], [3.0; 3]),
    );
}

#[test]
fn a_query_counts_matching_entities() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        queries: vec![BehaviorQuery {
            name: "props".into(),
            has: vec!["Prop".into()],
        }],
        body: vec![BehaviorNode::Set {
            var: "n".into(),
            value: BehaviorExpr::Count("props".into()),
            add: false,
        }],
        ..Default::default()
    }]);
    spawn_prop(&mut world, [0.0; 3]);
    spawn_prop(&mut world, [1.0, 0.0, 0.0]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "n"), 2);
}

#[test]
fn for_each_binds_every_queried_entity() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        queries: vec![BehaviorQuery {
            name: "props".into(),
            has: vec!["Prop".into()],
        }],
        body: vec![BehaviorNode::ForEach {
            query: "props".into(),
            bind: "e".into(),
            body: vec![BehaviorNode::SetTransform {
                entity: BehaviorExpr::Bind("e".into()),
                position: Some(BehaviorExpr::Vec3([5.0, 0.0, 0.0])),
                rotation_deg: None,
                scale: None,
                cut: false,
            }],
        }],
        ..Default::default()
    }]);
    let a = spawn_prop(&mut world, [0.0; 3]);
    let b = spawn_prop(&mut world, [1.0, 0.0, 0.0]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    let ctx = world.context();
    assert_eq!(ctx.get::<Transform>(a).unwrap().position, [5.0, 0.0, 0.0]);
    assert_eq!(ctx.get::<Transform>(b).unwrap().position, [5.0, 0.0, 0.0]);
}

#[test]
fn distance_gates_a_condition() {
    // Fires only while the two props are closer than 5 units.
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        queries: vec![BehaviorQuery {
            name: "props".into(),
            has: vec!["Prop".into()],
        }],
        body: vec![
            BehaviorNode::Let {
                name: "first".into(),
                value: BehaviorExpr::First("props".into()),
            },
            BehaviorNode::If {
                cond: BehaviorExpr::Lt(
                    Box::new(BehaviorExpr::Distance(
                        Box::new(BehaviorExpr::Bind("first".into())),
                        Box::new(BehaviorExpr::Named(Some(Ref::new(AssetId(7))))),
                    )),
                    Box::new(BehaviorExpr::Float(5.0)),
                ),
                then: vec![set_var("near", 1, false)],
                otherwise: vec![set_var("near", 0, false)],
            },
        ],
        ..Default::default()
    }]);
    let near = spawn_prop(&mut world, [0.0; 3]);
    let far = spawn_prop(&mut world, [100.0, 0.0, 0.0]);
    world.context().identify(far, AssetId(7));
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "near"), 0, "100 units apart is not near");

    world.get_mut::<Transform>(near).unwrap().position = [98.0, 0.0, 0.0];
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "near"), 1);
}

#[test]
fn despawn_of_self_addresses_the_entity_not_a_name() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        scope: vec!["Prop".into()],
        body: vec![BehaviorNode::Despawn {
            target: BehaviorExpr::SelfEntity,
        }],
        ..Default::default()
    }]);
    let entity = spawn_prop(&mut world, [0.0; 3]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    let mut cursor = EventCursor::default();
    let requests: Vec<EntityTarget> = world
        .context()
        .events::<DespawnRequest>()
        .map_or_default(|e| e.read(&mut cursor).map(|r| r.target).collect());
    assert_eq!(requests, vec![EntityTarget::Entity(entity)]);
}

#[test]
fn a_timer_fires_on_its_interval() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Timer {
            interval: 1.0,
            repeat: true,
        },
        body: vec![set_var("ticks", 1, true)],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.5);
    assert_eq!(var(&sys, "ticks"), 0);
    tick(&mut sys, &mut world, 0.6);
    assert_eq!(var(&sys, "ticks"), 1);
    tick(&mut sys, &mut world, 1.0);
    assert_eq!(var(&sys, "ticks"), 2);
}

#[test]
fn a_delay_postpones_the_body() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Start,
        delay: 1.0,
        body: vec![set_var("late", 1, false)],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "late"), 0, "the delay has not elapsed");
    tick(&mut sys, &mut world, 1.5);
    assert_eq!(var(&sys, "late"), 1);
}

// Runs due on one tick apply in the order they were scheduled, so the last
// write to a shared variable is the last scheduled run's.
#[test]
fn delayed_runs_due_together_keep_their_order() {
    let delayed = |value| Behavior {
        on: BehaviorSource::Start,
        delay: 1.0,
        body: vec![set_var("last", value, false)],
        ..Default::default()
    };
    let mut world = world_with(vec![delayed(1), delayed(2), delayed(3)]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    tick(&mut sys, &mut world, 1.5);
    assert_eq!(var(&sys, "last"), 3);
}

// An `after` block runs once, later, and the nodes beside it run now.
#[test]
fn an_after_block_runs_once_the_wait_elapses() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Start,
        body: vec![
            set_var("now", 1, false),
            BehaviorNode::After {
                seconds: BehaviorExpr::Float(1.0),
                body: vec![set_var("later", 1, false)],
            },
        ],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "now"), 1, "the body ran past the deferral");
    assert_eq!(var(&sys, "later"), 0, "the wait has not elapsed");

    tick(&mut sys, &mut world, 1.5);
    assert_eq!(var(&sys, "later"), 1);

    // Once run, the block is spent: a `start` behavior does not fire again, so
    // nothing re-queues it.
    tick(&mut sys, &mut world, 1.5);
    assert_eq!(var(&sys, "later"), 1);
}

// The block resumes on the frame its node captured, so a name bound before the
// wait still reads after it. This is what makes `after` usable inside a
// `for_each`: each deferral keeps the entity it was reached with.
#[test]
fn a_deferred_block_keeps_the_bindings_it_was_reached_with() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Start,
        body: vec![
            BehaviorNode::Let {
                name: "amount".to_string(),
                value: BehaviorExpr::Int(7),
            },
            BehaviorNode::After {
                seconds: BehaviorExpr::Float(1.0),
                body: vec![BehaviorNode::Set {
                    var: "carried".to_string(),
                    value: BehaviorExpr::Bind("amount".to_string()),
                    add: false,
                }],
            },
        ],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "carried"), 0);
    tick(&mut sys, &mut world, 1.5);
    assert_eq!(var(&sys, "carried"), 7);
}

// Two deferrals from one tick each keep their own frame rather than sharing
// the last one's.
#[test]
fn each_deferral_keeps_its_own_frame() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        once: true,
        body: vec![
            BehaviorNode::Let {
                name: "n".to_string(),
                value: BehaviorExpr::Int(1),
            },
            BehaviorNode::After {
                seconds: BehaviorExpr::Float(1.0),
                body: vec![BehaviorNode::Set {
                    var: "total".to_string(),
                    value: BehaviorExpr::Bind("n".to_string()),
                    add: true,
                }],
            },
            BehaviorNode::Let {
                name: "n".to_string(),
                value: BehaviorExpr::Int(10),
            },
            BehaviorNode::After {
                seconds: BehaviorExpr::Float(1.0),
                body: vec![BehaviorNode::Set {
                    var: "total".to_string(),
                    value: BehaviorExpr::Bind("n".to_string()),
                    add: true,
                }],
            },
        ],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "total"), 0);
    tick(&mut sys, &mut world, 1.5);
    assert_eq!(
        var(&sys, "total"),
        11,
        "each block read the value bound where its node sat"
    );
}

// The spatial expressions, end to end: a scoped behavior asks about a declared
// query, and the running entity is left out of the answer.
#[test]
fn count_within_counts_a_querys_entities_around_the_running_one() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        scope: vec!["Prop".to_string()],
        queries: vec![BehaviorQuery {
            name: "props".to_string(),
            has: vec!["Prop".to_string()],
        }],
        body: vec![BehaviorNode::Set {
            var: "near".to_string(),
            value: BehaviorExpr::CountWithin {
                query: "props".to_string(),
                of: Box::new(BehaviorExpr::SelfEntity),
                radius: Box::new(BehaviorExpr::Float(4.0)),
            },
            add: true,
        }],
        ..Default::default()
    }]);
    // One at the origin, one just inside the radius, one well outside.
    spawn_prop(&mut world, [0.0, 0.0, 0.0]);
    spawn_prop(&mut world, [3.0, 0.0, 0.0]);
    spawn_prop(&mut world, [100.0, 0.0, 0.0]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    // The body runs per prop and adds: the two near each other see one
    // neighbor each, the far one sees none, and no entity counts itself.
    assert_eq!(var(&sys, "near"), 2);
}

// A swarm large enough for the neighbor index lands where the linear scans do,
// serially and across workers, with ties common on the lattice.
#[test]
fn a_swarm_answers_its_neighbor_questions_as_the_scans_do() {
    use crate::simulation::behavior::position;
    use crate::simulation::behavior::spatial::{count_within_linear, nearest_linear};

    const PROPS: usize = 150;
    const RADIUS: f32 = 1.5;

    // What the scans answer from the world as it stands: the crowd summed over
    // every prop, and where each prop's nearest sits, in prop order.
    fn scanned(world: &mut World, props: &[Entity]) -> (i32, Vec<[f32; 3]>) {
        let components = world.context().components;
        let at = |entity| position::of(components, entity).expect("every prop is placed");
        let crowd = props
            .iter()
            .map(|&e| count_within_linear(components, props, at(e), RADIUS, Some(e)))
            .sum();
        let nearest = props
            .iter()
            .map(|&e| at(nearest_linear(components, props, at(e), Some(e)).expect("not alone")))
            .collect();
        (crowd, nearest)
    }

    fn run(parallel: bool) {
        let rule = Behavior {
            on: BehaviorSource::Tick,
            scope: vec!["Prop".into()],
            queries: vec![BehaviorQuery {
                name: "props".into(),
                has: vec!["Prop".into()],
            }],
            body: vec![
                BehaviorNode::Set {
                    var: "crowd".into(),
                    value: BehaviorExpr::CountWithin {
                        query: "props".into(),
                        of: Box::new(BehaviorExpr::SelfEntity),
                        radius: Box::new(BehaviorExpr::Float(RADIUS)),
                    },
                    add: true,
                },
                BehaviorNode::SetTransform {
                    entity: BehaviorExpr::SelfEntity,
                    position: Some(BehaviorExpr::Position(Box::new(BehaviorExpr::Nearest {
                        query: "props".into(),
                        of: Box::new(BehaviorExpr::SelfEntity),
                    }))),
                    rotation_deg: None,
                    scale: None,
                    cut: false,
                },
            ],
            ..Default::default()
        };
        let mut world = world_with(vec![rule]);
        if parallel {
            world.insert_resource(ScheduleMode::Parallel);
        }
        let mut seed = 12_345u64;
        let mut lattice = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 33) % 6) as f32
        };
        let mut props: Vec<Entity> = (0..PROPS)
            .map(|_| {
                let position = [lattice(), lattice(), lattice()];
                spawn_prop(&mut world, position)
            })
            .collect();
        props.sort_unstable_by_key(|e| e.to_bits());

        let mut sys = BehaviorSystem::new();
        if parallel {
            sys = sys.with_scheduler(Box::new(ThreadedEval::expensive()));
        }
        sys.init(&mut world.context());
        // Twice, so the second tick answers from a tree rebuilt over the
        // positions the first one moved. With a scheduler the first tick is
        // measured on the calling thread and the second fans out.
        let mut crowd = 0;
        for round in 0..2 {
            let (counted, nearest) = scanned(&mut world, &props);
            crowd += counted;
            tick(&mut sys, &mut world, 0.016);
            assert_eq!(
                var(&sys, "crowd"),
                crowd,
                "round {round}, parallel: {parallel}"
            );
            let components = world.context().components;
            let landed: Vec<[f32; 3]> = props
                .iter()
                .map(|&e| position::of(components, e).expect("every prop is placed"))
                .collect();
            assert_eq!(landed, nearest, "round {round}, parallel: {parallel}");
        }
        assert!(crowd > 0, "the lattice leaves some prop with company");
    }

    run(false);
    run(true);
}

// A ray is tested against the entities the named query selects, using their
// colliders, and never meets the entity casting it.
#[test]
fn raycast_meets_a_querys_entity_and_never_the_caster() {
    let blocker_behavior = |dir: [f32; 3]| Behavior {
        on: BehaviorSource::Tick,
        scope: vec!["Prop".to_string()],
        queries: vec![BehaviorQuery {
            name: "props".to_string(),
            has: vec!["Prop".to_string()],
        }],
        body: vec![BehaviorNode::If {
            cond: BehaviorExpr::Alive(Box::new(BehaviorExpr::Raycast {
                query: "props".to_string(),
                from: Box::new(BehaviorExpr::SelfEntity),
                dir: Box::new(BehaviorExpr::Vec3(dir)),
                distance: Box::new(BehaviorExpr::Float(20.0)),
            })),
            then: vec![set_var("hits", 1, true)],
            otherwise: vec![],
        }],
        ..Default::default()
    };

    // A caster at the origin and a solid box five along +x. Both carry
    // colliders, so a ray that met its own would report a hit at once.
    let solid = |world: &mut World, x: f32| {
        let entity = spawn_prop(world, [x, 0.0, 0.0]);
        world.insert(entity, Collider(PropCollider::default()));
        entity
    };

    let mut world = world_with(vec![blocker_behavior([1.0, 0.0, 0.0])]);
    solid(&mut world, 0.0);
    solid(&mut world, 5.0);
    let mut sys = system(&mut world);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(
        var(&sys, "hits"),
        1,
        "the body runs for both props, and only the one at the origin has the \
         box ahead of it"
    );

    // One prop, alone in its own query, casting from its own position: without
    // the exclusion the ray would meet the collider it starts inside at once.
    let mut world = world_with(vec![blocker_behavior([1.0, 0.0, 0.0])]);
    solid(&mut world, 0.0);
    let mut sys = system(&mut world);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "hits"), 0, "a caster never meets itself");
}

// A deferral is a run of the body it was scheduled against, so an edit that
// replaces that body drops it rather than resuming into the new one. Driven
// through `step`, which is what notices the edit.
#[test]
fn an_edit_drops_a_deferral_of_the_body_it_replaced() {
    let deferring = |seconds: f32| Behavior {
        on: BehaviorSource::Start,
        body: vec![BehaviorNode::After {
            seconds: BehaviorExpr::Float(seconds),
            body: vec![set_var("fired", 1, true)],
        }],
        ..Default::default()
    };
    // Long enough that no number of steps in this test elapses it, so what
    // fires can only be a deferral that survived.
    let mut world = world_with(vec![deferring(1.0e6)]);
    let mut sys = system(&mut world);

    step(&mut sys, &mut world);
    assert_eq!(sys.pending.len(), 1, "the block is waiting");

    // The edited body is a different program, so its `start` fires again and
    // defers afresh; what must not survive is the deferral against the body
    // that was replaced.
    edit_behavior(&mut world, 0, deferring(2.0e6));
    step(&mut sys, &mut world);
    assert_eq!(
        sys.pending.len(),
        1,
        "the replaced body's deferral is gone and the new one waits: {:?}",
        sys.pending,
    );
    assert_eq!(var(&sys, "fired"), 0, "neither wait has elapsed");
}

#[test]
fn a_variable_source_advances_one_link_per_tick() {
    let mut world = world_with(vec![
        Behavior {
            on: BehaviorSource::Start,
            body: vec![set_var("a", 1, false)],
            ..Default::default()
        },
        Behavior {
            on: BehaviorSource::Variable("a".into()),
            body: vec![set_var("b", 1, false)],
            ..Default::default()
        },
    ]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "a"), 1);
    assert_eq!(var(&sys, "b"), 0, "the chain has not advanced yet");
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "b"), 1);
}

#[test]
fn spawn_emits_a_request_and_binds_nothing_without_a_renderer() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Start,
        body: vec![
            BehaviorNode::Spawn {
                template: Some(Ref::new(AssetId(3))),
                position: [0.0, 1.0, 0.0],
                rotation_deg: [0.0; 3],
                scale: [1.0; 3],
                lifetime: 2.0,
                bind: Some("made".into()),
            },
            // Nothing here will create the copy, so this is skipped.
            BehaviorNode::Despawn {
                target: BehaviorExpr::Bind("made".into()),
            },
        ],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    let mut spawn_cursor = EventCursor::default();
    assert_eq!(count::<SpawnRequest>(&mut world, &mut spawn_cursor), 1);
    let mut despawn_cursor = EventCursor::default();
    assert_eq!(
        count::<DespawnRequest>(&mut world, &mut despawn_cursor),
        0,
        "no entity is made that nothing would ever fill in"
    );
}

#[test]
fn instances_track_entities_appearing_and_disappearing() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        scope: vec!["Prop".into()],
        body: vec![set_var("runs", 1, true)],
        ..Default::default()
    }]);
    let first = spawn_prop(&mut world, [0.0; 3]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "runs"), 1);

    spawn_prop(&mut world, [1.0, 0.0, 0.0]);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "runs"), 3, "two entities now match");

    world.despawn(first);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "runs"), 4, "one entity remains");
}

#[test]
fn spawned_does_not_fire_for_the_initial_population() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Spawned,
        scope: vec!["Prop".into()],
        body: vec![set_var("born", 1, true)],
        ..Default::default()
    }]);
    spawn_prop(&mut world, [0.0; 3]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "born"), 0, "authored entities are not spawned");

    spawn_prop(&mut world, [1.0, 0.0, 0.0]);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "born"), 1, "an entity that appeared later is");
}

// A behavior added to a running world meets the entities already there as its
// initial population, as it would at the world's start.
#[test]
fn spawned_does_not_fire_for_entities_an_added_behavior_finds() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        body: vec![set_var("ticks", 1, true)],
        ..Default::default()
    }]);
    spawn_prop(&mut world, [0.0; 3]);
    let mut sys = system(&mut world);
    tick(&mut sys, &mut world, 0.016);

    world.push_identified(
        AssetId(9),
        Behavior {
            on: BehaviorSource::Spawned,
            scope: vec!["Prop".into()],
            body: vec![set_var("born", 1, true)],
            ..Default::default()
        },
    );
    sys.reseed_if_edited(&world.context());
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "born"), 0, "the prop was already there");

    spawn_prop(&mut world, [1.0, 0.0, 0.0]);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "born"), 1);
    assert_eq!(var(&sys, "ticks"), 3, "the running behavior kept going");
}

#[test]
fn query_order_is_stable_across_a_removal() {
    // Column order shifts on swap-remove; the resolved query must not.
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        queries: vec![BehaviorQuery {
            name: "props".into(),
            has: vec!["Prop".into()],
        }],
        body: vec![],
        ..Default::default()
    }]);
    let a = spawn_prop(&mut world, [0.0; 3]);
    let b = spawn_prop(&mut world, [1.0, 0.0, 0.0]);
    let c = spawn_prop(&mut world, [2.0, 0.0, 0.0]);
    let sys = system(&mut world);

    let before = entities_matching(&world.context(), &sys.programs[0].queries[0]);
    assert_eq!(before, vec![a, b, c]);

    world.despawn(b);
    let after = entities_matching(&world.context(), &sys.programs[0].queries[0]);
    assert_eq!(after, vec![a, c], "the survivors keep their relative order");
}

#[test]
fn a_query_intersects_every_declared_component() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        queries: vec![BehaviorQuery {
            name: "placed".into(),
            has: vec!["Prop".into(), "Transform".into()],
        }],
        body: vec![],
        ..Default::default()
    }]);
    let placed = spawn_prop(&mut world, [0.0; 3]);
    // A Prop with no Transform must not match.
    world.push(PropInstance);
    let sys = system(&mut world);

    let matched = entities_matching(&world.context(), &sys.programs[0].queries[0]);
    assert_eq!(matched, vec![placed]);
}

#[test]
fn each_run_gets_back_exactly_the_effects_it_produced() {
    // Every run appends into one shared buffer and is handed back its own slice
    // by count, so runs that produce different numbers of effects are what
    // catches a mis-paired count: a slip would land one behavior's local write
    // on the other's instance.
    let mut world = world_with(vec![
        Behavior {
            on: BehaviorSource::Tick,
            scope: vec!["Prop".into()],
            locals: vec![BehaviorLocal {
                name: "one".into(),
                value: BehaviorLiteral::Int(0),
            }],
            body: vec![BehaviorNode::SetLocal {
                local: "one".into(),
                value: BehaviorExpr::Int(1),
                add: true,
            }],
            ..Default::default()
        },
        Behavior {
            on: BehaviorSource::Tick,
            scope: vec!["Prop".into()],
            locals: vec![BehaviorLocal {
                name: "many".into(),
                value: BehaviorLiteral::Int(0),
            }],
            body: vec![
                BehaviorNode::SetLocal {
                    local: "many".into(),
                    value: BehaviorExpr::Int(10),
                    add: true,
                },
                BehaviorNode::SetLocal {
                    local: "many".into(),
                    value: BehaviorExpr::Int(100),
                    add: true,
                },
            ],
            ..Default::default()
        },
    ]);
    spawn_prop(&mut world, [0.0; 3]);
    spawn_prop(&mut world, [1.0, 0.0, 0.0]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);

    let one: Vec<Val> = sys.instances[0].iter().map(|i| i.locals[0]).collect();
    let many: Vec<Val> = sys.instances[1].iter().map(|i| i.locals[0]).collect();
    assert_eq!(one, vec![Val::Int(1), Val::Int(1)], "one effect each");
    assert_eq!(
        many,
        vec![Val::Int(110), Val::Int(110)],
        "both effects each"
    );
}

#[test]
fn alive_follows_the_world_not_this_ticks_queries() {
    // A variable can hold an entity long after the query that produced it stops
    // matching, so `alive` has to ask the world whether the entity exists
    // rather than whether anything this tick happens to name it.
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        queries: vec![BehaviorQuery {
            name: "props".into(),
            has: vec!["Prop".into()],
        }],
        body: vec![
            // An empty query yields nothing and skips this node, so the latched
            // handle survives every tick after the entity stops matching.
            BehaviorNode::Set {
                var: "target".into(),
                value: BehaviorExpr::First("props".into()),
                add: false,
            },
            BehaviorNode::If {
                cond: BehaviorExpr::Alive(Box::new(BehaviorExpr::Var("target".into()))),
                then: vec![set_var("still_here", 1, false)],
                otherwise: vec![set_var("still_here", 0, false)],
            },
        ],
        ..Default::default()
    }]);
    let entity = spawn_prop(&mut world, [0.0; 3]);
    let mut sys = system(&mut world);

    // The first tick only latches: a `set` lands after the body that recorded
    // it, so `target` holds the entity from the second tick on.
    tick(&mut sys, &mut world, 0.016);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "still_here"), 1, "a matched entity is alive");

    world.context().remove::<PropInstance>(entity);
    world.context().remove::<Transform>(entity);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(
        var(&sys, "still_here"),
        1,
        "leaving every query and losing every component is not death",
    );

    world.despawn(entity);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "still_here"), 0, "a despawned entity is gone");
}

#[test]
fn a_body_reads_positions_from_before_this_ticks_writes() {
    // Effects land only once every body has run, so one behavior's move is
    // invisible to another's read in the same tick no matter which order the
    // two run in. Reads go straight to the world, and this is what makes that
    // safe.
    let mover = Behavior {
        on: BehaviorSource::Tick,
        queries: vec![BehaviorQuery {
            name: "props".into(),
            has: vec!["Prop".into()],
        }],
        body: vec![BehaviorNode::SetTransform {
            entity: BehaviorExpr::First("props".into()),
            position: Some(BehaviorExpr::Vec3([9.0, 0.0, 0.0])),
            rotation_deg: None,
            scale: None,
            cut: false,
        }],
        ..Default::default()
    };
    let reader = Behavior {
        on: BehaviorSource::Tick,
        queries: vec![BehaviorQuery {
            name: "props".into(),
            has: vec!["Prop".into()],
        }],
        body: vec![BehaviorNode::Set {
            var: "seen_x".into(),
            value: BehaviorExpr::Position(Box::new(BehaviorExpr::First("props".into()))),
            add: false,
        }],
        ..Default::default()
    };
    let mut world = world_with(vec![mover, reader]);
    let entity = spawn_prop(&mut world, [1.0, 0.0, 0.0]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(
        var_val(&sys, "seen_x"),
        Val::Vec3([1.0, 0.0, 0.0]),
        "the reader saw the position from before the mover wrote",
    );
    assert_eq!(
        world.context().get::<Transform>(entity).unwrap().position,
        [9.0, 0.0, 0.0],
        "the move still landed",
    );
}

#[test]
fn a_cooldown_rate_limits_firing() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        cooldown: 1.0,
        body: vec![set_var("n", 1, true)],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.1);
    tick(&mut sys, &mut world, 0.1);
    assert_eq!(var(&sys, "n"), 1, "the second tick is inside the cooldown");
    tick(&mut sys, &mut world, 1.2);
    assert_eq!(var(&sys, "n"), 2);
}

// Source events, the menu freeze, persistence, and the system gate.

// A store two runs can share, so a save written by one is what the next
// restores from. Cloneable so a test can look at what was written.
#[derive(Debug, Clone, Default)]
struct MemoryStore(Arc<Mutex<Option<BehaviorState>>>);

impl MemoryStore {
    fn written(&self) -> bool {
        self.0.lock().expect("no test panics holding it").is_some()
    }
}

impl BehaviorStore for MemoryStore {
    fn read(&self) -> Option<BehaviorState> {
        self.0.lock().expect("no test panics holding it").clone()
    }

    fn write(&self, state: &BehaviorState) {
        *self.0.lock().expect("no test panics holding it") = Some(state.clone());
    }
}

fn persisting_system(world: &mut World, store: &MemoryStore) -> BehaviorSystem {
    let mut sys = BehaviorSystem::new().with_store(Box::new(store.clone()));
    sys.init(&mut world.context());
    sys
}

fn counter_behavior() -> Behavior {
    Behavior {
        body: vec![set_var("visits", 1, true), BehaviorNode::Save],
        once: true,
        ..Default::default()
    }
}

fn despawn_named(target: u32) -> BehaviorNode {
    BehaviorNode::Despawn {
        target: BehaviorExpr::Named(Some(Ref::new(AssetId(target)))),
    }
}

#[test]
fn a_oneshot_timer_fires_exactly_once() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Timer {
            interval: 1.0,
            repeat: false,
        },
        body: vec![set_var("n", 1, true)],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 1.5);
    tick(&mut sys, &mut world, 1.5);
    tick(&mut sys, &mut world, 1.5);
    assert_eq!(var(&sys, "n"), 1);
}

#[test]
fn once_limits_a_repeating_source() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        once: true,
        body: vec![set_var("n", 1, true)],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    for _ in 0..5 {
        tick(&mut sys, &mut world, 0.016);
    }
    assert_eq!(var(&sys, "n"), 1);
}

#[test]
fn nodes_apply_in_body_order() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Start,
        body: vec![
            set_var("n", 5, false),
            set_var("n", 2, true),
            set_var("n", 1, true),
        ],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "n"), 8);
}

#[test]
fn enter_fires_on_matching_crossings_only() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Enter(Some(Ref::new(AssetId(5)))),
        body: vec![despawn_named(7)],
        ..Default::default()
    }]);
    let entity = world.push(PropInstance);
    world.context().identify(entity, AssetId(7));
    let mut sys = system(&mut world);
    let mut cursor = EventCursor::default();

    sys.step(&mut world.context());
    assert_eq!(count::<DespawnRequest>(&mut world, &mut cursor), 0);

    world
        .context()
        .events_mut::<VolumeEvent>()
        .send(VolumeEvent {
            volume: AssetId(5),
            entered: true,
        });
    sys.step(&mut world.context());
    assert_eq!(count::<DespawnRequest>(&mut world, &mut cursor), 1);

    // An exit of the same volume, or an enter of another, does not.
    world
        .context()
        .events_mut::<VolumeEvent>()
        .send(VolumeEvent {
            volume: AssetId(5),
            entered: false,
        });
    world
        .context()
        .events_mut::<VolumeEvent>()
        .send(VolumeEvent {
            volume: AssetId(6),
            entered: true,
        });
    sys.step(&mut world.context());
    assert_eq!(count::<DespawnRequest>(&mut world, &mut cursor), 0);
}

#[test]
fn crossings_survive_a_menu_pause() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Enter(Some(Ref::new(AssetId(5)))),
        body: vec![despawn_named(7)],
        ..Default::default()
    }]);
    let entity = world.push(PropInstance);
    world.context().identify(entity, AssetId(7));
    let mut sys = system(&mut world);
    let mut cursor = EventCursor::default();

    // The crossing lands while the menu is open: the paused step drains it but
    // holds it, and the first unpaused step fires it.
    world
        .context()
        .events_mut::<VolumeEvent>()
        .send(VolumeEvent {
            volume: AssetId(5),
            entered: true,
        });
    world.context().insert_resource(MenuActive(true));
    sys.step(&mut world.context());
    assert_eq!(count::<DespawnRequest>(&mut world, &mut cursor), 0);

    world.context().insert_resource(MenuActive(false));
    sys.step(&mut world.context());
    assert_eq!(count::<DespawnRequest>(&mut world, &mut cursor), 1);
}

#[test]
fn interact_fires_on_matching_press_only() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Interact(Some(Ref::new(AssetId(4)))),
        body: vec![despawn_named(7)],
        ..Default::default()
    }]);
    let entity = world.push(PropInstance);
    world.context().identify(entity, AssetId(7));
    let mut sys = system(&mut world);
    let mut cursor = EventCursor::default();

    world
        .context()
        .events_mut::<InteractEvent>()
        .send(InteractEvent { target: AssetId(9) });
    sys.step(&mut world.context());
    assert_eq!(count::<DespawnRequest>(&mut world, &mut cursor), 0);

    world
        .context()
        .events_mut::<InteractEvent>()
        .send(InteractEvent { target: AssetId(4) });
    sys.step(&mut world.context());
    assert_eq!(count::<DespawnRequest>(&mut world, &mut cursor), 1);
}

#[test]
fn show_and_hide_send_visibility_requests() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Start,
        body: vec![
            BehaviorNode::Hide {
                target: BehaviorExpr::Named(Some(Ref::new(AssetId(3)))),
            },
            BehaviorNode::Show {
                target: BehaviorExpr::Named(Some(Ref::new(AssetId(3)))),
            },
        ],
        ..Default::default()
    }]);
    let entity = world.push(PropInstance);
    world.context().identify(entity, AssetId(3));
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    let mut cursor = EventCursor::default();
    let visible: Vec<bool> = world
        .context()
        .events::<VisibilityRequest>()
        .map_or_default(|e| e.read(&mut cursor).map(|r| r.visible).collect());
    assert_eq!(visible, vec![false, true], "hide then show, in body order");
}

#[test]
fn story_sends_the_playback_command() {
    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Start,
        body: vec![BehaviorNode::Story(StoryPlayback::Continue)],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    let mut cursor = EventCursor::default();
    assert_eq!(count::<StoryCommand>(&mut world, &mut cursor), 1);
}

#[test]
fn save_persists_vars_and_fired_state_across_runs() {
    let store = MemoryStore::default();

    let mut world = world_with(vec![counter_behavior()]);
    let mut sys = persisting_system(&mut world, &store);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "visits"), 1);

    // A fresh run over the same world: the variable is restored and the fired
    // `once` behavior stays fired.
    let mut world2 = world_with(vec![counter_behavior()]);
    let mut sys2 = persisting_system(&mut world2, &store);
    assert_eq!(var(&sys2, "visits"), 1, "variable restored at init");
    tick(&mut sys2, &mut world2, 0.016);
    assert_eq!(
        var(&sys2, "visits"),
        1,
        "the fired once behavior does not fire again"
    );
}

#[test]
fn an_edited_behavior_loses_its_persisted_fired_flag() {
    let store = MemoryStore::default();

    let mut world = world_with(vec![counter_behavior()]);
    let mut sys = persisting_system(&mut world, &store);
    tick(&mut sys, &mut world, 0.016);

    // Same asset id, different content: the flag no longer applies, so the
    // behavior fires once more.
    let mut edited = counter_behavior();
    edited.body[0] = set_var("visits", 5, true);
    let mut world2 = world_with(vec![edited]);
    let mut sys2 = persisting_system(&mut world2, &store);
    tick(&mut sys2, &mut world2, 0.016);
    assert_eq!(var(&sys2, "visits"), 6, "restored 1 + refired add 5");
}

// Execution tracing: on only while a request stands, with checker-shaped
// node paths.

fn branching_behavior() -> Behavior {
    Behavior {
        body: vec![BehaviorNode::If {
            cond: BehaviorExpr::Bool(true),
            then: vec![set_var("n", 1, true)],
            otherwise: vec![set_var("n", 5, true)],
        }],
        ..Default::default()
    }
}

#[test]
fn without_a_request_no_trace_is_published() {
    let mut world = world_with(vec![branching_behavior()]);
    let mut sys = system(&mut world);
    tick(&mut sys, &mut world, 0.016);
    assert!(world.resource::<ExecutionTrace>().is_none());
}

#[test]
fn tracing_publishes_events_paths_and_values() {
    let mut world = world_with(vec![branching_behavior()]);
    world.insert_resource(TraceRequest::default());
    let mut sys = system(&mut world);
    tick(&mut sys, &mut world, 0.016);

    let trace = world
        .resource::<ExecutionTrace>()
        .expect("published while requested");
    assert_eq!(trace.frame, 1);
    let ran = |node| {
        trace.events.contains(&TraceEvent {
            behavior: AssetId(1),
            node,
        })
    };
    assert!(ran(0), "the if node ran");
    assert!(ran(1), "the taken then arm ran");
    assert!(!ran(2), "the else arm did not");
    assert!(
        trace.vars.contains(&("n".to_string(), TraceVal::Int(1))),
        "world variables carry this tick's values: {:?}",
        trace.vars
    );

    // The path table addresses nodes the way the world checker's faults do.
    let paths = world
        .resource::<TracePaths>()
        .expect("published with the first trace");
    let of = |id: usize| &paths.0[0].1[id];
    assert_eq!(of(0), &vec![TraceStep::Field("do"), TraceStep::Index(0)]);
    assert_eq!(
        of(1),
        &vec![
            TraceStep::Field("do"),
            TraceStep::Index(0),
            TraceStep::Field("if"),
            TraceStep::Field("then"),
            TraceStep::Index(0),
        ]
    );
    assert_eq!(of(2)[3], TraceStep::Field("else"));
}

#[test]
fn a_breakpoint_reports_a_hit() {
    let mut world = world_with(vec![branching_behavior()]);
    world.insert_resource(TraceRequest {
        entity: None,
        breakpoints: vec![TraceEvent {
            behavior: AssetId(1),
            node: 1,
        }],
    });
    let mut sys = system(&mut world);
    tick(&mut sys, &mut world, 0.016);
    let trace = world.resource::<ExecutionTrace>().unwrap();
    assert_eq!(
        trace.hit,
        Some(TraceEvent {
            behavior: AssetId(1),
            node: 1,
        })
    );
}

#[test]
fn tracing_surfaces_the_requested_entitys_locals() {
    let scoped = Behavior {
        on: BehaviorSource::Tick,
        scope: vec!["Prop".into()],
        locals: vec![BehaviorLocal {
            name: "count".into(),
            value: BehaviorLiteral::Int(0),
        }],
        body: vec![BehaviorNode::SetLocal {
            local: "count".into(),
            value: BehaviorExpr::Int(1),
            add: true,
        }],
        ..Default::default()
    };
    let mut world = world_with(vec![scoped]);
    let entity = spawn_prop(&mut world, [0.0; 3]);
    world.insert_resource(TraceRequest {
        entity: Some(entity.to_bits()),
        breakpoints: Vec::new(),
    });
    let mut sys = system(&mut world);
    tick(&mut sys, &mut world, 0.016);
    tick(&mut sys, &mut world, 0.016);
    let trace = world.resource::<ExecutionTrace>().unwrap();
    assert_eq!(
        trace.locals,
        vec![(AssetId(1), "count".to_string(), TraceVal::Int(2))]
    );
}

#[test]
fn transient_saves_neither_read_nor_write_state() {
    let store = MemoryStore::default();

    // A real run leaves a save behind.
    let mut world = world_with(vec![counter_behavior()]);
    let mut sys = persisting_system(&mut world, &store);
    tick(&mut sys, &mut world, 0.016);
    assert!(store.written());

    // A transient session over the same store: the save is not restored, and
    // the session's own `save` node writes nothing.
    let mut world2 = world_with(vec![counter_behavior()]);
    world2.insert_resource(TransientSaves(true));
    let sys2 = persisting_system(&mut world2, &store);
    assert_eq!(var(&sys2, "visits"), 0, "nothing restored at init");
    let untouched = MemoryStore::default();
    let mut world3 = world_with(vec![counter_behavior()]);
    world3.insert_resource(TransientSaves(true));
    let mut sys3 = persisting_system(&mut world3, &untouched);
    tick(&mut sys3, &mut world3, 0.016);
    assert_eq!(var(&sys3, "visits"), 1, "the once behavior fired fresh");
    assert!(!untouched.written(), "nothing written");
}

#[test]
fn worlds_without_a_save_node_never_read_state() {
    let store = MemoryStore::default();

    let mut world = world_with(vec![counter_behavior()]);
    let mut sys = persisting_system(&mut world, &store);
    tick(&mut sys, &mut world, 0.016);

    // Same store, but nothing saves: the world starts fresh.
    let mut world2 = world_with(vec![Behavior {
        body: vec![set_var("visits", 0, false)],
        ..Default::default()
    }]);
    let sys2 = persisting_system(&mut world2, &store);
    assert_eq!(var(&sys2, "visits"), 0);
}

// A world with no store at all runs its behaviors and keeps nothing: the
// `save` node is a no-op rather than a failure.
#[test]
fn a_world_without_a_store_runs_and_persists_nothing() {
    let mut world = world_with(vec![counter_behavior()]);
    let mut sys = system(&mut world);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "visits"), 1);

    let mut second = world_with(vec![counter_behavior()]);
    let sys2 = system(&mut second);
    assert_eq!(var(&sys2, "visits"), 0, "nothing was there to restore");
}

#[test]
fn a_restored_variable_is_not_an_edge_for_variable_sources() {
    let store = MemoryStore::default();

    let mut world = world_with(vec![
        counter_behavior(),
        Behavior {
            on: BehaviorSource::Variable("visits".into()),
            body: vec![set_var("echo", 1, true)],
            ..Default::default()
        },
    ]);
    let mut sys = persisting_system(&mut world, &store);
    tick(&mut sys, &mut world, 0.016);

    // A second run starts with `visits` already 1; that is not a change, so
    // the variable-sourced behavior must not fire on tick one.
    let mut world2 = world_with(vec![
        counter_behavior(),
        Behavior {
            on: BehaviorSource::Variable("visits".into()),
            body: vec![set_var("echo", 1, true)],
            ..Default::default()
        },
    ]);
    let mut sys2 = persisting_system(&mut world2, &store);
    tick(&mut sys2, &mut world2, 0.016);
    assert_eq!(var(&sys2, "echo"), 0);
}

#[test]
fn behavior_gates_the_system_and_a_menu_freezes_it() {
    let mut world = World::new();
    // A `story` node emits unconditionally; `named` targets would need a live
    // entity and a name index this bare world has not built.
    world.add_component(Behavior {
        body: vec![BehaviorNode::Story(StoryPlayback::Start)],
        ..Default::default()
    });
    world.start(HEADLESS_SYSTEMS).unwrap();
    let names: Vec<&str> = world
        .systems()
        .iter()
        .map(crate::ecs::BuiltSystem::name)
        .collect();
    assert_eq!(names, ["BehaviorSystem"]);

    let mut cursor = EventCursor::default();
    world.insert_resource(MenuActive(true));
    world.step();
    let fired = world
        .events::<StoryCommand>()
        .map_or(0, |e| e.read(&mut cursor).count());
    assert_eq!(fired, 0, "a paused world fires nothing");

    world.insert_resource(MenuActive(false));
    world.step();
    let fired = world
        .events::<StoryCommand>()
        .expect("the behavior fired after unpause")
        .read(&mut cursor)
        .count();
    assert_eq!(fired, 1);
}

// Typed world variables, declared by the world's Variables asset.

fn world_with_vars(behaviors: Vec<Behavior>, vars: Vec<(&str, BehaviorLiteral)>) -> World {
    let mut world = world_with(behaviors);
    world.push(Variables {
        vars: vars
            .into_iter()
            .map(|(name, value)| VariableDecl {
                name: name.to_string(),
                value,
            })
            .collect(),
    });
    world
}

#[test]
fn a_declared_variable_starts_at_its_declared_value() {
    let mut world = world_with_vars(
        vec![Behavior {
            on: BehaviorSource::Start,
            body: vec![],
            ..Default::default()
        }],
        vec![("health", BehaviorLiteral::Float(100.0))],
    );
    let sys = system(&mut world);
    assert_eq!(var_val(&sys, "health"), Val::Float(100.0));
}

#[test]
fn a_float_variable_holds_a_float() {
    let mut world = world_with_vars(
        vec![Behavior {
            on: BehaviorSource::Start,
            body: vec![BehaviorNode::Set {
                var: "health".into(),
                value: BehaviorExpr::Float(-2.5),
                add: true,
            }],
            ..Default::default()
        }],
        vec![("health", BehaviorLiteral::Float(100.0))],
    );
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(
        var_val(&sys, "health"),
        Val::Float(97.5),
        "a float variable does not truncate"
    );
}

#[test]
fn a_vec3_variable_feeds_a_transform() {
    let mut world = world_with_vars(
        vec![Behavior {
            on: BehaviorSource::Tick,
            scope: vec!["Prop".into()],
            body: vec![BehaviorNode::SetTransform {
                entity: BehaviorExpr::SelfEntity,
                position: Some(BehaviorExpr::Var("spawn".into())),
                rotation_deg: None,
                scale: None,
                cut: false,
            }],
            ..Default::default()
        }],
        vec![("spawn", BehaviorLiteral::Vec3([1.0, 2.0, 3.0]))],
    );
    let entity = spawn_prop(&mut world, [0.0; 3]);
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(
        world.context().get::<Transform>(entity).unwrap().position,
        [1.0, 2.0, 3.0]
    );
}

#[test]
fn an_undeclared_variable_is_still_an_integer() {
    let mut world = world_with_vars(
        vec![Behavior {
            on: BehaviorSource::Start,
            body: vec![set_var("loose", 3, true)],
            ..Default::default()
        }],
        vec![("health", BehaviorLiteral::Float(1.0))],
    );
    let mut sys = system(&mut world);

    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var_val(&sys, "loose"), Val::Int(3));
}

#[test]
fn a_typed_variable_survives_a_save_and_restore() {
    let store = MemoryStore::default();
    let author = || Behavior {
        on: BehaviorSource::Start,
        body: vec![
            BehaviorNode::Set {
                var: "health".into(),
                value: BehaviorExpr::Float(-25.0),
                add: true,
            },
            BehaviorNode::Save,
        ],
        ..Default::default()
    };

    let mut world = world_with_vars(
        vec![author()],
        vec![("health", BehaviorLiteral::Float(100.0))],
    );
    let mut sys = persisting_system(&mut world, &store);
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var_val(&sys, "health"), Val::Float(75.0));

    let mut world2 = world_with_vars(
        vec![author()],
        vec![("health", BehaviorLiteral::Float(100.0))],
    );
    let sys2 = persisting_system(&mut world2, &store);
    assert_eq!(
        var_val(&sys2, "health"),
        Val::Float(75.0),
        "the float restores as a float"
    );
}

#[test]
fn a_retyped_variable_ignores_its_stale_save() {
    let store = MemoryStore::default();
    let saver = Behavior {
        on: BehaviorSource::Start,
        body: vec![
            BehaviorNode::Set {
                var: "v".into(),
                value: BehaviorExpr::Float(7.5),
                add: false,
            },
            BehaviorNode::Save,
        ],
        ..Default::default()
    };
    let mut world = world_with_vars(vec![saver], vec![("v", BehaviorLiteral::Float(0.0))]);
    let mut sys = persisting_system(&mut world, &store);
    tick(&mut sys, &mut world, 0.016);

    // The world now declares `v` an int: the saved float no longer applies, so
    // the declared starting value stands.
    let mut world2 = world_with_vars(
        vec![Behavior {
            body: vec![BehaviorNode::Save],
            ..Default::default()
        }],
        vec![("v", BehaviorLiteral::Int(3))],
    );
    let sys2 = persisting_system(&mut world2, &store);
    assert_eq!(var_val(&sys2, "v"), Val::Int(3));
}

// A scheduler that really runs buckets concurrently, on up to four scoped
// threads. It reports the job sums it is given in turn and logs each run's
// bucket counts.
#[derive(Debug, Clone)]
struct ThreadedEval {
    job_sums_us: &'static [u32],
    runs: Arc<Mutex<Vec<usize>>>,
}

impl ThreadedEval {
    // Every run measures as THREADED_EVAL_TIMING: well past the gate, so every
    // tick after the first fans out.
    fn expensive() -> Self {
        Self::costing(&[THREADED_EVAL_TIMING.job_sum_us])
    }

    fn costing(job_sums_us: &'static [u32]) -> Self {
        Self {
            job_sums_us,
            runs: Arc::default(),
        }
    }

    fn bucket_counts(&self) -> Vec<usize> {
        self.runs.lock().unwrap().clone()
    }
}

impl Pooled<EvalBucket> for ThreadedEval {
    fn workers(&self, _mode: ScheduleMode) -> usize {
        4
    }

    fn for_each(
        &self,
        mode: ScheduleMode,
        buckets: &mut [EvalBucket],
        eval: &(dyn Fn(&mut EvalBucket) + Send + Sync),
    ) {
        self.for_each_timed(mode, buckets, eval);
    }

    fn for_each_timed(
        &self,
        _mode: ScheduleMode,
        buckets: &mut [EvalBucket],
        eval: &(dyn Fn(&mut EvalBucket) + Send + Sync),
    ) -> FanOutTiming {
        std::thread::scope(|scope| {
            for bucket in buckets.iter_mut() {
                scope.spawn(move || eval(bucket));
            }
        });
        let mut runs = self.runs.lock().unwrap();
        let job_sum_us = self.job_sums_us[runs.len() % self.job_sums_us.len()];
        runs.push(buckets.len());
        FanOutTiming {
            job_sum_us,
            ..THREADED_EVAL_TIMING
        }
    }
}

// What `ThreadedEval::expensive` reports for every run, so a test can follow it
// into the profile.
const THREADED_EVAL_TIMING: FanOutTiming = FanOutTiming {
    wall_us: 900,
    first_job_us: 300,
    job_sum_us: 1_200,
    longest_job_us: 400,
    tail_us: 100,
};

// Measured job sums either side of the gate for the 151 runs the worlds below
// fire a tick.
const CHEAP_US: u32 = 50;
const COSTLY_US: u32 = 5_000;

// `movers` scoped instances, each nudging its prop and counting itself, beside
// one world-scoped behavior that reads the count: effects from every bucket
// land on shared state, so a reordered apply would show.
fn movers_world(movers: usize, parallel: bool) -> World {
    let mover = Behavior {
        on: BehaviorSource::Tick,
        scope: vec!["Prop".into()],
        body: vec![
            set_var("total", 1, true),
            BehaviorNode::SetTransform {
                entity: BehaviorExpr::SelfEntity,
                position: Some(BehaviorExpr::Add(
                    Box::new(BehaviorExpr::Position(Box::new(BehaviorExpr::SelfEntity))),
                    Box::new(BehaviorExpr::Vec3([0.25, 0.0, 0.0])),
                )),
                rotation_deg: None,
                scale: None,
                cut: false,
            },
        ],
        ..Default::default()
    };
    let counter = Behavior {
        on: BehaviorSource::Tick,
        body: vec![BehaviorNode::Set {
            var: "double".into(),
            value: BehaviorExpr::Mul(
                Box::new(BehaviorExpr::Var("total".into())),
                Box::new(BehaviorExpr::Int(2)),
            ),
            add: false,
        }],
        ..Default::default()
    };
    let mut world = world_with(vec![mover, counter]);
    if parallel {
        world.insert_resource(ScheduleMode::Parallel);
    }
    for i in 0..movers {
        spawn_prop(&mut world, [i as f32, 0.0, 0.0]);
    }
    world
}

// Ticks `movers_world(150)` and returns its vars and positions, evaluated
// through `scheduler` when given one.
fn run_movers(scheduler: Option<ThreadedEval>, ticks: usize) -> (Vec<i32>, Vec<[f32; 3]>) {
    let mut world = movers_world(150, scheduler.is_some());
    let mut sys = BehaviorSystem::new();
    if let Some(scheduler) = scheduler {
        sys = sys.with_scheduler(Box::new(scheduler));
    }
    sys.init(&mut world.context());
    for _ in 0..ticks {
        tick(&mut sys, &mut world, 0.016);
    }
    let vars = vec![var(&sys, "total"), var(&sys, "double")];
    let positions = world
        .context()
        .query::<Transform>()
        .map(|t| t.position)
        .collect();
    (vars, positions)
}

// The fanned-out evaluation path (a scheduler, ScheduleMode::Parallel, runs
// that cost enough) must land exactly the state the serial path lands: same
// var values, same transforms, same effect order.
#[test]
fn parallel_eval_matches_serial_state() {
    let scheduler = ThreadedEval::expensive();
    let serial = run_movers(None, 5);
    let parallel = run_movers(Some(scheduler.clone()), 5);
    assert_eq!(serial, parallel);
    // 150 movers over 5 ticks; the mover really fired every tick.
    assert_eq!(serial.0[0], 750);
    // The first tick is measured on the calling thread; the rest fan out.
    assert_eq!(scheduler.bucket_counts(), [1, 4, 4, 4, 4]);
}

// Ticks whose runs measured cheap stay on the calling thread, still timed so
// the gate keeps a current estimate.
#[test]
fn cheap_ticks_stay_on_the_calling_thread() {
    let scheduler = ThreadedEval::costing(&[CHEAP_US]);
    run_movers(Some(scheduler.clone()), 4);
    assert_eq!(scheduler.bucket_counts(), [1, 1, 1, 1]);
}

// Work that turns expensive fans out from the tick after it was measured, and
// back in once it turns cheap again; the state lands as serial lands it on
// every side of the gate.
#[test]
fn eval_crossing_the_gate_matches_serial_state() {
    let scheduler = ThreadedEval::costing(&[CHEAP_US, COSTLY_US, COSTLY_US, CHEAP_US]);
    let serial = run_movers(None, 8);
    let crossing = run_movers(Some(scheduler.clone()), 8);
    assert_eq!(serial, crossing);
    assert_eq!(scheduler.bucket_counts(), [1, 1, 4, 4, 1, 1, 4, 4]);
}

// In serial schedule mode the scheduler is never asked, however costly the
// last run was.
#[test]
fn serial_schedule_mode_never_asks_the_scheduler() {
    let scheduler = ThreadedEval::expensive();
    let mut world = movers_world(150, false);
    let mut sys = BehaviorSystem::new().with_scheduler(Box::new(scheduler.clone()));
    sys.init(&mut world.context());
    for _ in 0..3 {
        tick(&mut sys, &mut world, 0.016);
    }
    assert!(scheduler.bucket_counts().is_empty());
    assert_eq!(var(&sys, "total"), 450);
}

// The scheduler's timing for a fanned-out tick reaches the frame profile,
// attributed to the system that waited on it; a tick kept on the calling
// thread records none.
#[test]
fn a_fanned_out_tick_records_its_timing_on_the_profile() {
    // The fan-outs recorded on each of `ticks` frames.
    fn recorded(scheduler: ThreadedEval, ticks: usize) -> Vec<Vec<(&'static str, FanOutTiming)>> {
        let mut world = world_with(vec![Behavior {
            on: BehaviorSource::Tick,
            scope: vec!["Prop".into()],
            body: vec![set_var("n", 1, true)],
            ..Default::default()
        }]);
        world.insert_resource(ScheduleMode::Parallel);
        for i in 0..64 {
            spawn_prop(&mut world, [i as f32, 0.0, 0.0]);
        }
        let mut sys = BehaviorSystem::new().with_scheduler(Box::new(scheduler));
        sys.init(&mut world.context());
        let mut ctx = world.context();
        (0..ticks)
            .map(|_| {
                sys.tick(&mut ctx, 0.016, 0.016);
                ctx.profile.record_system("BehaviorSystem", 1_000);
                ctx.profile.begin_frame();
                ctx.profile.system_fan_outs().to_vec()
            })
            .collect()
    }

    let fanned = recorded(ThreadedEval::expensive(), 2);
    assert!(fanned[0].is_empty());
    assert_eq!(fanned[1], [("BehaviorSystem", THREADED_EVAL_TIMING)]);
    let kept = recorded(ThreadedEval::costing(&[CHEAP_US]), 2);
    assert!(kept.iter().all(Vec::is_empty));
}

// Picking up an edited source column without a world reload.

// One frame's step, which is where the reseed check lives (`tick` is the
// per-tick drive below it and never looks at the columns).
fn step(sys: &mut BehaviorSystem, world: &mut World) {
    sys.step(&mut world.context());
}

fn counter(var: &str, value: i32) -> Behavior {
    Behavior {
        on: BehaviorSource::Tick,
        body: vec![set_var(var, value, false)],
        ..Default::default()
    }
}

// Writing the column is what an editing tool does; the whole point is that the
// running system notices.
fn edit_behavior(world: &mut World, at: usize, def: Behavior) {
    world.context().query_slice_mut::<Behavior>()[at] = def;
}

#[test]
fn an_edited_body_runs_without_a_reload() {
    let mut world = world_with(vec![counter("n", 1)]);
    let mut sys = system(&mut world);
    step(&mut sys, &mut world);
    assert_eq!(var(&sys, "n"), 1);

    edit_behavior(&mut world, 0, counter("n", 9));
    step(&mut sys, &mut world);
    assert_eq!(var(&sys, "n"), 9, "the edited body is what ran");
}

#[test]
fn an_untouched_column_never_recompiles() {
    let mut world = world_with(vec![counter("n", 1)]);
    let mut sys = system(&mut world);
    step(&mut sys, &mut world);
    let before = sys.sources;
    step(&mut sys, &mut world);
    assert_eq!(sys.sources, before, "nothing wrote either column");
}

// An edit to one behavior leaves every other one's firing history alone, so a
// world being edited while it runs does not silently refire what it already
// ran.
#[test]
fn an_edit_leaves_another_behaviors_clocks_alone() {
    let once = Behavior {
        on: BehaviorSource::Tick,
        once: true,
        body: vec![set_var("fired", 1, true)],
        ..Default::default()
    };
    let mut world = world_with(vec![once, counter("n", 1)]);
    let mut sys = system(&mut world);
    step(&mut sys, &mut world);
    step(&mut sys, &mut world);
    assert_eq!(var(&sys, "fired"), 1, "`once` fired exactly once");

    edit_behavior(&mut world, 1, counter("n", 2));
    step(&mut sys, &mut world);
    assert_eq!(var(&sys, "fired"), 1, "and did not fire again");
    assert_eq!(var(&sys, "n"), 2, "while the edited one took effect");
}

// The edited behavior's own state is what the edit replaced, so it starts
// fresh: a `once` whose body changed is a different body, and has not run.
#[test]
fn the_edited_behavior_starts_fresh() {
    let body = |value| Behavior {
        on: BehaviorSource::Tick,
        once: true,
        body: vec![set_var("n", value, true)],
        ..Default::default()
    };
    let mut world = world_with(vec![body(1)]);
    let mut sys = system(&mut world);
    step(&mut sys, &mut world);
    step(&mut sys, &mut world);
    assert_eq!(var(&sys, "n"), 1);

    edit_behavior(&mut world, 0, body(10));
    step(&mut sys, &mut world);
    assert_eq!(var(&sys, "n"), 11, "the new body ran once");
    step(&mut sys, &mut world);
    assert_eq!(var(&sys, "n"), 11, "and `once` still holds");
}

#[test]
fn an_edited_declaration_reaches_a_running_world() {
    let mut world = world_with_vars(
        vec![Behavior {
            on: BehaviorSource::Tick,
            body: vec![set_var("other", 1, false)],
            ..Default::default()
        }],
        vec![("score", BehaviorLiteral::Int(0))],
    );
    let mut sys = system(&mut world);
    step(&mut sys, &mut world);
    assert_eq!(var(&sys, "score"), 0);

    world.context().query_slice_mut::<Variables>()[0] = Variables {
        vars: vec![VariableDecl {
            name: "score".to_string(),
            value: BehaviorLiteral::Int(12),
        }],
    };
    step(&mut sys, &mut world);
    assert_eq!(var(&sys, "score"), 12);
}

// A declaration the edit did not touch keeps what the run put in it, so
// editing one variable does not reset the rest of the table.
#[test]
fn an_untouched_declaration_keeps_its_running_value() {
    let mut world = world_with_vars(
        vec![Behavior {
            on: BehaviorSource::Tick,
            body: vec![set_var("score", 1, true)],
            ..Default::default()
        }],
        vec![
            ("score", BehaviorLiteral::Int(0)),
            ("lives", BehaviorLiteral::Int(3)),
        ],
    );
    let mut sys = system(&mut world);
    step(&mut sys, &mut world);
    step(&mut sys, &mut world);
    assert_eq!(var(&sys, "score"), 2);

    world.context().query_slice_mut::<Variables>()[0] = Variables {
        vars: vec![
            VariableDecl {
                name: "score".to_string(),
                value: BehaviorLiteral::Int(0),
            },
            VariableDecl {
                name: "lives".to_string(),
                value: BehaviorLiteral::Int(5),
            },
        ],
    };
    step(&mut sys, &mut world);
    assert_eq!(
        var(&sys, "score"),
        3,
        "the run's count carried and advanced"
    );
    assert_eq!(var(&sys, "lives"), 5, "the edited declaration took effect");
}

// The path table an observer resolves trace events through is a compile
// product, so an edit that recompiles republishes it. Without that the panel
// would light rows from a body the world no longer runs.
#[test]
fn the_trace_path_table_is_republished_after_an_edit() {
    let one = Behavior {
        on: BehaviorSource::Tick,
        body: vec![set_var("n", 1, false)],
        ..Default::default()
    };
    let two = Behavior {
        body: vec![set_var("n", 1, false), set_var("m", 1, false)],
        ..one.clone()
    };
    let mut world = world_with(vec![one]);
    world.insert_resource(TraceRequest::default());
    let mut sys = system(&mut world);
    step(&mut sys, &mut world);
    assert_eq!(world.resource::<TracePaths>().unwrap().0[0].1.len(), 1);

    edit_behavior(&mut world, 0, two);
    step(&mut sys, &mut world);
    assert_eq!(
        world.resource::<TracePaths>().unwrap().0[0].1.len(),
        2,
        "the new body's nodes are addressable"
    );
}

// A delayed run is a run of the body it was scheduled against, so the edit that
// replaced that body takes its pending run with it, while a neighbor's run
// follows its program to wherever the new list holds it.
#[test]
fn a_pending_run_follows_its_program_or_goes_with_it() {
    let delayed = |var| Behavior {
        on: BehaviorSource::Tick,
        once: true,
        delay: 1.0,
        body: vec![set_var(var, 1, true)],
        ..Default::default()
    };
    let mut world = world_with(vec![delayed("gone"), delayed("kept")]);
    let mut sys = system(&mut world);
    step(&mut sys, &mut world);
    assert_eq!(
        sys.pending.len(),
        2,
        "both firings are waiting out their delay"
    );

    edit_behavior(&mut world, 0, delayed("edited"));
    step(&mut sys, &mut world);
    assert_eq!(
        sys.pending.iter().map(|p| p.program).collect::<Vec<_>>(),
        vec![1, 0],
        "the survivor keeps its place; the edited body scheduled a fresh run"
    );
}

// A frozen world still adopts the edit: the reseed runs ahead of the freeze
// gate, so Play resumes on the edited bodies rather than the ones the world
// was built with.
#[test]
fn a_frozen_world_adopts_an_edit_before_it_resumes() {
    let mut world = world_with(vec![counter("n", 1)]);
    let mut sys = system(&mut world);
    world.insert_resource(MenuActive(true));
    edit_behavior(&mut world, 0, counter("n", 9));
    step(&mut sys, &mut world);
    assert_eq!(var(&sys, "n"), 0, "a frozen world still fires nothing");

    world.insert_resource(MenuActive(false));
    step(&mut sys, &mut world);
    assert_eq!(var(&sys, "n"), 9);
}

// A UI action on a `var:` binding changes the variable before the next tick,
// and the changed values are republished for bound labels to read.
#[test]
fn ui_variable_commands_apply_and_republish() {
    use crate::components::{UiValue, ValueOp, VariableCommand, VariableValues};

    let mut world = world_with_vars(
        vec![Behavior {
            on: BehaviorSource::Tick,
            body: vec![],
            ..Default::default()
        }],
        vec![
            ("score", BehaviorLiteral::Int(1)),
            ("on", BehaviorLiteral::Bool(false)),
        ],
    );
    let mut sys = system(&mut world);
    let published = |world: &World, name: &str| {
        world
            .resource::<VariableValues>()
            .and_then(|v| v.values.get(name).cloned())
    };
    assert_eq!(
        published(&world, "score"),
        Some(UiValue::Int(1)),
        "published at init"
    );

    let send = |world: &mut World, name: &str, op| {
        world
            .context()
            .events_mut::<VariableCommand>()
            .send(VariableCommand {
                name: name.to_string(),
                op,
            });
    };
    send(&mut world, "score", ValueOp::Add(2.0));
    send(&mut world, "on", ValueOp::Flip);
    send(&mut world, "on", ValueOp::Add(1.0));
    send(&mut world, "missing", ValueOp::Flip);
    sys.step(&mut world.context());
    assert_eq!(var(&sys, "score"), 3);
    assert_eq!(
        var_val(&sys, "on"),
        Val::Bool(true),
        "an add to a bool is refused"
    );
    assert_eq!(published(&world, "score"), Some(UiValue::Int(3)));
    assert_eq!(published(&world, "on"), Some(UiValue::Bool(true)));
}

// A tick reads the keys the frame's input holds, and none without input.
#[test]
fn a_tick_reads_the_held_keys_the_frame_input_publishes() {
    use crate::components::{FrameInput, InputKey};
    use crate::input::held_keys::HeldKeys;

    let mut world = world_with(vec![Behavior {
        on: BehaviorSource::Tick,
        body: vec![BehaviorNode::If {
            cond: BehaviorExpr::Held(InputKey::Up),
            then: vec![set_var("up", 1, true)],
            otherwise: Vec::new(),
        }],
        ..Default::default()
    }]);
    let mut sys = system(&mut world);
    tick(&mut sys, &mut world, 0.016);
    world.insert_resource(FrameInput {
        held: HeldKeys::NONE.with(InputKey::Up),
        ..Default::default()
    });
    tick(&mut sys, &mut world, 0.016);
    assert_eq!(var(&sys, "up"), 1);
}
