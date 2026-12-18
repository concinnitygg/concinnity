// The per-frame allocation gate: pins steady-state heap churn so a change that
// reintroduces per-frame allocation fails. Each pin uses `quietest_allocs`, since
// other test threads share the counters.

use concinnity_engine::components::{
    Behavior, BehaviorExpr, BehaviorLiteral, BehaviorLocal, BehaviorNode, BehaviorQuery,
    BehaviorSource, Binding, Collider, PhysicsConfig, Prop, PropCollider, TextLabel, Transform,
    UiValue, VariableDecl, VariableValues, Variables,
};
use concinnity_engine::ecs::World;
use concinnity_runtime::SYSTEMS;

const WARMUP_FRAMES: usize = 64;

// The pinned heap cost of one `World::step` of the static world below: zero.
// Re-pin only with an explanation in the commit message.
const STATIC_WORLD_ALLOCS_PER_FRAME: u64 = 0;

// A headless static world: nothing moves, nothing spawns, nothing streams.
// Props give the behavior scope a real population, the colliders give physics
// a settled static scene, and the tick behavior keeps the eval path hot
// without changing world state.
fn static_world() -> World {
    let mut world = World::new();
    world.add_component(Behavior {
        on: BehaviorSource::Tick,
        body: vec![BehaviorNode::Set {
            var: "beat".into(),
            value: BehaviorExpr::Int(1),
            add: true,
        }],
        ..Default::default()
    });
    for i in 0..200 {
        world.add_component(Prop {
            position: [i as f32 * 2.0, 0.5, 0.0],
            ..Default::default()
        });
    }
    // The variable the behavior moves every tick, shown by a bound label, and
    // a vector variable published beside it.
    world.add_component(Variables {
        vars: vec![
            VariableDecl {
                name: "beat".into(),
                value: BehaviorLiteral::Int(0),
            },
            VariableDecl {
                name: "spot".into(),
                value: BehaviorLiteral::Vec3([1.0, 2.0, 3.0]),
            },
        ],
    });
    world.add_component(TextLabel {
        text_binding: Some(Binding::Var("beat".into())),
        ..Default::default()
    });
    world.add_component(PhysicsConfig::default());
    for i in 0..8 {
        let e = world.push(Transform {
            position: [i as f32 * 25.0, 0.0, 0.0],
            rotation_deg: [0.0; 3],
            scale: [1.0; 3],
        });
        world.insert(
            e,
            Collider(PropCollider {
                shape: concinnity_engine::components::PropColliderShape::Cuboid,
                half_extents: [10.0, 0.5, 10.0],
                ..Default::default()
            }),
        );
    }
    world
}

// A static world's steady-state frame must stay at the pinned allocation
// count. This is the audit's guardrail: the sim-side systems run every frame
// against unchanged state, so their working memory must be persistent buffers
// or frame scratch, not fresh heap blocks.
#[test]
fn static_world_frame_allocs_stay_pinned() {
    let mut world = static_world();
    world.start(SYSTEMS).unwrap();
    for _ in 0..WARMUP_FRAMES {
        world.step();
    }

    let min = concinnity_testing::quietest_allocs(STATIC_WORLD_ALLOCS_PER_FRAME, || {
        world.step();
    });
    assert_eq!(
        min,
        STATIC_WORLD_ALLOCS_PER_FRAME,
        "static world's quietest frame allocated {min} times \
         (pinned at {STATIC_WORLD_ALLOCS_PER_FRAME}); a per-frame allocation crept in.\n\
         last frame by system: {:?}",
        world.profile().system_allocs(),
    );
    // The bound label kept up with the variable the whole time.
    let shown = world
        .query::<TextLabel>()
        .find(|l| l.text_binding.is_some())
        .map_or_default(|l| l.content.clone());
    assert!(
        shown.parse::<i32>().is_ok_and(|beat| beat > 0),
        "label shows {shown:?}"
    );
}

// The pinned heap cost of one `World::step` of the busy world below: zero.
// Re-pin only with an explanation in the commit message.
const BUSY_WORLD_ALLOCS_PER_FRAME: u64 = 0;

fn boxed(expr: BehaviorExpr) -> Box<BehaviorExpr> {
    Box::new(expr)
}

fn int_var(name: &str) -> VariableDecl {
    VariableDecl {
        name: name.into(),
        value: BehaviorLiteral::Int(0),
    }
}

fn bump(var: &str) -> BehaviorNode {
    BehaviorNode::Set {
        var: var.into(),
        value: BehaviorExpr::Int(1),
        add: true,
    }
}

// The static world, plus behaviors that reach every part of the VM a tick
// runs: a `for_each` over a declared query, `let` bindings, the spatial
// queries, an `after` deferred every tick and resumed once its wait is up, and
// a scoped behavior writing each prop's own local. The world's state stays
// bounded, so a settled tick has nothing new to make room for.
fn busy_world() -> World {
    let mut world = static_world();
    let props = || {
        vec![BehaviorQuery {
            name: "props".into(),
            has: vec!["Prop".into()],
        }]
    };
    let origin = || boxed(BehaviorExpr::Vec3([0.0; 3]));
    world.add_component(Behavior {
        on: BehaviorSource::Tick,
        queries: props(),
        body: vec![
            BehaviorNode::ForEach {
                query: "props".into(),
                bind: "p".into(),
                body: vec![BehaviorNode::If {
                    cond: BehaviorExpr::Lt(
                        boxed(BehaviorExpr::Distance(
                            boxed(BehaviorExpr::Bind("p".into())),
                            boxed(BehaviorExpr::First("props".into())),
                        )),
                        boxed(BehaviorExpr::Float(10.0)),
                    ),
                    then: vec![bump("close")],
                    otherwise: Vec::new(),
                }],
            },
            BehaviorNode::Let {
                name: "near".into(),
                value: BehaviorExpr::Nearest {
                    query: "props".into(),
                    of: origin(),
                },
            },
            BehaviorNode::Set {
                var: "within".into(),
                value: BehaviorExpr::CountWithin {
                    query: "props".into(),
                    of: origin(),
                    radius: boxed(BehaviorExpr::Float(50.0)),
                },
                add: false,
            },
            BehaviorNode::After {
                seconds: BehaviorExpr::Float(0.05),
                body: vec![BehaviorNode::If {
                    cond: BehaviorExpr::Alive(boxed(BehaviorExpr::Bind("near".into()))),
                    then: vec![bump("late")],
                    otherwise: Vec::new(),
                }],
            },
        ],
        ..Default::default()
    });
    world.add_component(Behavior {
        on: BehaviorSource::Tick,
        scope: vec!["Prop".into()],
        locals: vec![BehaviorLocal {
            name: "age".into(),
            value: BehaviorLiteral::Float(0.0),
        }],
        body: vec![BehaviorNode::SetLocal {
            local: "age".into(),
            value: BehaviorExpr::Dt,
            add: true,
        }],
        ..Default::default()
    });
    world.add_component(Variables {
        vars: vec![int_var("close"), int_var("within"), int_var("late")],
    });
    world
}

// A busy world's steady-state frame must stay at the pinned allocation count
// too: iterating a query, capturing a frame for a deferred block and resuming
// it, and asking spatial questions all reuse the system's buffers.
#[test]
fn busy_world_frame_allocs_stay_pinned() {
    let mut world = busy_world();
    world.start(SYSTEMS).unwrap();
    for _ in 0..WARMUP_FRAMES {
        world.step();
    }

    let min = concinnity_testing::quietest_allocs(BUSY_WORLD_ALLOCS_PER_FRAME, || {
        world.step();
    });
    assert_eq!(
        min,
        BUSY_WORLD_ALLOCS_PER_FRAME,
        "busy world's quietest frame allocated {min} times \
         (pinned at {BUSY_WORLD_ALLOCS_PER_FRAME}); a per-frame allocation crept in.\n\
         last frame by system: {:?}",
        world.profile().system_allocs(),
    );
    // Every path the pin covers ran: the loop matched props, the spatial
    // count saw them, and deferred blocks resumed on the frame they captured.
    let published = world
        .resource::<VariableValues>()
        .expect("the behavior system publishes its variables");
    for name in ["close", "within", "late"] {
        let value = published.values.get(name);
        assert!(
            matches!(value, Some(UiValue::Int(n)) if *n > 0),
            "{name} = {value:?}"
        );
    }
}

// The dev-build frame loop samples allocation deltas into the profile: the
// whole-frame count and one per-system entry beside each timing, in the same
// order. This is what the API's `profile` verb and the HUD read.
#[cfg(debug_assertions)]
#[test]
fn frame_loop_samples_alloc_deltas_into_the_profile() {
    let mut world = static_world();
    world.start(SYSTEMS).unwrap();
    world.step();
    // The per-system list rotates with the timings, so it is readable after
    // the second step; the frame total is written as each step ends.
    world.step();

    let profile = world.profile();
    assert!(profile.frame_allocs().is_some());
    let timed: Vec<&str> = profile.system_timings().iter().map(|&(n, _)| n).collect();
    let counted: Vec<&str> = profile.system_allocs().iter().map(|&(n, _)| n).collect();
    assert_eq!(timed, counted, "alloc entries mirror the timing entries");
    assert!(!counted.is_empty(), "the static world runs systems");
}
