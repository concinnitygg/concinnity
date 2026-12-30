// What a `spawn` node's `bind` reaches, from the body that spawned the copy to
// the spawn system that creates it.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::BehaviorSystem;
use super::test_world::world_with;
use crate::components::{
    Behavior, BehaviorExpr, BehaviorNode, BehaviorSource, Collider, Hidden, Parent, PropCollider,
    PropInstance, RenderHandle, Transform, WakeRequest,
};
use crate::ecs::{Entity, EventCursor, Ref, System, World, asset_id::AssetId};
use crate::gfx::render_types::DrawIndex;
use crate::protocol::SimTiming;
use crate::render::frame::ops::RenderOps;
use crate::render::frame::queues::{ActiveRenderQueues, RenderQueues};
use crate::render::slots::render_slots::RenderSlots;
use crate::render::spawn::SpawnSystem;
use crate::simulation::behavior::Val;

const TEMPLATE: AssetId = AssetId(50);
const MISSING: AssetId = AssetId(51);

struct Fixture {
    world: World,
    behavior: BehaviorSystem,
    spawn: SpawnSystem,
    template: Entity,
}

impl Fixture {
    // One behavior run over every prop, in a world that can create copies of
    // TEMPLATE and holds `props` props.
    fn new(props: usize, body: Vec<BehaviorNode>) -> (Self, Vec<Entity>) {
        let mut world = world_with(vec![Behavior {
            on: BehaviorSource::Start,
            scope: vec!["Prop".into()],
            body,
            ..Behavior::default()
        }]);
        let template = world.push(Transform::default());
        world.insert(
            template,
            RenderHandle {
                draws: [DrawIndex(0)].into(),
            },
        );
        world.insert(template, Collider(PropCollider::default()));
        world.identify(template, TEMPLATE);
        let props = (0..props).map(|_| world.push(PropInstance)).collect();
        world.insert_resource(ActiveRenderQueues::new(RenderQueues {
            ops: RenderOps::default(),
            slots: RenderSlots::new(1, true, &[]),
        }));
        let mut behavior = BehaviorSystem::new();
        behavior.init(&mut world.context());
        let fixture = Self {
            world,
            behavior,
            spawn: SpawnSystem::new(),
            template,
        };
        (fixture, props)
    }

    fn step(&mut self, dt: f32) {
        self.behavior.tick(&mut self.world.context(), dt, dt);
        self.spawn.step(&mut self.world.context());
    }

    fn copies(&mut self) -> Vec<Entity> {
        let template = self.template;
        self.world
            .context()
            .query_with_entity::<RenderHandle>()
            .map(|(entity, _)| entity)
            .filter(|entity| *entity != template)
            .collect()
    }

    fn var(&self, name: &str) -> Val {
        let slot = self.behavior.var_table.slot_of(name).expect("a variable");
        self.behavior.vars[usize::from(slot)]
    }
}

fn spawn(template: AssetId) -> BehaviorNode {
    BehaviorNode::Spawn {
        template: Some(Ref::new(template)),
        position: [0.0, 1.0, 0.0],
        rotation_deg: [0.0, 90.0, 0.0],
        scale: [1.0; 3],
        lifetime: 0.0,
        bind: Some("made".into()),
    }
}

fn made() -> BehaviorExpr {
    BehaviorExpr::Bind("made".into())
}

fn despawn_made() -> BehaviorNode {
    BehaviorNode::Despawn { target: made() }
}

fn after(seconds: f32, body: Vec<BehaviorNode>) -> BehaviorNode {
    BehaviorNode::After {
        seconds: BehaviorExpr::Float(seconds),
        body,
    }
}

fn count(name: &str) -> BehaviorNode {
    BehaviorNode::Set {
        var: String::from(name),
        value: BehaviorExpr::Int(1),
        add: true,
    }
}

// Two runs in one tick, so each has to reach its own copy.
#[test]
fn later_nodes_act_on_the_copy_their_own_run_spawned() {
    let (mut fixture, props) = Fixture::new(
        2,
        vec![
            spawn(TEMPLATE),
            BehaviorNode::SetTransform {
                entity: made(),
                position: Some(BehaviorExpr::Add(
                    BehaviorExpr::Position(made().into()).into(),
                    BehaviorExpr::Vec3([4.0, 0.0, 0.0]).into(),
                )),
                rotation_deg: None,
                scale: None,
                cut: false,
            },
            BehaviorNode::Hide { target: made() },
            BehaviorNode::Reparent {
                child: made(),
                parent: Some(BehaviorExpr::SelfEntity),
            },
        ],
    );
    fixture.step(0.016);

    let copies = fixture.copies();
    let world = &fixture.world;
    let parents: Vec<_> = copies
        .iter()
        .filter_map(|&copy| world.get::<Parent>(copy).map(|p| p.0))
        .collect();
    assert_eq!(parents, props, "each run's copy is under its own prop");
    for copy in copies {
        let placed = world.get::<Transform>(copy).expect("a placed copy");
        assert_eq!(placed.position, [4.0, 1.0, 0.0]);
        assert_eq!(placed.rotation_deg, [0.0, 90.0, 0.0], "left as spawned");
        assert!(world.get::<Hidden>(copy).is_some());
    }
}

#[test]
fn a_deferred_block_reaches_the_copy() {
    let (mut fixture, _) = Fixture::new(1, vec![spawn(TEMPLATE), after(1.0, vec![despawn_made()])]);
    fixture.step(0.016);
    assert_eq!(fixture.copies().len(), 1);
    fixture.step(1.5);
    assert_eq!(fixture.copies().len(), 0);
}

#[test]
fn a_copy_despawned_by_its_own_body_is_never_created() {
    let (mut fixture, _) = Fixture::new(1, vec![spawn(TEMPLATE), despawn_made()]);
    let before = fixture.world.context().query::<Transform>().count();
    fixture.step(0.016);
    assert_eq!(fixture.world.context().query::<Transform>().count(), before);
    assert_eq!(fixture.copies().len(), 0);
}

// The name reads as a dead entity once the spawn made nothing, and an entity
// reparented under the copy stays where it was.
#[test]
fn a_spawn_that_makes_nothing_leaves_a_dead_name() {
    let (mut fixture, props) = Fixture::new(
        1,
        vec![
            spawn(MISSING),
            BehaviorNode::Reparent {
                child: BehaviorExpr::SelfEntity,
                parent: Some(made()),
            },
            after(
                1.0,
                vec![BehaviorNode::If {
                    cond: BehaviorExpr::Alive(made().into()),
                    then: vec![count("alive")],
                    otherwise: vec![count("dead")],
                }],
            ),
        ],
    );
    let before = fixture.world.context().query::<Transform>().count();
    fixture.step(0.016);
    assert_eq!(fixture.world.context().query::<Transform>().count(), before);
    assert!(fixture.world.get::<Parent>(props[0]).is_none());
    fixture.step(1.5);
    assert_eq!(fixture.var("dead"), Val::Int(1));
    assert_eq!(fixture.var("alive"), Val::Int(0));
}

// Physics steps before the copy exists, so a wake sent in the frame that spawned
// it would find no body, whichever of the frame's ticks asked.
#[test]
fn a_wake_waits_for_the_copy_to_be_created() {
    let wake = || BehaviorNode::Wake { target: made() };
    for (ticks, wake) in [(1, wake()), (2, after(0.0, vec![wake()]))] {
        let (mut fixture, _) = Fixture::new(1, vec![spawn(TEMPLATE), wake]);
        fixture.world.insert_resource(SimTiming {
            ticks,
            ..SimTiming::default()
        });
        let mut cursor = EventCursor::default();
        let mut woken = Vec::new();
        for _ in 0..3 {
            fixture.behavior.step(&mut fixture.world.context());
            let ctx = fixture.world.context();
            let sent: Vec<Entity> = ctx
                .events::<WakeRequest>()
                .map_or_default(|events| events.read(&mut cursor).map(|r| r.target).collect());
            woken.push(sent);
            fixture.spawn.step(&mut fixture.world.context());
        }
        let copies = fixture.copies();
        assert_eq!(copies.len(), 1);
        assert_eq!(woken, [vec![], copies, vec![]], "{ticks} ticks a frame");
    }
}
