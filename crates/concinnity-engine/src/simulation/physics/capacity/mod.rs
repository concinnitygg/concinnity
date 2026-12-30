// What the driver reserves for a world's physics: the blob's shipped budget,
// or the same counts scanned off the components, both through
// `PhysicsBudget::derive` so the two can be checked against each other.

mod derive;

use concinnity_core::math::SaturatingFrom;
pub use derive::{PhysicsBudget, PhysicsCounts};

use alloc::collections::BTreeSet;

use crate::simulation::physics::{BodyHandle, ContactHit, SensorCrossing, Simulation};
use concinnity_core::memory::{Ledger, MemTag, Realm};
use core::num::NonZeroU64;

use crate::blob::PhysicsBudgetRecord;
use crate::components::{
    BodyDynamics, Camera3D, CharacterRig, Collider, PhysicsJoint, Planet, Prop, Terrain, Transform,
    TriggerVolume,
};
use crate::ecs::asset_id::AssetId;
use crate::ecs::{Entity, PipelineContext, Ref};

use super::props::{PropCollSnap, PropPhysics};
use super::rig::RigPhysics;

// Contacts one dynamic body can report in a single tick. A body wedged against
// several neighbors reports one per pair; four keeps the drain scratch from
// growing mid-frame without reserving for a pile-up.
const CONTACTS_PER_DYNAMIC_BODY: usize = 4;
// A sensor reports at most an entry and an exit per body crossing it.
const CROSSINGS_PER_SENSOR: usize = 2;

/// The budget a shipped record describes.
pub(crate) fn budget_of(record: &PhysicsBudgetRecord) -> PhysicsBudget {
    PhysicsBudget {
        ground: record.ground,
        fixed: record.fixed,
        dynamic: record.dynamic,
        kinematic: record.kinematic,
        sensors: record.sensors,
        joints: record.joints,
        anchors: record.anchors,
        spawn_headroom: record.spawn_headroom,
    }
}

/// The record a budget ships as. Cook writes the shipped copy; this is the
/// inverse the tests compare against.
#[cfg(test)]
pub(crate) fn record_of(budget: &PhysicsBudget) -> PhysicsBudgetRecord {
    PhysicsBudgetRecord {
        ground: budget.ground,
        fixed: budget.fixed,
        dynamic: budget.dynamic,
        kinematic: budget.kinematic,
        sensors: budget.sensors,
        joints: budget.joints,
        anchors: budget.anchors,
        spawn_headroom: budget.spawn_headroom,
    }
}

/// Count the world's physics content off its loaded components, mirroring what
/// [`PhysicsSystem`](super::PhysicsSystem)'s init goes on to build.
///
/// Must run before init drains the `PhysicsJoint` column.
pub(crate) fn scan_counts(ctx: &PipelineContext<'_>) -> PhysicsCounts {
    // A body is built per collider-bearing entity that also has a transform to
    // place it at, and it simulates freely when the entity carries dynamics.
    let bodies: BTreeSet<Entity> = ctx
        .join2::<Collider, Transform>()
        .map(|(e, ..)| e)
        .collect();
    let dynamics: BTreeSet<Entity> = ctx
        .query_with_entity::<BodyDynamics>()
        .map(|(e, _)| e)
        .collect();
    let dynamic_colliders =
        u32::saturating_from(bodies.iter().filter(|e| dynamics.contains(e)).count());

    let has_body = |body: Ref<Prop>| {
        ctx.entity_of(body.id())
            .is_some_and(|entity| bodies.contains(&entity))
    };

    // The planet is counted whether or not its patch was built, as cook cannot
    // tell a camera that starts off the planet.
    let planet = usize::from(ctx.query::<Planet>().next().is_some());

    let mut counts = PhysicsCounts {
        grounds: u32::saturating_from(ctx.query::<Terrain>().count() + planet),
        static_colliders: u32::saturating_from(bodies.len()) - dynamic_colliders,
        dynamic_colliders,
        trigger_volumes: u32::saturating_from(ctx.query::<TriggerVolume>().count()),
        rig_capsules: u32::saturating_from(ctx.query::<CharacterRig>().count()),
        ..PhysicsCounts::default()
    };

    for joint in ctx.query::<PhysicsJoint>() {
        if !joint.body_a.is_some_and(has_body) {
            continue;
        }
        match joint.body_b {
            Some(body_b) if has_body(body_b) => counts.joints += 1,
            Some(_) => {}
            None => {
                counts.joints += 1;
                counts.world_anchored_joints += 1;
            }
        }
    }

    if player_camera(ctx).is_some() {
        counts.player_capsules = 1;
    }

    counts
}

/// The camera a player capsule is reserved for: the first declared one, unless
/// it orbits a followed character instead.
pub(crate) fn player_camera<'a>(ctx: &'a PipelineContext<'_>) -> Option<&'a Camera3D> {
    ctx.query::<Camera3D>().next().filter(|camera| {
        camera
            .controller
            .as_ref()
            .is_none_or(|ctrl| ctrl.follow.is_none())
    })
}

/// How many entries each of the driver's containers reserves for a budget.
///
/// Everything the driver holds per body is sized from here once at init and
/// never grown, so a container that outgrows its entry is a budget that was
/// counted wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DriverCapacities {
    /// Prop bodies: the authored colliders plus the runtime-spawn headroom.
    pub(crate) props: usize,
    /// Entities refused a body, at most the headroom's worth of spawns.
    pub(crate) refused: usize,
    /// Dynamic props, whose blended poses are written back each frame.
    pub(crate) sampled: usize,
    /// The per-tick scan for freshly spawned collider-bearing entities.
    pub(crate) new_props: usize,
    /// Character rig capsules.
    pub(crate) rigs: usize,
    /// Root-motion displacements waiting for a tick, one per rig.
    pub(crate) root_motions: usize,
    /// Contact hits drained per tick.
    pub(crate) contacts: usize,
    /// Body pairs the frame's contact batching and refractory gate track.
    pub(crate) contact_pairs: usize,
    /// Sensor crossings drained per frame.
    pub(crate) sensor_crossings: usize,
    /// Sensor tag -> trigger volume entries.
    pub(crate) sensor_filters: usize,
}

impl DriverCapacities {
    /// Derive the reservations a budget implies.
    pub(crate) fn derive(budget: &PhysicsBudget) -> Self {
        // The ground is built directly, not as props, so it is left out here.
        let statics = budget.fixed as usize;
        let headroom = budget.spawn_headroom as usize;
        let dynamic = budget.dynamic as usize + headroom;
        Self {
            props: statics + dynamic,
            refused: headroom,
            sampled: dynamic,
            new_props: headroom,
            rigs: budget.kinematic as usize,
            root_motions: budget.kinematic as usize,
            contacts: dynamic * CONTACTS_PER_DYNAMIC_BODY,
            contact_pairs: dynamic * CONTACTS_PER_DYNAMIC_BODY,
            sensor_crossings: budget.sensors as usize * CROSSINGS_PER_SENSOR,
            sensor_filters: budget.sensors as usize,
        }
    }
}

// Bytes a `Vec<T>` of `capacity` holds. Every container the driver reserves is
// one of these, including the lookup indices (see `super::index`), so the sum
// below is exact rather than a table's load-factor estimate.
fn vec_bytes<T>(capacity: usize) -> u64 {
    (capacity as u64).saturating_mul(size_of::<T>() as u64)
}

/// Host bytes the driver's own containers hold once a budget is reserved.
///
/// The simulation reserves against the same budget and reports its own bytes;
/// [`publish_reservation`] adds the two.
pub(crate) fn reserved_bytes(budget: &PhysicsBudget) -> u64 {
    let caps = DriverCapacities::derive(budget);
    vec_bytes::<PropPhysics>(caps.props)
        + vec_bytes::<(BodyHandle, Entity)>(caps.props)
        + vec_bytes::<(Entity, BodyHandle)>(caps.props)
        + vec_bytes::<Entity>(caps.refused)
        + vec_bytes::<(Entity, [f32; 3], [f32; 3])>(caps.sampled)
        + vec_bytes::<(Entity, PropCollSnap)>(caps.new_props)
        + vec_bytes::<RigPhysics>(caps.rigs)
        + vec_bytes::<crate::components::RootMotionEvent>(caps.root_motions)
        + vec_bytes::<ContactHit>(caps.contacts)
        + vec_bytes::<SensorCrossing>(caps.sensor_crossings)
        + vec_bytes::<((BodyHandle, BodyHandle), ContactHit)>(caps.contact_pairs)
        + vec_bytes::<((BodyHandle, BodyHandle), u64)>(caps.contact_pairs)
        + vec_bytes::<(u64, (AssetId, crate::components::TriggerFilter))>(caps.sensor_filters)
}

/// Report the reservation under the physics tag: the driver's containers plus
/// the simulation's own storage, which is only knowable once `world` is built.
/// Republished rather than accumulated, so the row is what physics holds now.
pub(crate) fn publish_reservation(ledger: &Ledger, budget: &PhysicsBudget, world: &Simulation) {
    let driver = reserved_bytes(budget);
    let simulation = world.reserved_bytes();
    let bytes = driver.saturating_add(simulation);
    ledger.set(MemTag::Physics, Realm::Host, bytes);
    // Both sides are reserved from the budget at init, so the reservation is
    // both what is held and the ceiling it is held against.
    ledger.set_budget(MemTag::Physics, Realm::Host, NonZeroU64::new(bytes));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget(counts: PhysicsCounts, headroom: u32) -> PhysicsBudget {
        PhysicsBudget::derive(&counts, headroom)
    }

    #[test]
    fn a_record_round_trips_through_the_budget_it_describes() {
        let original = budget(
            PhysicsCounts {
                grounds: 2,
                static_colliders: 7,
                dynamic_colliders: 3,
                trigger_volumes: 2,
                joints: 1,
                world_anchored_joints: 1,
                player_capsules: 1,
                rig_capsules: 4,
            },
            12,
        );
        assert_eq!(budget_of(&record_of(&original)), original);
    }

    #[test]
    fn capacities_hold_the_authored_content_plus_the_headroom() {
        let caps = DriverCapacities::derive(&budget(
            PhysicsCounts {
                grounds: 3,
                static_colliders: 5,
                dynamic_colliders: 2,
                trigger_volumes: 3,
                player_capsules: 1,
                rig_capsules: 2,
                ..PhysicsCounts::default()
            },
            10,
        ));
        assert_eq!(caps.props, 5 + 2 + 10, "statics, dynamics, and spawns");
        assert_eq!(caps.sampled, 2 + 10, "only dynamic props are written back");
        assert_eq!(caps.refused, 10);
        assert_eq!(caps.new_props, 10);
        assert_eq!(caps.rigs, 3, "the player capsule plus two rigs");
        assert_eq!(caps.sensor_filters, 3);
        assert!(caps.contacts > 0 && caps.sensor_crossings > 0);
    }

    // The ground is built directly, so it must not inflate the prop containers.
    #[test]
    fn an_empty_world_reserves_no_prop_capacity() {
        let caps = DriverCapacities::derive(&budget(PhysicsCounts::default(), 0));
        assert_eq!(caps.props, 0);
        assert_eq!(caps.sampled, 0);
        assert_eq!(caps.contacts, 0);
    }

    #[test]
    fn reserved_bytes_grow_with_the_budget_they_describe() {
        let empty = reserved_bytes(&budget(PhysicsCounts::default(), 0));
        assert_eq!(empty, 0, "a floor-only world holds nothing per body");

        let small = reserved_bytes(&budget(
            PhysicsCounts {
                static_colliders: 4,
                ..PhysicsCounts::default()
            },
            0,
        ));
        assert!(small > 0);

        let with_headroom = reserved_bytes(&budget(
            PhysicsCounts {
                static_colliders: 4,
                ..PhysicsCounts::default()
            },
            64,
        ));
        assert!(
            with_headroom > small,
            "headroom is reserved, not borrowed later"
        );
    }

    // The ledger row is the whole reservation -- the driver's containers and
    // the simulation's storage -- republished rather than accumulated.
    #[test]
    fn the_published_row_counts_the_simulation_as_well_as_the_driver() {
        let ledger = Ledger::new();
        let budget = budget(
            PhysicsCounts {
                static_colliders: 8,
                dynamic_colliders: 4,
                ..PhysicsCounts::default()
            },
            16,
        );
        let world = Simulation::with_capacity(budget.body_cap() as usize);
        publish_reservation(&ledger, &budget, &world);

        let driver = reserved_bytes(&budget);
        let usage = ledger.usage(MemTag::Physics, Realm::Host);
        assert!(driver > 0, "a world with bodies holds something");
        assert_eq!(usage.bytes, driver + world.reserved_bytes());
        assert!(
            usage.bytes > driver,
            "the simulation reserves against the same budget"
        );
        assert_eq!(
            usage.budget,
            NonZeroU64::new(usage.bytes),
            "everything is reserved at init, so usage is the ceiling"
        );
    }

    #[test]
    fn a_reservation_is_its_entries_times_their_size() {
        assert_eq!(vec_bytes::<u32>(0), 0);
        assert_eq!(vec_bytes::<u32>(10), 40);
        assert_eq!(vec_bytes::<(u64, u64)>(8), 128);
    }
}
