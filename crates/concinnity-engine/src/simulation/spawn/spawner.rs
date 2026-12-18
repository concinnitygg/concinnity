//! The `Spawner` asset: the authored args a world declares, and the runtime
//! component (with its spawn accumulator) they bake into.

use crate::components::Prop;
use crate::ecs::Ref;
use crate::ecs::asset_id::AssetId;
use concinnity_core::math::SaturatingFrom;

/// Periodically instantiates copies of an existing placement at this entity's
/// position.
///
/// A spawner clones `template` (the name of another placement in the world)
/// every `interval` seconds, giving each copy a `lifetime` after which it is
/// automatically removed. Pairing a short lifetime with a short interval keeps a
/// bounded population churning (an enemy wave, a particle of debris, a fountain
/// of props) and is what exercises GPU draw-slot recycling: each expiry frees a
/// slot the next spawn reuses.
///
/// At most 16 copies appear in one frame. A frame so long that more were due
/// drops the rest instead of making them up later.
///
/// The spawner's own `Transform` (its position) is where copies appear, so place
/// the spawner where you want the stream to originate.
#[derive(
    Debug,
    Clone,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
)]
#[serde(default)]
pub struct SpawnerArgs {
    /// The [Prop](#prop) placement to copy on each spawn.
    #[asset(default = Ref::new(AssetId::default()))]
    pub template: Ref<Prop>,
    /// Seconds between spawns: at least 0.01, or 0 to never spawn.
    #[asset(default = 1.0)]
    pub interval: f32,
    /// Seconds each spawned copy lives before auto-removal; 0 keeps it forever.
    pub lifetime: f32,
}

/// The runtime `Spawner`: the authored fields of
/// [`cook::Spawner`](crate::components::cook::Spawner) plus its spawn accumulator.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, crate::blob::BlobForm)]
pub struct Spawner {
    /// Name of the placement to copy on each spawn.
    pub template: AssetId,
    /// Seconds between spawns.
    pub interval: f32,
    /// Seconds each spawned copy lives before auto-removal; 0 keeps it forever.
    pub lifetime: f32,
    /// Runtime: seconds accumulated toward the next spawn.
    pub elapsed: f32,
    /// Runtime: number of copies spawned so far.
    pub count: u32,
}

impl Spawner {
    /// The shortest interval a spawner keeps, in seconds. The cook refuses a
    /// shorter one, and one that reaches the runtime anyway is raised to it.
    pub const MIN_INTERVAL: f32 = 0.01;

    /// The most copies one spawner emits in a tick: enough to hold the shortest
    /// interval at any frame rate above 7, and few enough that a long hitch
    /// does not become a burst.
    pub const MAX_PER_TICK: u32 = 16;

    /// Translate the authored args into the runtime spawner: clamp the timing
    /// knobs and zero the runtime counters. Run by cook at build time (the
    /// baked blob record carries the result).
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the cook registry calls every component's `bake` with owned args"
    )]
    pub fn bake(args: SpawnerArgs) -> Self {
        Self {
            template: args.template.id(),
            interval: usable_interval(args.interval),
            lifetime: args.lifetime.max(0.0),
            elapsed: 0.0,
            count: 0,
        }
    }

    /// Advance the clock by `dt` and return how many copies are now due: one per
    /// whole interval elapsed, up to [`MAX_PER_TICK`](Self::MAX_PER_TICK).
    /// Intervals past that are dropped, so the clock always ends inside the
    /// current one.
    pub(crate) fn advance(&mut self, dt: f32) -> u32 {
        let interval = usable_interval(self.interval);
        if interval <= 0.0 {
            return 0;
        }
        let elapsed = self.elapsed + dt;
        if elapsed < interval {
            self.elapsed = elapsed;
            return 0;
        }
        let rest = elapsed % interval;
        // `elapsed - rest` is a whole number of intervals up to rounding.
        let whole = u32::saturating_from((elapsed - rest) / interval + 0.5);
        let due = whole.min(Self::MAX_PER_TICK);
        // A clock that was not finite has no remainder, so it starts over.
        self.elapsed = if rest.is_finite() { rest } else { 0.0 };
        self.count = self.count.saturating_add(due);
        due
    }
}

// The interval a spawner runs at: an authored one no shorter than the minimum,
// or 0 (never spawn) for one that is zero, negative or not a number.
fn usable_interval(interval: f32) -> f32 {
    if interval > 0.0 {
        interval.max(Spawner::MIN_INTERVAL)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spawner(interval: f32) -> Spawner {
        Spawner {
            template: AssetId(7),
            interval,
            lifetime: 0.0,
            elapsed: 0.0,
            count: 0,
        }
    }

    #[test]
    fn a_huge_step_emits_the_cap() {
        let mut s = spawner(0.5);
        assert_eq!(s.advance(1.0e9), Spawner::MAX_PER_TICK);
        assert_eq!(s.count, Spawner::MAX_PER_TICK);
    }

    // Only a blob the cook did not write can hold an interval this short.
    #[test]
    fn a_tiny_interval_runs_at_the_minimum() {
        let mut s = spawner(1e-40);
        assert_eq!(s.advance(Spawner::MIN_INTERVAL * 2.5), 2);
    }

    #[test]
    fn the_backlog_past_the_cap_is_dropped() {
        let mut s = spawner(0.5);
        assert_eq!(s.advance(100.25), Spawner::MAX_PER_TICK);
        assert_eq!(s.elapsed, 0.25, "only the current interval carries over");
        assert_eq!(s.advance(0.125), 0, "nothing is owed");
        assert_eq!(s.advance(0.125), 1, "and the cadence carries on");
    }

    #[test]
    fn a_clock_that_is_not_finite_starts_over() {
        for elapsed in [f32::NAN, f32::INFINITY] {
            let mut s = spawner(1.0);
            s.elapsed = elapsed;
            assert_eq!(s.advance(0.5), 0);
            assert_eq!(s.advance(1.0), 1);
        }
    }

    #[test]
    fn the_bake_raises_a_short_interval_to_the_minimum() {
        let baked = |interval| {
            Spawner::bake(SpawnerArgs {
                interval,
                ..Default::default()
            })
            .interval
        };
        assert_eq!(baked(0.001), Spawner::MIN_INTERVAL);
        assert_eq!(baked(0.0), 0.0, "zero still never spawns");
    }
}
