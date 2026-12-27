//! Which shader buckets each frame slot's view can pick, noted as the slot's
//! cull is written and read as its draws are recorded.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::gfx::render_types::GpuCullVariants;
use crate::render::shader::world_pipelines::WorldPipelines;

/// A bit per bucket for each frame slot (see [`GpuCullVariants::live_buckets`]).
pub struct LiveBuckets(Vec<AtomicU64>);

impl LiveBuckets {
    /// `slots` frame slots, each able to pick every bucket until noted.
    pub fn new(slots: usize) -> Self {
        Self((0..slots).map(|_| AtomicU64::new(u64::MAX)).collect())
    }

    /// Note the buckets frame slot `slot`'s view can pick. A slot past the last
    /// is ignored.
    pub fn note(&self, slot: usize, live: u64) {
        if let Some(bits) = self.0.get(slot) {
            bits.store(live, Ordering::Relaxed);
        }
    }

    /// The buckets past the default whose regions draw in frame slot `slot`:
    /// installed in `pipelines`, holding records in `variants`, and pickable in
    /// that slot's view.
    pub fn drawn<P>(
        &self,
        slot: usize,
        variants: &GpuCullVariants,
        pipelines: &WorldPipelines<P>,
    ) -> impl Iterator<Item = usize> {
        let live = self
            .0
            .get(slot)
            .map_or(u64::MAX, |bits| bits.load(Ordering::Relaxed));
        variants.drawn_buckets(live, pipelines.resident_buckets())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_slot_draws_the_buckets_noted_for_it() {
        let live = LiveBuckets::new(2);
        let mut variants = GpuCullVariants::default();
        for region in &mut variants.regions[1..=3] {
            region.count = 1;
        }
        // Bucket 2 is not installed.
        let pipelines = WorldPipelines::new(alloc::vec![Some(()), None, Some(())]);
        let drawn = |slot| -> Vec<usize> { live.drawn(slot, &variants, &pipelines).collect() };
        live.note(1, 1 << 3);
        live.note(2, 0);
        assert_eq!(drawn(0), [1, 3]);
        assert_eq!(drawn(1), [3]);
        assert_eq!(drawn(2), [1, 3]);
    }
}
