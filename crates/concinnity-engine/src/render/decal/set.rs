//! The decal table the backends share. Holds one slot per decal id with a
//! tombstone free-list, keeps the GPU record of every slot packed in one
//! array a backend uploads whole, and tracks which frame-in-flight copy of
//! that array is still stale.

use alloc::vec;
use alloc::vec::Vec;

use crate::render::decal::{DecalRecord, MAX_DECALS};
use crate::render::light::cluster_range::farthest_corner;
use crate::render::slots::frame_dirty::FrameDirty;
use crate::render::slots::table::{AtCapacity, RemoveError, SlotTable};
use crate::render::uniforms::GpuDecal;
use concinnity_core::math::SaturatingFrom;

// One live decal. `aabb_*` is derived from `record` at insert and never
// recomputed: a decal's transform is fixed for the life of its slot.
struct Slot {
    record: DecalRecord,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
}

impl Slot {
    fn new(record: DecalRecord) -> Self {
        let (aabb_min, aabb_max) = record.aabb();
        Self {
            record,
            aabb_min,
            aabb_max,
        }
    }
}

/// The decals the forward pass stamps onto the surfaces it shades, addressed
/// by the slot id [`DecalSet::insert`] returns. That id is stable until
/// [`DecalSet::remove`] tombstones it, and is the decal's index in
/// [`DecalSet::take_upload`]'s records and its bit in a cluster's decal mask.
///
/// `capacity` caps the slot table, at [`MAX_DECALS`] at most; `frames` is the
/// backend's frames in flight, which sizes the upload tracking.
///
/// ```rust
/// # use concinnity_engine::transform::IDENTITY;
/// # use concinnity_engine::render::decal::{DecalRecord, DecalSet};
/// # let record = DecalRecord {
/// #     model: IDENTITY,
/// #     inv_model: IDENTITY,
/// #     texture_slot: 0,
/// #     tint: [1.0; 4],
/// # };
/// let mut decals = DecalSet::new(2, 2);
/// let id = decals.insert(record).expect("room for two");
/// assert_eq!(decals.count(), 1);
/// decals.remove(id).expect("live slot");
/// assert!(decals.is_empty());
/// ```
pub struct DecalSet {
    slots: SlotTable<Slot>,
    // One record per slot the table can hold; a slot that is not live holds
    // `GpuDecal::NONE`.
    rows: Vec<GpuDecal>,
    // One past the highest slot ever handed out.
    count: u32,
    // The texture pool size the rows' texture indices were resolved against.
    texture_count: u32,
    dirty: FrameDirty,
    // Whether the log already says the set is full.
    full_logged: bool,
}

impl DecalSet {
    /// A set that holds no decal and takes none, for a view or a backend
    /// without decals.
    pub const fn none() -> Self {
        Self {
            slots: SlotTable::new(0),
            rows: Vec::new(),
            count: 0,
            texture_count: 0,
            dirty: FrameDirty::new(0),
            full_logged: false,
        }
    }

    /// An empty set holding at most `capacity` slots, tracking uploads for
    /// `frames` frames in flight.
    pub fn new(capacity: usize, frames: usize) -> Self {
        let capacity = capacity.min(MAX_DECALS);
        Self {
            slots: SlotTable::new(capacity),
            rows: vec![GpuDecal::NONE; capacity],
            count: 0,
            texture_count: 0,
            dirty: FrameDirty::new(frames),
            full_logged: false,
        }
    }

    /// Place the world's authored `records`, in order. A set too small for
    /// them keeps the first that fit and logs once how many it left out.
    pub fn seed(&mut self, records: &[DecalRecord]) {
        let room = self
            .slots
            .capacity()
            .saturating_sub(self.slots.iter().count());
        if records.len() > room && !self.full_logged {
            self.full_logged = true;
            tracing::warn!(
                "decals: the world has {} decals and at most {} are shown; the last {} are left out",
                records.len(),
                self.slots.capacity(),
                records.len() - room
            );
        }
        for record in records.iter().take(room) {
            if self.insert(*record).is_err() {
                break;
            }
        }
    }

    /// Place `record` in a slot and return its id, reusing a tombstoned slot
    /// before growing the table so a spawn / despawn cycle stays bounded.
    /// Every frame's copy of the records is marked stale.
    ///
    /// # Errors
    ///
    /// Returns `AtCapacity` if the table has no free slot and cannot grow.
    /// The first such refusal of a set that holds decals is logged.
    pub fn insert(&mut self, record: DecalRecord) -> Result<usize, AtCapacity> {
        let id = match self.slots.insert(Slot::new(record)) {
            Ok(id) => id,
            Err(full) => {
                self.log_full();
                return Err(full);
            }
        };
        self.rows[id] = GpuDecal::new(&record, self.texture_count);
        self.count = self.count.max(u32::saturating_from(id + 1));
        self.dirty.mark_all();
        Ok(id)
    }

    // Say once that the set is full; later refusals stay quiet.
    fn log_full(&mut self) {
        let capacity = self.slots.capacity();
        if capacity == 0 || self.full_logged {
            return;
        }
        self.full_logged = true;
        tracing::warn!(
            "decals: the scene already holds {capacity} decals, the most it can show; \
             a decal added past that is left out"
        );
    }

    /// Tombstone the slot at `id`, freeing it for the next [`Self::insert`].
    ///
    /// # Errors
    ///
    /// Returns an error if `id` was never handed out or is already removed.
    pub fn remove(&mut self, id: usize) -> Result<(), RemoveError> {
        self.slots.remove(id)?;
        self.rows[id] = GpuDecal::NONE;
        self.dirty.mark_all();
        Ok(())
    }

    /// Carry every live decal into the frame `rebase` moves the world to,
    /// keeping its id; every frame's copy of the records is marked stale.
    pub fn rebase(&mut self, rebase: &crate::environment::planet::Rebase) {
        let texture_count = self.texture_count;
        for (id, slot) in self.slots.iter_mut() {
            let mut record = slot.record;
            record.model = rebase.apply_matrix(record.model);
            record.inv_model =
                crate::transform::mat4_mul(record.inv_model, rebase.inverse_matrix());
            *slot = Slot::new(record);
            self.rows[id] = GpuDecal::new(&record, texture_count);
        }
        self.dirty.mark_all();
    }

    /// The most decals the set holds.
    pub fn capacity(&self) -> usize {
        self.slots.capacity()
    }

    /// Whether no slot is live.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// How many records the binning kernel and the forward pass read: one past
    /// the highest slot ever handed out, or 0 while no decal is live. A
    /// tombstoned slot below it holds a record no point falls inside.
    pub fn count(&self) -> u32 {
        if self.slots.is_empty() { 0 } else { self.count }
    }

    /// The size in bytes of the whole record array, which a backend allocates
    /// each copy at.
    pub fn byte_len(&self) -> usize {
        size_of_val(self.rows.as_slice())
    }

    /// The farthest any live decal's box reaches from `point`, or 0 with none.
    pub fn reach_from(&self, point: [f32; 3]) -> f32 {
        self.slots
            .iter()
            .map(|(_, s)| farthest_corner(point, s.aabb_min, s.aabb_max))
            .fold(0.0, f32::max)
    }

    /// Every row of the table, live or not, as the shaders read it.
    pub fn records(&self) -> &[GpuDecal] {
        &self.rows
    }

    /// The records to write into `frame`'s copy, or `None` when that copy is
    /// already current. `texture_count` is the texture pool's size this frame;
    /// when it has changed, every record's texture index is resolved again.
    pub fn take_upload(&mut self, frame: usize, texture_count: u32) -> Option<&[GpuDecal]> {
        if texture_count != self.texture_count {
            self.texture_count = texture_count;
            for (id, slot) in self.slots.iter() {
                self.rows[id] = GpuDecal::new(&slot.record, texture_count);
            }
            self.dirty.mark_all();
        }
        self.dirty.take(frame).then_some(self.rows.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::decal::{decal_model_matrix, invert_decal_model};

    fn record_at(position: [f32; 3]) -> DecalRecord {
        let model = decal_model_matrix(position, [0.0; 3], [1.0; 3]);
        DecalRecord {
            model,
            inv_model: invert_decal_model(model).expect("unit decal inverts"),
            texture_slot: 0,
            tint: [1.0; 4],
        }
    }

    // A frame move carries every live decal's box and its inverse to where
    // the move says, keeps ids and tombstones, and re-arms the uploads.
    #[test]
    fn a_frame_move_carries_every_live_decal() {
        use crate::environment::planet::Rebase;
        let rebase = Rebase {
            rotation: concinnity_core::math::quat_from_axis_angle([1.0, 0.0, 0.0], 0.02),
            translation: [-1_000.0, 5.0, 3.0],
        };
        let mut set = DecalSet::new(4, 2);
        let a = set.insert(record_at([1_002.0, 0.0, -1.0])).unwrap();
        let gone = set.insert(record_at([0.0; 3])).unwrap();
        set.remove(gone).unwrap();
        assert!(set.take_upload(0, 1).is_some());
        set.rebase(&rebase);

        let slot = set.slots.get(a).unwrap();
        let corner = |m: crate::transform::Mat4, p: [f32; 3]| -> [f32; 3] {
            core::array::from_fn(|i| m[0][i] * p[0] + m[1][i] * p[1] + m[2][i] * p[2] + m[3][i])
        };
        let moved = corner(slot.record.model, [0.5, 0.5, 0.5]);
        let expected = rebase.apply_point([1_002.5, 0.5, -0.5]);
        assert!(
            (0..3).all(|i| (moved[i] - expected[i]).abs() < 1e-3),
            "{moved:?}"
        );
        let back = corner(slot.record.inv_model, moved);
        assert!((0..3).all(|i| (back[i] - 0.5).abs() < 1e-3), "{back:?}");
        let moved_row = GpuDecal::new(&slot.record, 1);
        assert!(
            set.slots.get(gone).is_none(),
            "a tombstone stays a tombstone"
        );
        let rows = set.take_upload(0, 1).expect("re-uploaded");
        assert_eq!(rows[a], moved_row);
        assert_eq!(rows[gone], GpuDecal::NONE);
    }

    #[test]
    fn an_empty_set_reads_no_record() {
        let decals = DecalSet::new(4, 2);
        assert!(decals.is_empty());
        assert_eq!(decals.count(), 0);
        assert_eq!(decals.byte_len(), 4 * size_of::<GpuDecal>());
    }

    #[test]
    fn the_capacity_never_passes_the_cluster_masks() {
        assert_eq!(DecalSet::new(usize::MAX, 1).capacity(), MAX_DECALS);
    }

    #[test]
    fn a_removed_slot_is_reused_before_the_table_grows() {
        let mut decals = DecalSet::new(2, 2);
        let first = decals.insert(record_at([0.0; 3])).expect("first slot");
        decals.insert(record_at([0.0; 3])).expect("second slot");
        decals.remove(first).expect("live slot");
        assert_eq!(decals.insert(record_at([0.0; 3])), Ok(first));
        // The table never grew past its capacity, so a third add still fails.
        assert_eq!(decals.insert(record_at([0.0; 3])), Err(AtCapacity));
    }

    #[test]
    fn remove_rejects_unknown_and_repeated_ids() {
        let mut decals = DecalSet::new(2, 2);
        assert_eq!(decals.remove(0), Err(RemoveError::OutOfRange));
        let id = decals.insert(record_at([0.0; 3])).expect("free slot");
        assert_eq!(decals.remove(id), Ok(()));
        assert_eq!(decals.remove(id), Err(RemoveError::AlreadyRemoved));
        assert!(decals.is_empty());
    }

    // The count spans every slot a live decal may sit in, and a tombstone
    // below it holds the record nothing falls inside.
    #[test]
    fn the_count_spans_tombstones_below_a_live_decal() {
        let mut decals = DecalSet::new(4, 1);
        let low = decals.insert(record_at([0.0; 3])).unwrap();
        let high = decals.insert(record_at([3.0, 0.0, 0.0])).unwrap();
        decals.remove(low).unwrap();
        assert_eq!(decals.count(), 2);
        let rows = decals.take_upload(0, 1).unwrap();
        assert_eq!(rows[low], GpuDecal::NONE);
        assert_ne!(rows[high], GpuDecal::NONE);
        decals.remove(high).unwrap();
        assert_eq!(decals.count(), 0);
    }

    #[test]
    fn a_change_uploads_once_per_frame_in_flight() {
        let mut decals = DecalSet::new(4, 3);
        let id = decals.insert(record_at([0.0; 3])).expect("free slot");
        for frame in 0..3 {
            assert!(decals.take_upload(frame, 1).is_some(), "frame {frame}");
        }
        // Steady state: the ring has caught up and every frame writes nothing.
        for frame in (0..3).cycle().take(9) {
            assert!(decals.take_upload(frame, 1).is_none(), "frame {frame}");
        }
        decals.remove(id).expect("live slot");
        for frame in 0..3 {
            assert!(decals.take_upload(frame, 1).is_some(), "frame {frame}");
        }
    }

    // A record's texture index follows the pool: an untextured decal reads the
    // white fallback past the real textures, wherever that sits this frame.
    #[test]
    fn a_resized_texture_pool_resolves_every_index_again() {
        use crate::gfx::render_types::NO_ALBEDO_SLOT;
        let mut decals = DecalSet::new(2, 1);
        let plain = decals
            .insert(DecalRecord {
                texture_slot: NO_ALBEDO_SLOT,
                ..record_at([0.0; 3])
            })
            .unwrap();
        assert_eq!(decals.take_upload(0, 3).unwrap()[plain].texture_index, 4);
        assert!(decals.take_upload(0, 3).is_none());
        assert_eq!(decals.take_upload(0, 5).unwrap()[plain].texture_index, 6);
    }

    #[test]
    fn the_reach_is_the_farthest_live_box_corner() {
        let mut decals = DecalSet::new(4, 1);
        assert_eq!(decals.reach_from([0.0; 3]), 0.0);
        decals.insert(record_at([10.0, 0.0, 0.0])).unwrap();
        let gone = decals.insert(record_at([50.0, 0.0, 0.0])).unwrap();
        decals.remove(gone).unwrap();
        let reach = decals.reach_from([0.0; 3]);
        let expected = (10.5f32 * 10.5 + 0.5).sqrt();
        assert!((reach - expected).abs() < 1e-4, "{reach}");
    }

    // A world with more decals than the set holds keeps the first ones, and a
    // decal added once it is full is refused and leaves them as they were.
    #[test]
    fn a_full_set_keeps_its_first_decals() {
        let mut decals = DecalSet::new(2, 1);
        let records = [
            record_at([1.0, 0.0, 0.0]),
            record_at([2.0, 0.0, 0.0]),
            record_at([3.0, 0.0, 0.0]),
        ];
        decals.seed(&records);
        assert_eq!(decals.count(), 2);
        let kept = decals.records().to_vec();
        assert_eq!(kept[0], GpuDecal::new(&records[0], 0));
        assert_eq!(kept[1], GpuDecal::new(&records[1], 0));
        assert_eq!(decals.insert(records[2]), Err(AtCapacity));
        assert_eq!(decals.insert(records[2]), Err(AtCapacity));
        assert_eq!(decals.records(), kept);
    }
}
