//! Every decal of a scene, by the id its caller removes it with.

use crate::environment::planet::Rebase;
use crate::gfx::render_types::albedo_pool_index;
use crate::render::decal::DecalRecord;
use crate::render::decal::tree::{DecalTree, NodeTest, Sphere};
use crate::render::slots::table::{AtCapacity, RemoveError, SlotTable};
use crate::render::uniforms::GpuDecal;
use crate::transform::Mat4;
use concinnity_core::math::SaturatingFrom;
use concinnity_core::math::vec3::length;

// One live decal, in the terms a view's records are written from.
struct LiveDecal {
    // The rows of the affine inverse model.
    world_to_box: [[f32; 4]; 3],
    tint: [f32; 4],
    texture_slot: usize,
    bounds: Sphere,
}

impl LiveDecal {
    fn new(record: &DecalRecord) -> Self {
        let m = record.inv_model;
        Self {
            world_to_box: core::array::from_fn(|row| [m[0][row], m[1][row], m[2][row], m[3][row]]),
            tint: record.tint,
            texture_slot: record.texture_slot,
            bounds: bounding_sphere(&record.model),
        }
    }

    fn rebase(&mut self, rebase: &Rebase, inverse: &Mat4) {
        for row in &mut self.world_to_box {
            let r = *row;
            *row = core::array::from_fn(|c| (0..4).map(|k| r[k] * inverse[c][k]).sum());
        }
        self.bounds.center = rebase.apply_point(self.bounds.center);
    }
}

// The sphere through the corners of the unit cube `model` places. The model's
// axes are perpendicular, so half the box's diagonal reaches every corner.
fn bounding_sphere(model: &Mat4) -> Sphere {
    let axis = |c: usize| length([model[c][0], model[c][1], model[c][2]]);
    Sphere {
        center: [model[3][0], model[3][1], model[3][2]],
        radius: 0.5 * length([axis(0), axis(1), axis(2)]),
    }
}

/// The decals a scene holds, as many as fit in memory, addressed by the slot
/// id [`DecalSet::insert`] returns. That id is stable until
/// [`DecalSet::remove`] tombstones it. Where decals overlap, a higher id is
/// stamped over a lower one.
///
/// A frame draws only the ones its views see, which
/// [`VisibleDecals`](super::VisibleDecals) picks.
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
/// let mut decals = DecalSet::new();
/// let id = decals.insert(record).expect("a free id");
/// assert_eq!(decals.len(), 1);
/// decals.remove(id).expect("live slot");
/// assert!(decals.is_empty());
/// ```
pub struct DecalSet {
    slots: SlotTable<LiveDecal>,
    tree: DecalTree,
}

impl Default for DecalSet {
    fn default() -> Self {
        Self::new()
    }
}

impl DecalSet {
    /// A set that holds no decal and takes none, for a view or a backend
    /// without decals.
    pub const fn none() -> Self {
        Self::with_capacity_limit(0)
    }

    /// An empty set.
    pub const fn new() -> Self {
        // Every id a 32-bit index can name.
        Self::with_capacity_limit(u32::MAX as usize)
    }

    const fn with_capacity_limit(capacity: usize) -> Self {
        Self {
            slots: SlotTable::new(capacity),
            tree: DecalTree::new(),
        }
    }

    /// Whether the set takes decals at all.
    pub fn takes_decals(&self) -> bool {
        self.slots.capacity() > 0
    }

    /// Place `record` in a slot and return its id, reusing a tombstoned slot
    /// before growing the table.
    ///
    /// # Errors
    ///
    /// Returns `AtCapacity` if the set takes no decals or is out of ids.
    pub fn insert(&mut self, record: DecalRecord) -> Result<usize, AtCapacity> {
        let slot = LiveDecal::new(&record);
        let bounds = slot.bounds;
        let id = self.slots.insert(slot)?;
        self.tree.insert(u32::saturating_from(id), bounds);
        Ok(id)
    }

    /// Tombstone the slot at `id`, freeing it for the next [`Self::insert`].
    ///
    /// # Errors
    ///
    /// Returns an error if `id` was never handed out or is already removed.
    pub fn remove(&mut self, id: usize) -> Result<(), RemoveError> {
        self.slots.remove(id)?;
        self.tree.remove(u32::saturating_from(id));
        Ok(())
    }

    /// Carry every live decal into the frame `rebase` moves the world to,
    /// keeping its id.
    pub fn rebase(&mut self, rebase: &Rebase) {
        let inverse = rebase.inverse_matrix();
        self.tree.clear();
        for (id, slot) in self.slots.iter_mut() {
            slot.rebase(rebase, &inverse);
            self.tree.insert(u32::saturating_from(id), slot.bounds);
        }
    }

    /// How many decals are live.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether no decal is live.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    // Hand the bounds of every decal in a node `test` enters to `visit`.
    pub(super) fn walk(&self, test: &impl NodeTest, visit: impl FnMut(u32, Sphere)) {
        self.tree.walk(test, visit);
    }

    // Decal `id` as the shaders read it, `fade` of it left and its image
    // resolved against a pool of `texture_count` textures; `None` when no such
    // decal is live.
    pub(crate) fn row(&self, id: u32, fade: f32, texture_count: u32) -> Option<GpuDecal> {
        let slot = self.slots.get(usize::saturating_from(id))?;
        Some(GpuDecal {
            world_to_box: slot.world_to_box,
            tint: slot.tint,
            texture_index: albedo_pool_index(slot.texture_slot, texture_count),
            fade,
            _pad: [0; 2],
        })
    }

    pub(super) fn bounds(&self, id: u32) -> Option<Sphere> {
        Some(self.slots.get(usize::saturating_from(id))?.bounds)
    }
}

/// A set holding a world's authored `records`, in order.
pub fn seeded_decals(records: &[DecalRecord]) -> DecalSet {
    let mut decals = DecalSet::new();
    for record in records {
        if decals.insert(*record).is_err() {
            break;
        }
    }
    decals
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::render_types::NO_ALBEDO_SLOT;
    use crate::render::decal::{decal_model_matrix, invert_decal_model};

    fn record(position: [f32; 3], rotation_deg: [f32; 3], size: [f32; 3]) -> DecalRecord {
        let model = decal_model_matrix(position, rotation_deg, size);
        DecalRecord {
            model,
            inv_model: invert_decal_model(model).expect("the box inverts"),
            texture_slot: 0,
            tint: [1.0; 4],
        }
    }

    fn record_at(position: [f32; 3]) -> DecalRecord {
        record(position, [0.0; 3], [1.0; 3])
    }

    fn to_box(row: &GpuDecal, p: [f32; 3]) -> [f32; 3] {
        row.world_to_box
            .map(|r| r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3])
    }

    fn corner(model: &Mat4, local: [f32; 3]) -> [f32; 3] {
        core::array::from_fn(|i| {
            model[0][i] * local[0] + model[1][i] * local[1] + model[2][i] * local[2] + model[3][i]
        })
    }

    // The rows are the inverse model's, so a point of the box lands on its
    // local coordinates.
    #[test]
    fn a_row_maps_world_points_into_the_box() {
        let r = record([4.0, 1.0, -2.0], [20.0, 50.0, -10.0], [2.0, 1.0, 3.0]);
        let mut set = DecalSet::new();
        let id = u32::saturating_from(set.insert(r).unwrap());
        let row = set.row(id, 0.25, 4).unwrap();
        let local = [0.25, -0.5, 0.4];
        let back = to_box(&row, corner(&r.model, local));
        assert!(
            (0..3).all(|i| (back[i] - local[i]).abs() < 1e-4),
            "{back:?}"
        );
        assert_eq!((row.texture_index, row.fade), (0, 0.25));
        assert_eq!(set.row(id + 1, 1.0, 4), None);
    }

    // An untextured decal reads the pool's white fallback, wherever that sits.
    #[test]
    fn a_row_without_an_image_reads_the_white_fallback() {
        let mut set = DecalSet::new();
        let plain = DecalRecord {
            texture_slot: NO_ALBEDO_SLOT,
            ..record_at([0.0; 3])
        };
        let id = u32::saturating_from(set.insert(plain).unwrap());
        assert_eq!(set.row(id, 1.0, 3).unwrap().texture_index, 4);
        assert_eq!(set.row(id, 1.0, 5).unwrap().texture_index, 6);
    }

    #[test]
    fn the_bounds_reach_every_corner_and_no_farther() {
        let r = record([4.0, 1.0, -2.0], [20.0, 50.0, -10.0], [2.0, 1.0, 3.0]);
        let bounds = LiveDecal::new(&r).bounds;
        for i in 0..8 {
            let local = core::array::from_fn(|axis| if i >> axis & 1 == 1 { 0.5 } else { -0.5 });
            let p = corner(&r.model, local);
            let d = length(core::array::from_fn(|i| p[i] - bounds.center[i]));
            assert!((d - bounds.radius).abs() < 1e-4, "{d} {bounds:?}");
        }
    }

    struct Everywhere;
    impl NodeTest for Everywhere {
        fn enters(&self, _: [f32; 3], _: f32, _: f32) -> bool {
            true
        }
    }

    // A frame move carries every live decal's box and bounds to where the move
    // says, where a view then finds them, and keeps ids and tombstones.
    #[test]
    fn a_frame_move_carries_every_live_decal() {
        let rebase = Rebase {
            rotation: concinnity_core::math::quat_from_axis_angle([1.0, 0.0, 0.0], 0.02),
            translation: [-1_000.0, 5.0, 3.0],
        };
        let mut set = DecalSet::new();
        let r = record_at([1_002.0, 0.0, -1.0]);
        let kept = u32::saturating_from(set.insert(r).unwrap());
        let gone = set.insert(record_at([0.0; 3])).unwrap();
        set.remove(gone).unwrap();
        set.rebase(&rebase);

        let moved = rebase.apply_point(corner(&r.model, [0.5; 3]));
        let back = to_box(&set.row(kept, 1.0, 1).unwrap(), moved);
        assert!((0..3).all(|i| (back[i] - 0.5).abs() < 1e-3), "{back:?}");
        let center = rebase.apply_point([1_002.0, 0.0, -1.0]);
        let bounds = set.bounds(kept).unwrap();
        assert_eq!(bounds.center, center);
        let mut found = alloc::vec::Vec::new();
        set.walk(&Everywhere, |id, sphere| found.push((id, sphere)));
        assert_eq!(found, [(kept, bounds)]);
        assert_eq!(set.row(u32::saturating_from(gone), 1.0, 1), None);
        assert_eq!(set.len(), 1);
    }

    #[test]
    fn a_removed_id_is_reused_and_a_repeated_remove_is_refused() {
        let mut set = DecalSet::new();
        assert_eq!(set.remove(0), Err(RemoveError::OutOfRange));
        let first = set.insert(record_at([0.0; 3])).unwrap();
        set.insert(record_at([0.0; 3])).unwrap();
        assert_eq!(set.remove(first), Ok(()));
        assert_eq!(set.remove(first), Err(RemoveError::AlreadyRemoved));
        assert_eq!(set.insert(record_at([0.0; 3])), Ok(first));
    }

    #[test]
    fn a_set_without_decals_refuses_one() {
        let mut set = DecalSet::none();
        assert!(!set.takes_decals());
        assert_eq!(set.insert(record_at([0.0; 3])), Err(AtCapacity));
        assert!(set.is_empty());
    }
}
