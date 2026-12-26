//! The decals each of a frame's views stamps: the ones it sees, the smallest
//! left out where a view sees more than it can hold.

use alloc::vec::Vec;

use crate::gfx::frustum::Frustum;
use crate::gfx::render_types::MAX_CLUSTERED_DECALS;
use crate::render::decal::DecalSet;
use crate::render::decal::tree::{NodeTest, Sphere};
use crate::render::planar_reflection::MAX_PLANAR_PLANES;
use crate::render::uniforms::GpuDecal;
use concinnity_core::math::SaturatingFrom;
use concinnity_core::math::vec3::{dot, length, sub};

/// Decals one view stamps at most, one bit each in a cluster's decal mask.
pub const MAX_VISIBLE_DECALS: usize = MAX_CLUSTERED_DECALS as usize;

/// Records a frame's views read at most: the camera's and every mirror's.
pub const MAX_DECAL_ROWS: usize = MAX_VISIBLE_DECALS * VIEWS;

// The camera, then the mirror planes by slot.
const VIEWS: usize = 1 + MAX_PLANAR_PLANES;

// The last of a view's places, over which decals fade by rank whether or not
// the view is full. A decal that loses its place was all but gone already.
const FADING_PLACES: usize = MAX_VISIBLE_DECALS / 8;

// The radius in pixels a decal is gone at, and the one it is whole from.
const GONE_PX: f32 = 0.5;
const WHOLE_PX: f32 = 1.0;

// How far past the frustum a decal is still picked, in pixels: the sub-pixel
// jitter and the edge of a pixel both reach past it.
const EDGE_PX: f32 = 2.0;

/// A camera decals are picked for.
#[derive(Clone, Copy, Debug)]
pub struct DecalView {
    /// World position.
    pub eye: [f32; 3],
    /// What it sees.
    pub frustum: Frustum,
    /// The size in pixels of a meter one meter away.
    pub focal_px: f32,
}

impl DecalView {
    // How large a sphere looks: about its radius in pixels, and endless for
    // one around the eye.
    fn radius_px(&self, distance: f32, radius: f32) -> f32 {
        let gap = distance - radius;
        if gap > 0.0 {
            radius * self.focal_px / gap
        } else {
            f32::INFINITY
        }
    }

    // Whether `reach` around `center`, plus the frustum's edge there, is
    // inside every plane.
    fn sees(&self, center: [f32; 3], distance: f32, reach: impl Fn([f32; 3]) -> f32) -> bool {
        let edge = EDGE_PX * distance / self.focal_px.max(1.0);
        self.frustum
            .planes
            .iter()
            .all(|p| dot(p.normal, center) + p.d + reach(p.normal) + edge >= 0.0)
    }
}

impl NodeTest for DecalView {
    fn enters(&self, center: [f32; 3], half: f32, max_radius: f32) -> bool {
        let to = sub(center, self.eye);
        let nearest = length(to.map(|d| (d.abs() - half).max(0.0)));
        let farthest = length(to.map(|d| d.abs() + half));
        self.radius_px(nearest, max_radius) > GONE_PX
            && self.sees(center, farthest, |n| {
                half * (n[0].abs() + n[1].abs() + n[2].abs()) + max_radius
            })
    }
}

/// The run of a frame's decal records one view reads.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DecalSpan {
    /// The first record.
    pub first: u32,
    /// How many follow, the first included.
    pub count: u32,
    /// How far from the view's eye the farthest of them reaches.
    pub reach: f32,
}

// A decal in view: how large it looks, then how much of it is left.
#[derive(Clone, Copy)]
struct Seen {
    weight: f32,
    id: u32,
}

/// The decals a frame's views stamp, picked afresh each frame.
///
/// A view holds [`MAX_VISIBLE_DECALS`]. When it sees more, the ones that look
/// smallest are left out, and the last places fade by rank, so a decal
/// comes and goes gradually as the view moves.
#[derive(Default)]
pub struct VisibleDecals {
    seen: Vec<Seen>,
    rows: Vec<GpuDecal>,
    spans: [DecalSpan; VIEWS],
    texture_count: u32,
}

impl VisibleDecals {
    /// Start a frame with the decals `camera` sees, their images resolved
    /// against a pool of `texture_count` textures.
    pub fn pick_camera(
        &mut self,
        decals: &DecalSet,
        camera: &DecalView,
        texture_count: u32,
    ) -> DecalSpan {
        self.rows.clear();
        self.spans = [DecalSpan::default(); VIEWS];
        self.texture_count = texture_count;
        self.pick(decals, camera, 0)
    }

    /// Add the decals `mirror` sees, the view across plane `slot`.
    pub fn pick_mirror(&mut self, decals: &DecalSet, mirror: &DecalView, slot: usize) {
        if slot < MAX_PLANAR_PLANES {
            self.pick(decals, mirror, 1 + slot);
        }
    }

    /// The records the mirror across plane `slot` reads this frame.
    pub fn mirror(&self, slot: usize) -> DecalSpan {
        self.spans.get(1 + slot).copied().unwrap_or_default()
    }

    /// Every view's records, at most [`MAX_DECAL_ROWS`], for the backend to
    /// upload once the frame's mirrors are planned.
    pub fn rows(&self) -> &[GpuDecal] {
        &self.rows
    }

    fn pick(&mut self, decals: &DecalSet, view: &DecalView, index: usize) -> DecalSpan {
        self.reserve(decals.len());
        self.seen.clear();
        decals.walk(view, |id, Sphere { center, radius }| {
            let distance = length(sub(center, view.eye));
            let weight = view.radius_px(distance, radius);
            if weight > GONE_PX && view.sees(center, distance, |_| radius) {
                self.seen.push(Seen { weight, id });
            }
        });
        keep_largest(&mut self.seen);

        let first = u32::saturating_from(self.rows.len());
        let mut reach = 0.0f32;
        for s in &self.seen {
            let (Some(row), Some(bounds)) = (
                decals.row(s.id, s.weight, self.texture_count),
                decals.bounds(s.id),
            ) else {
                continue;
            };
            self.rows.push(row);
            reach = reach.max(length(sub(bounds.center, view.eye)) + bounds.radius);
        }
        let span = DecalSpan {
            first,
            count: u32::saturating_from(self.rows.len()) - first,
            reach,
        };
        self.spans[index] = span;
        span
    }

    // Room for every view of a scene of `live` decals, so that picking
    // allocates only after the scene has grown.
    fn reserve(&mut self, live: usize) {
        self.seen.clear();
        self.seen.reserve(live);
        let rows = live.min(MAX_VISIBLE_DECALS) * VIEWS;
        self.rows.reserve(rows.saturating_sub(self.rows.len()));
    }
}

// Cut `seen` to the `MAX_VISIBLE_DECALS` that look largest, turn each one's
// weight into how much of it is left, and order them by id, the order they are
// stamped in.
fn keep_largest(seen: &mut Vec<Seen>) {
    let larger = |a: &Seen, b: &Seen| b.weight.total_cmp(&a.weight).then(a.id.cmp(&b.id));
    if seen.len() > MAX_VISIBLE_DECALS {
        seen.select_nth_unstable_by(MAX_VISIBLE_DECALS, larger);
        seen.truncate(MAX_VISIBLE_DECALS);
    }
    let whole = MAX_VISIBLE_DECALS - FADING_PLACES;
    if seen.len() > whole {
        seen.select_nth_unstable_by(whole, larger);
        seen[whole..].sort_unstable_by(larger);
    }
    for (rank, s) in seen.iter_mut().enumerate() {
        let by_size = ((s.weight - GONE_PX) / (WHOLE_PX - GONE_PX)).min(1.0);
        let places_left = (MAX_VISIBLE_DECALS - rank) as f32;
        let by_rank = (places_left / (FADING_PLACES + 1) as f32).min(1.0);
        s.weight = by_size * by_rank;
    }
    seen.sort_unstable_by_key(|s| s.id);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::projection::focal_px;
    use crate::render::decal::{DecalRecord, decal_model_matrix, invert_decal_model};
    use crate::render::depth::camera_projection;
    use crate::transform::{IDENTITY, mat4_mul};

    // A camera at `eye` looking down -z over a 1000 pixel high target.
    fn view(eye: [f32; 3]) -> DecalView {
        let mut view = IDENTITY;
        view[3] = [-eye[0], -eye[1], -eye[2], 1.0];
        DecalView {
            eye,
            frustum: Frustum::from_camera(mat4_mul(camera_projection(1.0, 1.0, 0.1), view), None),
            focal_px: focal_px(1000.0, 1.0),
        }
    }

    fn add(set: &mut DecalSet, position: [f32; 3], size: f32) -> usize {
        let model = decal_model_matrix(position, [0.0; 3], [size; 3]);
        set.insert(DecalRecord {
            model,
            inv_model: invert_decal_model(model).unwrap(),
            texture_slot: 0,
            // Tells one decal's record from another's.
            tint: [position[0], position[1], position[2], size],
        })
        .unwrap()
    }

    // The position and fade of every record of `span`.
    fn shown(visible: &VisibleDecals, span: DecalSpan) -> Vec<([f32; 3], f32)> {
        visible.rows()[span.first as usize..(span.first + span.count) as usize]
            .iter()
            .map(|r| ([r.tint[0], r.tint[1], r.tint[2]], r.fade))
            .collect()
    }

    #[test]
    fn a_view_takes_the_decals_in_sight_in_id_order() {
        let mut set = DecalSet::new();
        let ahead = [0.0, 0.0, -10.0];
        let edge = [6.0, 0.0, -10.0];
        add(&mut set, edge, 2.0);
        add(&mut set, [0.0, 0.0, 10.0], 1.0);
        add(&mut set, [50.0, 0.0, -10.0], 1.0);
        add(&mut set, ahead, 1.0);
        let mut visible = VisibleDecals::default();
        let span = visible.pick_camera(&set, &view([0.0; 3]), 1);
        assert_eq!(shown(&visible, span), [(edge, 1.0), (ahead, 1.0)]);
        let reach = length(edge) + 0.5 * length([2.0; 3]);
        assert!((span.reach - reach).abs() < 1e-3, "{span:?}");
    }

    // Each mirror reads its own records, picked by its own eye, and a new
    // frame starts without the last one's.
    #[test]
    fn every_view_reads_its_own_records() {
        let mut set = DecalSet::new();
        let ahead = [0.0, 0.0, -10.0];
        let behind = [0.0, 0.0, 20.0];
        add(&mut set, ahead, 1.0);
        add(&mut set, behind, 1.0);
        let mut visible = VisibleDecals::default();
        let camera = visible.pick_camera(&set, &view([0.0; 3]), 1);
        visible.pick_mirror(&set, &view([0.0, 0.0, 30.0]), 2);
        assert_eq!(shown(&visible, camera), [(ahead, 1.0)]);
        assert_eq!(
            shown(&visible, visible.mirror(2)),
            [(ahead, 1.0), (behind, 1.0)]
        );
        assert_eq!(visible.mirror(0), DecalSpan::default());
        visible.pick_mirror(&set, &view([0.0; 3]), MAX_PLANAR_PLANES);
        assert_eq!(visible.rows().len(), 3);

        visible.pick_camera(&set, &view([0.0, 0.0, -50.0]), 1);
        assert!(visible.rows().is_empty());
        assert_eq!(visible.mirror(2), DecalSpan::default());
    }

    // A decal shrinks to nothing before it is dropped for its size.
    #[test]
    fn a_decal_fades_out_as_it_shrinks_to_a_pixel() {
        let mut set = DecalSet::new();
        add(&mut set, [0.0; 3], 0.1);
        let mut visible = VisibleDecals::default();
        let mut last = 1.0;
        let mut steps = 0;
        for i in 0..400 {
            let eye = [0.0, 0.0, 50.0 + i as f32 * 0.5];
            let span = visible.pick_camera(&set, &view(eye), 1);
            let fade = shown(&visible, span).first().map_or(0.0, |s| s.1);
            assert!(
                fade <= last && last - fade < 0.03,
                "{last} -> {fade} at {i}"
            );
            steps += u32::from(fade < last);
            last = fade;
        }
        assert_eq!(last, 0.0);
        assert!(steps > 50, "{steps}");
    }

    // The tree skips no decal the view sees, whichever node holds it: large
    // ones reach the view from nodes that are themselves out of sight.
    #[test]
    fn a_view_finds_every_decal_that_reaches_it() {
        let mut set = DecalSet::new();
        for i in 0..3_000u32 {
            let spread = |step: u32| ((i * step) % 1_009) as f32 / 1_009.0 - 0.5;
            let position = [spread(367) * 400.0, spread(599) * 40.0, spread(811) * 400.0];
            add(&mut set, position, if i % 10 == 0 { 40.0 } else { 0.5 });
        }
        let mut visible = VisibleDecals::default();
        for eye in [[0.0; 3], [90.0, 5.0, -60.0], [-150.0, 0.0, 150.0]] {
            let view = view(eye);
            let in_sight = (0..3_000)
                .filter(|&id| {
                    let Sphere { center, radius } = set.bounds(id).unwrap();
                    let distance = length(sub(center, eye));
                    view.radius_px(distance, radius) > GONE_PX
                        && view.sees(center, distance, |_| radius)
                })
                .count();
            assert!((100..MAX_VISIBLE_DECALS).contains(&in_sight), "{in_sight}");
            let span = visible.pick_camera(&set, &view, 1);
            assert_eq!(span.count as usize, in_sight, "from {eye:?}");
        }
    }

    // Where a view sees too many, the nearest of its equal decals are the ones
    // kept, the last places fade, and a small move changes no decal by more
    // than a little.
    #[test]
    fn a_crowded_view_keeps_the_largest_and_changes_gradually() {
        let mut set = DecalSet::new();
        let mut positions = Vec::new();
        for x in 0..100 {
            for z in 0..100 {
                let jitter = ((x * 31 + z * 17) % 23) as f32 * 0.01;
                let position = [x as f32 * 0.2 - 10.0, -2.0, -25.0 - z as f32 * 0.3 - jitter];
                add(&mut set, position, 0.5);
                positions.push(position);
            }
        }
        let mut visible = VisibleDecals::default();
        let mut fades = alloc::collections::BTreeMap::new();
        for step in 0..20 {
            let eye = [step as f32 * 0.01, 0.0, 0.0];
            let span = visible.pick_camera(&set, &view(eye), 1);
            assert_eq!(span.count as usize, MAX_VISIBLE_DECALS);
            let now: alloc::collections::BTreeMap<_, _> = shown(&visible, span)
                .into_iter()
                .map(|(p, fade)| (p.map(f32::to_bits), fade))
                .collect();
            let distance = |p: &[f32; 3]| length(sub(*p, eye));
            positions.sort_unstable_by(|a, b| distance(a).total_cmp(&distance(b)));
            let kept = |p: &[f32; 3]| now.get(&p.map(f32::to_bits)).copied();
            let (near, far) = positions.split_at(MAX_VISIBLE_DECALS);
            assert_eq!(kept(&near[0]), Some(1.0));
            // Decals as good as equally far may trade the very last places.
            let last_near = distance(&near[MAX_VISIBLE_DECALS - 1]);
            assert!(
                near.iter()
                    .all(|p| kept(p).is_some() || last_near - distance(p) < 1e-3)
            );
            assert!(
                far.iter()
                    .all(|p| kept(p).is_none() || distance(p) - last_near < 1e-3)
            );
            assert!(now.values().any(|&f| f < 0.01));
            if step > 0 {
                for p in now.keys().chain(fades.keys()) {
                    let was = fades.get(p).copied().unwrap_or(0.0f32);
                    let is = now.get(p).copied().unwrap_or(0.0);
                    assert!((was - is).abs() < 0.25, "{was} -> {is}");
                }
            }
            fades = now;
        }
    }

    // Decals nothing tells apart by size keep the lowest ids rather than all
    // fading together.
    #[test]
    fn decals_that_look_alike_keep_their_order() {
        let mut set = DecalSet::new();
        for _ in 0..MAX_VISIBLE_DECALS + 100 {
            add(&mut set, [0.0, 0.0, -10.0], 1.0);
        }
        let mut visible = VisibleDecals::default();
        let span = visible.pick_camera(&set, &view([0.0; 3]), 1);
        let shown = shown(&visible, span);
        assert_eq!(shown.len(), MAX_VISIBLE_DECALS);
        let whole = MAX_VISIBLE_DECALS - FADING_PLACES;
        assert!(shown[..whole].iter().all(|s| s.1 == 1.0));
        assert!(shown[whole..].windows(2).all(|w| w[1].1 < w[0].1));
    }
}
