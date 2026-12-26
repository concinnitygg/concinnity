//! The frame's draws and triangles per kind of content, counted where each
//! backend packs its cull records and issues its draws.
//!
//! The same counter on Metal, Vulkan and DirectX 12, so
//! `RenderStats::content` means the same thing on each. Passes record on
//! worker threads, so the counts are atomics.

use std::sync::atomic::{AtomicU32, Ordering};

use concinnity_engine::profile::{ContentCount, ContentCounts, ContentKind, ContentView};

// A group of views' draws and triangles, one pair per kind.
#[derive(Debug, Default)]
struct ViewTally {
    draws: [AtomicU32; ContentKind::COUNT],
    triangles: [AtomicU32; ContentKind::COUNT],
}

impl ViewTally {
    fn add(&self, kind: ContentKind, count: ContentCount) {
        self.draws[kind as usize].fetch_add(count.draws, Ordering::Relaxed);
        self.triangles[kind as usize].fetch_add(count.triangles, Ordering::Relaxed);
    }

    fn take(&self) -> [ContentCount; ContentKind::COUNT] {
        std::array::from_fn(|kind| {
            ContentCount::new(
                self.draws[kind].swap(0, Ordering::Relaxed),
                self.triangles[kind].swap(0, Ordering::Relaxed),
            )
        })
    }
}

/// One frame's content counts as its passes record.
#[derive(Debug, Default)]
pub(crate) struct ContentTally {
    main: ViewTally,
    shadow: ViewTally,
    shadow_views: AtomicU32,
}

impl ContentTally {
    /// Count `count` of `kind` drawn in `view`.
    pub(crate) fn add(&self, view: ContentView, kind: ContentKind, count: ContentCount) {
        match view {
            ContentView::Main => self.main.add(kind, count),
            ContentView::Shadow => self.shadow.add(kind, count),
        }
    }

    /// Count one draw of `index_count` indices in the transparent pass: a
    /// water surface where `water`, glass otherwise.
    pub(crate) fn transparent_draw(&self, water: bool, index_count: u32) {
        let kind = if water {
            ContentKind::Water
        } else {
            ContentKind::Transparent
        };
        self.main.add(kind, ContentCount::new(1, index_count / 3));
    }

    /// Count one emitter's draw: two triangles for every particle its pool
    /// holds, live or not.
    pub(crate) fn emitter_draw(&self, pool_particles: u32) {
        self.main.add(
            ContentKind::Particles,
            ContentCount::new(1, pool_particles.saturating_mul(2)),
        );
    }

    /// Count `draws` grass draws in `view`. The GPU picks their blades, so no
    /// triangles are counted.
    pub(crate) fn grass_draws(&self, view: ContentView, draws: u32) {
        self.add(view, ContentKind::Grass, ContentCount::new(draws, 0));
    }

    /// Count what the frame's cull records hand to the camera view's cull and
    /// to one shadow view's.
    pub(crate) fn add_counts(&self, counts: &ContentCounts) {
        for kind in ContentKind::ALL {
            self.main.add(kind, counts.main[kind as usize]);
            self.shadow.add(kind, counts.shadow[kind as usize]);
        }
    }

    /// Count one shadow view drawn from its cull's lists.
    pub(crate) fn shadow_view(&self) {
        self.shadow_views.fetch_add(1, Ordering::Relaxed);
    }

    /// The frame's counts, each shadow view's cull receiving the records, and
    /// the tally emptied for the next frame.
    pub(crate) fn take(&self) -> ContentCounts {
        let counts = ContentCounts {
            main: self.main.take(),
            shadow: self.shadow.take(),
            shadow_views: 0,
        };
        counts.over_shadow_views(self.shadow_views.swap(0, Ordering::Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The records are handed to every shadow view drawn, the draws a pass
    // issued are kept as counted, and taking the counts empties the tally.
    #[test]
    fn a_taken_tally_scales_the_records_by_the_shadow_views_drawn() {
        let tally = ContentTally::default();
        let mut records = ContentCounts::default();
        records.add_instance(30);
        tally.add_counts(&records);
        tally.grass_draws(ContentView::Shadow, 1);
        tally.transparent_draw(true, 600);
        tally.transparent_draw(false, 6);
        tally.emitter_draw(50);
        tally.shadow_view();
        tally.shadow_view();
        let counts = tally.take();
        assert_eq!(counts.shadow_views, 2);
        assert_eq!(
            counts.main[ContentKind::Instanced as usize],
            ContentCount::new(1, 10)
        );
        assert_eq!(
            counts.shadow[ContentKind::Instanced as usize],
            ContentCount::new(2, 20)
        );
        assert_eq!(
            counts.shadow[ContentKind::Grass as usize],
            ContentCount::new(1, 0)
        );
        assert_eq!(
            counts.main[ContentKind::Water as usize],
            ContentCount::new(1, 200)
        );
        assert_eq!(
            counts.main[ContentKind::Transparent as usize],
            ContentCount::new(1, 2)
        );
        assert_eq!(
            counts.main[ContentKind::Particles as usize],
            ContentCount::new(1, 100)
        );
        assert_eq!(tally.take(), ContentCounts::default());
    }
}
