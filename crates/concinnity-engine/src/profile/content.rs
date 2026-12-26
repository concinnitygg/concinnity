//! Draws and triangles per kind of content, for the camera's view and the
//! shadow views apart.
//!
//! Each kind's counts are taken at one fixed point, which [`ContentKind::stage`]
//! names: before the GPU cull for the kinds it draws, as the draws are issued
//! for the rest. A count is never moved from one point to the other.

use crate::gfx::render_types::{DrawArgsFlags, GpuDrawArgs, InstancedCluster};
use concinnity_core::math::SaturatingFrom;

/// A kind of content the renderer tells apart when it draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ContentKind {
    /// Mesh draws the GPU cull tests one by one: built, streamed and spawned.
    Static,
    /// A planet's surface tiles.
    PlanetTile,
    /// Instances of instanced props.
    Instanced,
    /// Skinned meshes.
    Skinned,
    /// Grass blades, placed on the GPU.
    Grass,
    /// Water surfaces.
    Water,
    /// Glass panels and see-through meshes.
    Transparent,
    /// Particle emitters.
    Particles,
}

/// Where in the frame a kind's draws and triangles are counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountStage {
    /// Handed to the GPU cull, which may reject any of them. How many it kept
    /// is not counted.
    BeforeCull,
    /// Issued as draws by the CPU.
    Drawn,
}

impl CountStage {
    /// The stage's name in reports.
    pub const fn name(self) -> &'static str {
        match self {
            Self::BeforeCull => "pre-cull",
            Self::Drawn => "drawn",
        }
    }
}

impl ContentKind {
    /// How many kinds there are.
    pub const COUNT: usize = 8;

    /// Every kind, in report order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Static,
        Self::PlanetTile,
        Self::Instanced,
        Self::Skinned,
        Self::Grass,
        Self::Water,
        Self::Transparent,
        Self::Particles,
    ];

    /// The kind's name in reports.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::PlanetTile => "planet_tile",
            Self::Instanced => "instanced",
            Self::Skinned => "skinned",
            Self::Grass => "grass",
            Self::Water => "water",
            Self::Transparent => "transparent",
            Self::Particles => "particles",
        }
    }

    /// Where the kind's draws and triangles are counted.
    pub const fn stage(self) -> CountStage {
        match self {
            Self::Static | Self::PlanetTile | Self::Instanced | Self::Skinned => {
                CountStage::BeforeCull
            }
            Self::Grass | Self::Water | Self::Transparent | Self::Particles => CountStage::Drawn,
        }
    }

    /// Whether the kind's triangles are counted. Grass is not: the GPU picks
    /// how many blades each draw holds.
    pub const fn counts_triangles(self) -> bool {
        !matches!(self, Self::Grass)
    }
}

const _: () = {
    let mut i = 0;
    while i < ContentKind::COUNT {
        assert!(ContentKind::ALL[i] as usize == i);
        i += 1;
    }
};

/// The frame's views a kind's draws are counted for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentView {
    /// The camera's view, counted once however many passes draw it.
    Main,
    /// The shadow views drawn this frame, summed.
    Shadow,
}

/// One kind's draws and triangles in one group of views.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ContentCount {
    /// Draws: one per mesh, instance, surface, emitter or grass region.
    pub draws: u32,
    /// Triangles those draws hold at their active level of detail. A particle
    /// emitter counts its whole pool. Zero for a kind whose triangles are not
    /// counted.
    pub triangles: u32,
}

impl ContentCount {
    /// `draws` draws holding `triangles` triangles.
    pub const fn new(draws: u32, triangles: u32) -> Self {
        Self { draws, triangles }
    }

    /// Add `other`'s draws and triangles.
    pub fn add(&mut self, other: Self) {
        self.draws = self.draws.saturating_add(other.draws);
        self.triangles = self.triangles.saturating_add(other.triangles);
    }

    // These counts once per view of `views`.
    fn times(self, views: u32) -> Self {
        Self {
            draws: self.draws.saturating_mul(views),
            triangles: self.triangles.saturating_mul(views),
        }
    }
}

/// A frame's draws and triangles per kind of content, indexed by
/// `ContentKind as usize`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ContentCounts {
    /// The camera's view.
    pub main: [ContentCount; ContentKind::COUNT],
    /// The shadow views, summed over `shadow_views`.
    pub shadow: [ContentCount; ContentKind::COUNT],
    /// Shadow views drawn this frame: cascades, spot slices and the far map.
    pub shadow_views: u32,
}

impl ContentCounts {
    /// Count one cull record of `kind` where its flags hand it to a cull: the
    /// camera view's and one shadow view's. A [`ContentKind::Static`] record
    /// flagged as a planet tile counts as one.
    pub fn add_record(&mut self, kind: ContentKind, args: &GpuDrawArgs) {
        if args.flags & DrawArgsFlags::ENABLED == 0 {
            return;
        }
        let kind = match kind {
            ContentKind::Static if args.flags & DrawArgsFlags::PLANET_TILE != 0 => {
                ContentKind::PlanetTile
            }
            kind => kind,
        };
        let count = ContentCount::new(1, args.index_count / 3);
        self.shadow[kind as usize].add(count);
        if args.flags & DrawArgsFlags::SHADOW_ONLY == 0 {
            self.main[kind as usize].add(count);
        }
    }

    /// Count one instance drawing `index_count` indices, which both the camera
    /// view's cull and a shadow view's receive.
    pub fn add_instance(&mut self, index_count: usize) {
        self.add_instances(1, index_count);
    }

    /// Count the instances of each of `clusters` without LOD alternates, which
    /// all draw their cluster's base slice.
    pub fn add_fixed_instances(&mut self, clusters: &[InstancedCluster]) {
        for cluster in clusters.iter().filter(|c| c.lod_alternates.is_empty()) {
            self.add_instances(cluster.instances.len(), cluster.index_count);
        }
    }

    // `instances` instances each drawing `index_count` indices.
    fn add_instances(&mut self, instances: usize, index_count: usize) {
        let draws = u32::saturating_from(instances);
        let count = ContentCount::new(
            draws,
            draws.saturating_mul(u32::saturating_from(index_count / 3)),
        );
        self.main[ContentKind::Instanced as usize].add(count);
        self.shadow[ContentKind::Instanced as usize].add(count);
    }

    /// Add every count of `other`.
    pub fn merge(&mut self, other: &Self) {
        for (mine, theirs) in self.main.iter_mut().zip(&other.main) {
            mine.add(*theirs);
        }
        for (mine, theirs) in self.shadow.iter_mut().zip(&other.shadow) {
            mine.add(*theirs);
        }
        self.shadow_views = self.shadow_views.saturating_add(other.shadow_views);
    }

    /// These counts with the records one shadow view's cull receives handed to
    /// each of `views` views, and the draws issued per view left as they are.
    #[must_use]
    pub fn over_shadow_views(mut self, views: u32) -> Self {
        for kind in ContentKind::ALL {
            if kind.stage() == CountStage::BeforeCull {
                let count = &mut self.shadow[kind as usize];
                *count = count.times(views);
            }
        }
        self.shadow_views = views;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::render_types::{draw_args_flags, draw_args_planet_tile, draw_args_shadow_only};

    fn record(index_count: u32, flags: u32) -> GpuDrawArgs {
        GpuDrawArgs {
            index_count,
            index_offset: 0,
            base_vertex: 0,
            flags,
        }
    }

    // A disabled record is handed to no cull, a shadow-only one to the shadow
    // views' alone, and a planet tile is counted apart from the meshes.
    #[test]
    fn a_record_counts_where_its_flags_send_it() {
        let enabled = draw_args_flags(true, true, true);
        let mut counts = ContentCounts::default();
        counts.add_record(ContentKind::Static, &record(30, enabled));
        counts.add_record(ContentKind::Static, &record(30, 0));
        counts.add_record(
            ContentKind::Static,
            &record(60, draw_args_flags(true, false, true)),
        );
        counts.add_record(
            ContentKind::Static,
            &record(9, enabled | draw_args_shadow_only(true)),
        );
        counts.add_record(
            ContentKind::Static,
            &record(300, enabled | draw_args_planet_tile(true)),
        );
        counts.add_record(ContentKind::Skinned, &record(600, enabled));
        let at = |kind: ContentKind| (counts.main[kind as usize], counts.shadow[kind as usize]);
        assert_eq!(
            at(ContentKind::Static),
            (ContentCount::new(1, 10), ContentCount::new(2, 13))
        );
        assert_eq!(
            at(ContentKind::PlanetTile),
            (ContentCount::new(1, 100), ContentCount::new(1, 100))
        );
        assert_eq!(
            at(ContentKind::Skinned),
            (ContentCount::new(1, 200), ContentCount::new(1, 200))
        );
    }

    // Each shadow view's cull receives every record, while a kind drawn by the
    // CPU already counted each view's draws.
    #[test]
    fn shadow_views_multiply_only_what_their_culls_receive() {
        let mut counts = ContentCounts::default();
        let enabled = draw_args_flags(true, true, true);
        counts.add_record(ContentKind::Instanced, &record(12, enabled));
        counts.shadow[ContentKind::Grass as usize] = ContentCount::new(3, 0);
        let counts = counts.over_shadow_views(3);
        assert_eq!(counts.shadow_views, 3);
        assert_eq!(
            counts.shadow[ContentKind::Instanced as usize],
            ContentCount::new(3, 12)
        );
        assert_eq!(
            counts.shadow[ContentKind::Grass as usize],
            ContentCount::new(3, 0)
        );
        assert_eq!(
            counts.main[ContentKind::Instanced as usize],
            ContentCount::new(1, 4)
        );
        let none = counts.over_shadow_views(0);
        assert_eq!(
            none.shadow[ContentKind::Instanced as usize],
            ContentCount::default()
        );
    }

    #[test]
    fn merging_adds_every_count_and_saturates() {
        let mut a = ContentCounts::default();
        a.main[ContentKind::Water as usize] = ContentCount::new(1, u32::MAX);
        let mut b = ContentCounts::default();
        b.main[ContentKind::Water as usize] = ContentCount::new(2, 5);
        a.merge(&b);
        assert_eq!(
            a.main[ContentKind::Water as usize],
            ContentCount::new(3, u32::MAX)
        );
    }
}
