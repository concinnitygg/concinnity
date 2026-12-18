//! The scene's shadow maps: the sun's cascades and the shadowed spots' slices,
//! each slice culled into its own lists and drawn depth-only before the main
//! pass samples the maps. The planner picks which cascades and slices redraw
//! each frame; the rest keep their depth.

use concinnity_core::math::saturating_u32;
use concinnity_engine::gfx::frustum::Frustum;
use concinnity_engine::gfx::render_types::{
    MAX_SHADOWED_SPOTS, NUM_SHADOW_CASCADES, SpotShadowData, StreamSlots, TileMorphView,
    spot_shadow_slice_size,
};
use concinnity_engine::render::frame::plan::ShadowPlan;

use super::cull::CullPass;
use super::shadow_pass::{
    Projections, SHADOW_FORMAT, ShadowPipeline, ShadowScene, ShadowSlices, SliceShape,
};
use super::spot_slices::SpotProjections;

// The shadow views a frame culls at most: every cascade and spot slice.
const MOST_VIEWS: usize = NUM_SHADOW_CASCADES + MAX_SHADOWED_SPOTS;

/// The shadow maps, the pipeline that draws them, and where in a shadow
/// view's lists its draws sit.
pub(super) struct Shadows {
    pipeline: ShadowPipeline,
    slots: StreamSlots,
    cascades: Option<Sliced>,
    spots: Option<Spots>,
    cascade_size: u32,
}

// A map's slices, each slice's draws as a bundle where the path takes them,
// and the first of the cull's shadow views the slices own.
struct Sliced {
    slices: ShadowSlices,
    bundles: Vec<Option<wgpu::RenderBundle>>,
    first_view: usize,
}

// The spots' slices and their projections.
struct Spots {
    sliced: Sliced,
    projections: SpotProjections,
}

/// What the shadow maps are built from.
pub(super) struct ShadowInit<'a> {
    /// The depth-only vertex program.
    pub(super) vertex: &'a wgpu::ShaderModule,
    /// A cascade's edge in texels; 0 builds no cascades.
    pub(super) cascade_size: u32,
    /// The shadowed spots, one slice each.
    pub(super) spots: &'a [SpotShadowData],
    /// The spot slices to make room for, at least one for each of `spots`.
    pub(super) spot_slices: usize,
    /// The sun's shadow block, which the main pass also reads.
    pub(super) sun: &'a wgpu::Buffer,
    /// The scene's records and vertices.
    pub(super) scene: ShadowScene<'a>,
    /// Where in a shadow view's lists its draws sit.
    pub(super) slots: StreamSlots,
}

/// The cull's shadow views for `cascade_size` cascades and `spot_slices`
/// slices: the cascades first.
pub(super) fn shadow_views(cascade_size: u32, spot_slices: usize) -> usize {
    let cascades = if cascade_size > 0 {
        NUM_SHADOW_CASCADES
    } else {
        0
    };
    cascades + spot_slices
}

impl Shadows {
    /// The maps `init` describes, or `None` with neither cascades nor spots.
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        init: &ShadowInit<'_>,
    ) -> Option<Self> {
        let views = shadow_views(init.cascade_size, init.spot_slices);
        if views == 0 {
            return None;
        }
        let pipeline = ShadowPipeline::new(device, init.vertex, &init.scene);
        let cascades = (init.cascade_size > 0).then(|| Sliced {
            slices: ShadowSlices::new(
                device,
                queue,
                &pipeline,
                SliceShape {
                    label: "cascade shadows",
                    size: init.cascade_size,
                    layers: saturating_u32(NUM_SHADOW_CASCADES),
                },
                Projections::Indexed(init.sun),
            ),
            bundles: Vec::new(),
            first_view: 0,
        });
        let first_spot = cascades.as_ref().map_or(0, |c| c.slices.len());
        let spots = (init.spot_slices > 0).then(|| {
            let projections = SpotProjections::new(device, queue, init.spots, init.spot_slices);
            let (blocks, stride) = projections.blocks();
            let slices = ShadowSlices::new(
                device,
                queue,
                &pipeline,
                SliceShape {
                    label: "spot shadows",
                    size: spot_shadow_slice_size(init.cascade_size),
                    layers: saturating_u32(init.spot_slices),
                },
                Projections::PerSlice(blocks, stride),
            );
            Spots {
                sliced: Sliced {
                    slices,
                    bundles: Vec::new(),
                    first_view: first_spot,
                },
                projections,
            }
        });
        Some(Self {
            pipeline,
            slots: init.slots,
            cascades,
            spots,
            cascade_size: init.cascade_size,
        })
    }

    /// The cascade map as the main pass samples it, if the sun casts.
    pub(super) fn cascades(&self) -> Option<&wgpu::TextureView> {
        self.cascades.as_ref().map(|c| c.slices.sampled())
    }

    /// The spot map as the main pass samples it, if a spot casts.
    pub(super) fn spots(&self) -> Option<&wgpu::TextureView> {
        self.spots.as_ref().map(|s| s.sliced.slices.sampled())
    }

    /// A cascade's edge in texels; 0 without cascades.
    pub(super) fn cascade_size(&self) -> u32 {
        self.cascade_size
    }

    /// The shadowed spots casting into the map, of the slices it has.
    pub(super) fn spot_count(&self) -> u32 {
        self.spots
            .as_ref()
            .map_or(0, |s| saturating_u32(s.projections.len()))
    }

    /// Rewrite the spot slices' projections from `spots`, which the map has
    /// slices for.
    pub(super) fn rewrite_spots(&mut self, queue: &wgpu::Queue, spots: &[SpotShadowData]) {
        if let Some(s) = self.spots.as_mut() {
            s.projections.rewrite(queue, spots);
        }
    }

    /// Record every slice's draws as a bundle from `cull`'s lists over
    /// `geometry`.
    pub(super) fn record_bundles(
        &mut self,
        device: &wgpu::Device,
        cull: &CullPass,
        geometry: (&wgpu::Buffer, &wgpu::Buffer),
    ) {
        let (pipeline, slots) = (&self.pipeline, self.slots);
        let maps = self
            .cascades
            .iter_mut()
            .chain(self.spots.iter_mut().map(|s| &mut s.sliced));
        for sliced in maps {
            sliced.bundles = (0..sliced.slices.len())
                .map(|slice| {
                    let lists = cull.shadow_lists(sliced.first_view + slice)?;
                    let mut bundle =
                        device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                            label: Some("shadow"),
                            color_formats: &[],
                            depth_stencil: Some(wgpu::RenderBundleDepthStencil {
                                format: SHADOW_FORMAT,
                                depth_read_only: false,
                                stencil_read_only: true,
                            }),
                            sample_count: 1,
                            multiview: None,
                        });
                    sliced
                        .slices
                        .draw(&mut bundle, pipeline, slice, geometry, (lists, slots));
                    Some(bundle.finish(&wgpu::RenderBundleDescriptor {
                        label: Some("shadow"),
                    }))
                })
                .collect();
        }
    }

    /// Cull and draw each cascade and spot slice `plan` redraws this frame
    /// into `encoder`, with the camera planet tiles morph by.
    pub(super) fn record(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: ShadowDraw<'_>,
    ) {
        let mut frusta = [None; MOST_VIEWS];
        let mut any = false;
        for (sliced, slice, frustum) in self.redrawn(frame.plan) {
            if let Some(view) = frusta.get_mut(sliced.first_view + slice) {
                *view = frustum.frustum(slice);
                any = true;
            }
        }
        if !any {
            return;
        }
        frame.cull.encode_shadow_views(queue, encoder, &frusta);
        for (sliced, slice, _) in self.redrawn(frame.plan) {
            sliced
                .slices
                .write_tile_morph(queue, slice, frame.tile_morph);
            let (Some(mut pass), Some(lists)) = (
                sliced.slices.begin(encoder, slice),
                frame.cull.shadow_lists(sliced.first_view + slice),
            ) else {
                continue;
            };
            match sliced.bundles.get(slice).and_then(Option::as_ref) {
                Some(bundle) => pass.execute_bundles([bundle]),
                None => sliced.slices.draw(
                    &mut pass,
                    &self.pipeline,
                    slice,
                    frame.geometry,
                    (lists, self.slots),
                ),
            }
        }
    }

    // Each slice `plan` redraws, with how to find the frustum it culls
    // against, which only the cull asks for.
    fn redrawn<'a>(
        &'a self,
        plan: &'a ShadowPlan,
    ) -> impl Iterator<Item = (&'a Sliced, usize, SliceFrusta<'a>)> + 'a {
        let cascades = self.cascades.iter().flat_map(move |sliced| {
            let frustum: SliceFrusta<'a> = SliceFrusta::Cascade(plan);
            redrawn_slices(plan.cascade_mask, sliced.slices.len())
                .map(move |c| (sliced, c, frustum))
        });
        let spots = self.spots.iter().flat_map(move |spots| {
            let frustum: SliceFrusta<'a> = SliceFrusta::Spot(&spots.projections);
            redrawn_slices(plan.spot_mask, spots.sliced.slices.len())
                .map(move |s| (&spots.sliced, s, frustum))
        });
        cascades.chain(spots)
    }
}

// Where a map's slices find the frustum they cull against.
#[derive(Clone, Copy)]
enum SliceFrusta<'a> {
    Cascade(&'a ShadowPlan),
    Spot(&'a SpotProjections),
}

impl SliceFrusta<'_> {
    // Slice `slice`'s frustum.
    fn frustum(self, slice: usize) -> Option<Frustum> {
        match self {
            Self::Cascade(plan) => Some(plan.cascade_cull(slice)),
            Self::Spot(spots) => spots.frustum(slice),
        }
    }
}

/// One frame's shadow draws.
#[derive(Clone, Copy)]
pub(super) struct ShadowDraw<'a> {
    /// Which cascades and spot slices redraw, and the cascades' frusta.
    pub(super) plan: &'a ShadowPlan,
    /// The culls whose shadow views the slices draw from.
    pub(super) cull: &'a CullPass,
    /// The scene's vertices and indices.
    pub(super) geometry: (&'a wgpu::Buffer, &'a wgpu::Buffer),
    /// The camera planet tiles morph by.
    pub(super) tile_morph: TileMorphView,
}

// The slices of `count` whose bit `mask` sets.
fn redrawn_slices(mask: u32, count: usize) -> impl Iterator<Item = usize> {
    (0..count.min(32)).filter(move |&slice| mask & (1 << slice) != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cascades_come_before_the_spots() {
        assert_eq!(shadow_views(1024, 3), NUM_SHADOW_CASCADES + 3);
        assert_eq!(shadow_views(0, 3), 3);
        assert_eq!(shadow_views(0, 0), 0);
    }

    #[test]
    fn only_the_masked_slices_redraw() {
        assert_eq!(redrawn_slices(0b1010, 4).collect::<Vec<_>>(), [1, 3]);
        assert_eq!(redrawn_slices(0b1010, 2).collect::<Vec<_>>(), [1]);
        assert_eq!(redrawn_slices(0, 4).count(), 0);
    }
}
