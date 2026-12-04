//! A frame's grass as every backend prepares and draws it: what the frame
//! plan asks the field to place, and where each draw finds its arguments.

use super::bend::GrassBender;
use super::lod::{
    GRASS_BAND_REGION, GRASS_LOD_COUNT, GRASS_LOD_VERTEX_STRIDE, GRASS_REGION_COUNT, GrassLodView,
};
use super::shadow::GrassShadowView;
use super::{
    GrassBendPass, GrassCamera, GrassField, GrassFrame, GrassFrameState, GrassHiz, GrassPass,
    GrassView,
};
use crate::render::frame::plan::FramePlan;
use crate::render::render_graph::PassId;
use crate::render::scene_state::SceneState;
use crate::render::uniforms::grass::{GRASS_ARGS_STRIDE, grass_args_offset};
use crate::transform::Mat4;
use concinnity_core::math::SaturatingFrom;

/// What a frame's grass is placed, cast and bent for, as its plan asks.
#[derive(Debug, Clone, Copy)]
pub struct GrassRequest<'a> {
    /// World-space camera position.
    pub position: [f32; 3],
    /// The unjittered view-projection, column-major.
    pub vp: Mat4,
    /// Seconds since the world started.
    pub elapsed: f32,
    /// The grass casts into the shadow cascades.
    pub cast: bool,
    /// Everything that may be trampling the grass.
    pub benders: &'a [GrassBender],
}

impl<'a> GrassRequest<'a> {
    /// The grass `plan` places, `None` when its graph runs no `Grass` node.
    /// It casts when the graph also runs `GrassShadow`.
    pub fn of(plan: &FramePlan, benders: &'a [GrassBender]) -> Option<Self> {
        plan.graph.pass(PassId::Grass)?;
        Some(Self {
            position: plan.cam_pos,
            vp: plan.camera.cur_vp,
            elapsed: plan.elapsed,
            cast: plan.graph.pass(PassId::GrassShadow).is_some(),
            benders,
        })
    }

    /// The view the field places for: tested against `hiz` when the depth
    /// pyramid holds last frame's depth, thinned for `lod`'s focal length,
    /// and casting into the cascades `shadow` gives when the request casts.
    pub fn view(
        &self,
        hiz: Option<GrassHiz>,
        lod: Option<GrassLodView>,
        shadow: impl FnOnce() -> Option<GrassShadowView>,
    ) -> GrassView<'a> {
        GrassView {
            camera: GrassCamera {
                position: self.position,
                vp: self.vp,
                focal: lod.map_or(1.0, |l| l.focal),
                hiz,
            },
            elapsed: self.elapsed,
            shadow: if self.cast { shadow() } else { None },
            benders: self.benders,
        }
    }
}

/// The depth pyramid a backend holds, which the grass tile test reads once it
/// holds last frame's depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrassPyramid {
    /// Base size in texels.
    pub size: [u32; 2],
    /// Mip levels.
    pub mip_count: u32,
}

impl GrassFrameState {
    /// `field`'s grass work for `request` over `scene`: culled against
    /// `pyramid` when it holds last frame's depth, thinned for `lod`, and
    /// cast by the sun over the field's tallest blades. Advances the history.
    pub fn prepare<'h>(
        &'h mut self,
        field: &GrassField,
        scene: &SceneState,
        request: &GrassRequest<'_>,
        pyramid: Option<GrassPyramid>,
        lod: Option<GrassLodView>,
    ) -> GrassFrame<'h> {
        let occlusion = scene.planner.temporal().occlusion();
        let hiz = pyramid
            .and_then(|p| occlusion.grass_hiz([p.size[0] as f32, p.size[1] as f32], p.mip_count));
        let view = request.view(hiz, lod, || {
            let to_light = scene.lights.sun().direction;
            scene
                .planner
                .shadow
                .grass_view(to_light, field.blade_height)
        });
        self.frame(field, scene, &view)
    }
}

/// A frame's grass runs, kept for the passes that dispatch and draw them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrassPasses {
    /// The blades the view draws.
    pub view: GrassPass,
    /// The blades the casting cascades draw, when the grass casts this frame.
    pub shadow: Option<GrassPass>,
    /// The bend field's step.
    pub bend: GrassBendPass,
}

impl GrassFrame<'_> {
    /// The frame's runs, without its tile records.
    pub fn passes(&self) -> GrassPasses {
        GrassPasses {
            view: self.view,
            shadow: self.shadow,
            bend: self.bend,
        }
    }
}

/// Where one region's draw finds its arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrassRegionDraw {
    /// Byte offset of the region's record in the draw-argument buffer.
    pub args_offset: usize,
    /// The first vertex of the region's strips, as its record holds it.
    pub first_vertex: u32,
    /// The band's pipeline, which discards the pixels the canopy shows,
    /// draws from this region on.
    pub band_starts: bool,
}

impl GrassPass {
    /// Each region's draw, finest first, then the band.
    pub fn region_draws(&self) -> impl Iterator<Item = GrassRegionDraw> {
        let slot = grass_args_offset(self.params.args_slot);
        (0..GRASS_REGION_COUNT).map(move |region| GrassRegionDraw {
            args_offset: slot + region * GRASS_ARGS_STRIDE,
            first_vertex: u32::saturating_from(region) * GRASS_LOD_VERTEX_STRIDE,
            band_starts: region == GRASS_BAND_REGION,
        })
    }

    /// Byte offset of the coarsest level's record, the one strip the shadow
    /// cascades draw.
    pub fn coarsest_args_offset(&self) -> usize {
        grass_args_offset(self.params.args_slot) + (GRASS_LOD_COUNT - 1) * GRASS_ARGS_STRIDE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::uniforms::grass::GrassParams;
    use alloc::vec::Vec;

    fn request(cast: bool) -> GrassRequest<'static> {
        GrassRequest {
            position: [1.0, 2.0, 3.0],
            vp: crate::transform::IDENTITY,
            elapsed: 4.0,
            cast,
            benders: &[],
        }
    }

    #[test]
    fn only_a_casting_request_asks_for_the_shadow() {
        let shadow = || panic!("a request that does not cast never asks for the cascades");
        assert!(request(false).view(None, None, shadow).shadow.is_none());
        let mut asked = false;
        let view = request(true).view(None, None, || {
            asked = true;
            None
        });
        assert!(asked && view.shadow.is_none());
    }

    #[test]
    fn the_view_carries_the_request_and_the_pyramid() {
        let hiz = GrassHiz {
            prev_vp: crate::transform::IDENTITY,
            size: [64.0, 32.0],
            mip_count: 7,
        };
        let view = request(false).view(Some(hiz), None, || None);
        assert_eq!(view.camera.position, [1.0, 2.0, 3.0]);
        assert_eq!(view.camera.hiz, Some(hiz));
        assert_eq!(view.elapsed, 4.0);
        // Without a LOD view the blades thin for a unit focal length.
        assert_eq!(view.camera.focal, 1.0);
    }

    fn pass(args_slot: u32) -> GrassPass {
        GrassPass {
            params: GrassParams {
                args_slot,
                ..bytemuck::Zeroable::zeroed()
            },
            dispatch: [1; 3],
        }
    }

    #[test]
    fn each_region_draws_its_own_record_and_the_band_switches_last() {
        for args_slot in 0..2 {
            let draws: Vec<_> = pass(args_slot).region_draws().collect();
            let slot = grass_args_offset(args_slot);
            assert_eq!(draws.len(), GRASS_REGION_COUNT);
            for (region, draw) in draws.iter().enumerate() {
                assert_eq!(draw.args_offset, slot + region * GRASS_ARGS_STRIDE);
                assert_eq!(
                    draw.first_vertex,
                    u32::try_from(region).unwrap() * GRASS_LOD_VERTEX_STRIDE
                );
                assert_eq!(draw.band_starts, region == GRASS_BAND_REGION);
            }
            assert_eq!(
                pass(args_slot).coarsest_args_offset(),
                draws[GRASS_LOD_COUNT - 1].args_offset
            );
        }
        assert_ne!(pass(0).region_draws().next(), pass(1).region_draws().next());
    }
}
