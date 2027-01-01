//! The sun shadow a reflection-probe capture shades with: a cascade array drawn
//! once around the probe with the capture's first face, from the capture's own
//! records, and freed with the capture. What it covers is
//! `render::shadow::capture`'s. It holds the casters the faces draw, so skinned
//! meshes, grass blades and raymarched volumes, which no face draws here, cast
//! nothing into it.

use ash::vk;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::frustum::Frustum;
use concinnity_engine::gfx::render_types::ShadowUniforms;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::shadow::capture::{
    CAPTURE_SHADOW_CASCADES, CAPTURE_SHADOW_MAP_SIZE,
};

use super::context::VkContext;
use super::cull::{ShadowCullView, ViewCull, ViewRecords};
use super::descriptor_layout::{PoolSizes, shadow_global_set};
use super::draw::shadow::{ShadowCasters, ShadowView};
use super::record::Recorder;
use super::set_pool::{PooledSet, SetPool};
use super::set_writes::SetWrites;
use super::texture::{GpuImage, shadow_map_array, transition_image_layout_array};

const CASCADES: usize = CAPTURE_SHADOW_CASCADES as usize;

// The descriptor sets one capture's shadow allocates.
pub(in crate::vulkan) const CAPTURE_SHADOW_SETS: u32 = 2 * CAPTURE_SHADOW_CASCADES + 1;

// `pool` with room for those sets' descriptors.
pub(in crate::vulkan) fn with_capture_shadow(pool: PoolSizes) -> PoolSizes {
    pool.sets(&super::init::shadow_cull_set(), CAPTURE_SHADOW_CASCADES)
        .sets(&super::compact::compact_set(), CAPTURE_SHADOW_CASCADES)
        .sets(&shadow_global_set(), 1)
}

// One capture's shadow: its map, and each cascade's cull view over the
// capture's records.
pub(in crate::vulkan) struct CaptureShadow {
    map: GpuImage,
    views: [ShadowCullView; CASCADES],
    light_vps: [[[f32; 4]; 4]; CASCADES],
    uniforms_set: PooledSet,
}

impl CaptureShadow {
    // The array view the faces sample.
    pub(in crate::vulkan) fn map_view(&self) -> vk::ImageView {
        self.map.view
    }
}

impl VkContext {
    // The block a capture starting now from `eye` shades with: its own
    // cascades, or the frame's empty set in a world without sun shadows.
    pub(in crate::vulkan) fn capture_shadow_uniforms(&self, eye: [f32; 3]) -> ShadowUniforms {
        let plan = &self.state.planner.shadow;
        if self.shadow.enabled() {
            plan.capture_uniforms(eye, self.state.lights.sun().direction)
        } else {
            plan.uniforms
        }
    }

    // The shadow of a capture over `records`, shading with `uniforms` as `ubo`
    // holds them, its map not drawn yet. `None` without sun shadows.
    pub(in crate::vulkan) fn new_capture_shadow(
        &self,
        pool: &SetPool,
        records: &ViewRecords,
        uniforms: &ShadowUniforms,
        ubo: vk::Buffer,
    ) -> RenderResult<Option<CaptureShadow>> {
        let (true, Some(cull_layout), Some(compact)) = (
            self.shadow.enabled(),
            self.cull.shadow_cull_set_layout.as_ref(),
            self.cull.compact.as_ref(),
        ) else {
            return Ok(None);
        };
        let (device, alloc) = (&self.hw.device, &self.hw.alloc);
        let layouts = [cull_layout.handle(), compact.set_layout.handle()];
        let views: Vec<_> = (0..CASCADES)
            .map(|_| ShadowCullView::new(device, alloc, pool, layouts, records))
            .collect::<RenderResult<_>>()?;
        let views = views
            .try_into()
            .map_err(|_| RenderError::Other("probe: shadow view count".into()))?;
        let uniforms_set = pool.alloc_one(self.shadow.global_set_layout.handle())?;
        SetWrites::new(&uniforms_set)
            .uniform_buffer(0, ubo, size_of::<ShadowUniforms>() as u64)
            .apply(device);
        Ok(Some(CaptureShadow {
            map: shadow_map_array(
                alloc,
                device,
                CAPTURE_SHADOW_MAP_SIZE,
                CAPTURE_SHADOW_CASCADES,
            )?,
            views,
            light_vps: std::array::from_fn(|c| uniforms.light_vps[c]),
            uniforms_set,
        }))
    }

    // Cull the capture's records into each of its cascades and draw them,
    // leaving the map ready to sample. `records_set` is the capture's own.
    pub(in crate::vulkan) fn encode_capture_shadow(
        &self,
        rec: &Recorder<'_>,
        shadow: &CaptureShadow,
        records_set: &PooledSet,
    ) {
        let culls: [_; CASCADES] = std::array::from_fn(|c| {
            let frustum = Frustum::from_shadow(shadow.light_vps[c]);
            Some(ViewCull::every_size(&shadow.views[c], frustum))
        });
        self.encode_view_culls(rec, &culls);

        let image = shadow.map.image;
        let layers = CAPTURE_SHADOW_CASCADES;
        let attachment = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        let sampled = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let depth = vk::ImageAspectFlags::DEPTH;
        let undefined = vk::ImageLayout::UNDEFINED;
        transition_image_layout_array(rec, image, undefined, attachment, depth, layers);
        for (c, (&slice, view)) in shadow.map.aux_views.iter().zip(&shadow.views).enumerate() {
            Self::begin_shadow_slice(rec, slice, CAPTURE_SHADOW_MAP_SIZE);
            self.draw_shadow_view(
                rec,
                ShadowCasters {
                    records_set,
                    deformed: None,
                },
                ShadowView {
                    uniforms_set: &shadow.uniforms_set,
                    vp_index: u32::saturating_from(c),
                    view,
                    pipeline: self.cull.shadow_bindless_pipeline.as_ref(),
                },
            );
            rec.end_rendering();
        }
        transition_image_layout_array(rec, image, attachment, sampled, depth, layers);
    }
}
