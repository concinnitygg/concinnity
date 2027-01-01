//! The sun shadow a reflection-probe capture shades with: a cascade array drawn
//! once around the probe with the capture's first face, from the capture's own
//! records, and freed with the capture. What it covers is
//! `render::shadow::capture`'s. It holds the casters the faces draw, so grass
//! blades and raymarched volumes, which no face draws, cast nothing into it.
#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::frustum::Frustum;
use concinnity_engine::gfx::render_types::{LightUniforms, ShadowUniforms};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::probe::bake::CAPTURE_FACES;
use concinnity_engine::render::shader::programs::metal::bindless_textures;
use concinnity_engine::render::shadow::capture::{
    CAPTURE_SHADOW_CASCADES, CAPTURE_SHADOW_MAP_SIZE,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::ns_string;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer as _, MTLDevice as _, MTLLoadAction, MTLRenderPassDescriptor,
    MTLResourceOptions, MTLStoreAction, MTLTexture,
};

use super::bindless_args::{ResourceIdWriter, bindless_block_len};
use super::context::{BINDLESS_TEXTURE_COUNT, MtlContext};
use super::cull::{CullSceneBuffers, ViewCull};
use super::depth::CLEAR_DEPTH;
use super::draw::main::SceneLight;
use super::draw::shadow::ShadowView;
use super::error::allocation_failed;
use super::scoped_encoder::ScopedEncoder;
use super::texture::create_shadow_map_array;

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

// One capture's shadow: its map, the block its faces shade with, and the
// texture arguments that name the map in place of the frame's.
pub(in crate::metal) struct CaptureShadow {
    map: Retained<ProtocolObject<dyn MTLTexture>>,
    uniforms: ShadowUniforms,
    // The lights as the capture started, whose sun the cascades look along.
    lights: LightUniforms,
    // One per face, each written as its face records, since the GPU may still
    // be reading the last face's.
    tex_args: Vec<Buffer>,
}

// The sun shadow one face shades with: the light blocks to bind, and the map its
// texture arguments name.
#[derive(Clone, Copy)]
pub(in crate::metal) struct FaceShadow<'a> {
    pub light: SceneLight<'a>,
    pub map: &'a ProtocolObject<dyn MTLTexture>,
}

impl CaptureShadow {
    // The block a face recorded under `frame` binds: this capture's cascades,
    // with the far shadow and clouds the frame's maps hold now.
    pub(in crate::metal) fn face_uniforms(&self, frame: &ShadowUniforms) -> ShadowUniforms {
        ShadowUniforms {
            clouds: frame.clouds,
            far: frame.far,
            ..self.uniforms
        }
    }

    // What a face shading with `uniforms` (`face_uniforms`) binds.
    pub(in crate::metal) fn face_shadow<'a>(
        &'a self,
        uniforms: &'a ShadowUniforms,
    ) -> FaceShadow<'a> {
        FaceShadow {
            light: SceneLight {
                lights: &self.lights,
                shadow: uniforms,
            },
            map: &self.map,
        }
    }

    // `face`'s texture arguments: the frame's `args`, naming this capture's map
    // as the cascades'. `None` past the last face.
    pub(in crate::metal) fn face_args(&self, face: usize, args: &Buffer) -> Option<&Buffer> {
        let own = self.tex_args.get(face)?;
        let len = own.length().min(args.length());
        // SAFETY: both are live shared-storage buffers at least `len` bytes long and
        // distinct, and only `face`'s own commands, not recorded yet, read `own`.
        unsafe {
            own.contents()
                .cast::<u8>()
                .copy_from_nonoverlapping(args.contents().cast::<u8>(), len);
        }
        ResourceIdWriter::new(own).set(bindless_textures::SHADOW_MAP, &self.map);
        Some(own)
    }
}

impl MtlContext {
    // The shadow of a capture starting this frame from `eye`, its map not drawn
    // yet. `None` in a world without sun shadows, whose faces keep the frame's
    // empty set.
    pub(in crate::metal) fn new_capture_shadow(
        &self,
        eye: [f32; 3],
    ) -> RenderResult<Option<Box<CaptureShadow>>> {
        if !self.shadow.enabled {
            return Ok(None);
        }
        let device = &self.hw.device;
        let tex_args = (0..CAPTURE_FACES)
            .map(|_| {
                device
                    .newBufferWithLength_options(
                        bindless_block_len(BINDLESS_TEXTURE_COUNT),
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or_else(|| allocation_failed("probe texture arguments"))
            })
            .collect::<RenderResult<Vec<_>>>()?;
        Ok(Some(Box::new(CaptureShadow {
            map: create_shadow_map_array(device, CAPTURE_SHADOW_MAP_SIZE, CAPTURE_SHADOW_CASCADES)?,
            uniforms: self
                .state
                .planner
                .shadow
                .capture_uniforms(eye, self.state.lights.sun().direction),
            lights: *self.state.lights.uniforms(),
            tex_args,
        })))
    }

    // Cull the capture's records into each of its cascades and draw them. The
    // lists are the frame's own cascade set, which its culls rewrite later in
    // the queue.
    pub(in crate::metal) fn encode_capture_shadow(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        shadow: &CaptureShadow,
        object_buffer: &Buffer,
        draw_args_buffer: &Buffer,
        deformed_skinned: Option<&Buffer>,
        counts: super::context::DrawRecordCounts,
    ) -> RenderResult<()> {
        let cascades: [ViewCull; CAPTURE_SHADOW_CASCADES as usize] = std::array::from_fn(|c| {
            ViewCull::every_size(c, Frustum::from_shadow(shadow.uniforms.light_vps[c]))
        });
        if let Some(pipeline) = &self.cull.shadow_pipeline {
            let scene = CullSceneBuffers {
                object_buffer,
                draw_args_buffer,
                counts,
            };
            let enc = self.begin_shadow_culls(cmd_buf, &scene)?;
            self.encode_view_culls(&enc, pipeline, &self.cull.shadow_views, &cascades, counts);
        }
        for c in 0..cascades.len() {
            let desc = MTLRenderPassDescriptor::new();
            let depth = desc.depthAttachment();
            depth.setTexture(Some(&shadow.map));
            depth.setSlice(c);
            depth.setLoadAction(MTLLoadAction::Clear);
            depth.setStoreAction(MTLStoreAction::Store);
            depth.setClearDepth(CLEAR_DEPTH);
            let enc = ScopedEncoder::new(
                cmd_buf
                    .renderCommandEncoderWithDescriptor(&desc)
                    .ok_or_else(|| {
                        RenderError::Other("failed to get probe shadow encoder".to_string())
                    })?,
                ns_string!("probe shadow cascade"),
            );
            self.draw_shadow_view(
                &enc,
                ShadowView {
                    uniforms: &shadow.uniforms,
                    vp_index: u32::saturating_from(c),
                    set: &self.cull.shadow_views,
                    region: c,
                    target: self.cascade_shadow_target(),
                    counts,
                },
                object_buffer,
                deformed_skinned,
            );
        }
        Ok(())
    }
}
