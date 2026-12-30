//! The prop reflection probe on Vulkan: the six cube faces of the scene seen
//! from the prop, rendered every frame on the frame's command buffer from the
//! frame's own records like a planar mirror, and their convolution into the
//! probe's cube of the probe array. The faces leave the sky out, which the
//! probe's readers add behind what the faces cover. The record and the plan
//! are the shared `probe::prop`, and the faces, their layout and the order of
//! the steps the shared `probe::prop_capture`; this module owns the capture and
//! records each step. Mirrors `metal::prop_probe`.
//!
//! Each face has a cull slot of its own per frame in flight, so the six culls
//! share their barriers and the six draws one rendering scope.

use ash::vk;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::render_types::{GpuDrawArgs, GpuObjectData};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::planar_reflection::PixelRect;
use concinnity_engine::render::probe::bake::CAPTURE_FACES;
use concinnity_engine::render::probe::book::ProbeBook;
use concinnity_engine::render::probe::capture::PrefilterPlan;
use concinnity_engine::render::probe::prop::prop_probe_plan;
use concinnity_engine::render::probe::prop_capture::{
    PropAtlas, PropFaces, PropProbePass, face_ring_index,
};
use concinnity_engine::render::probe::prop_schedule::{PropProbeHost, PropProbeSchedule};
use concinnity_engine::render::probe::radiance::FaceStorage;

use super::allocator::PooledBuffer;
use super::compact::{CompactBuffers, DrawLists};
use super::context::{HDR_FORMAT, VkContext};
use super::descriptor_layout::{PROBE_RECORDS_SSBO_BINDING, PoolSizes, global_set};
use super::draw::ViewUniforms;
use super::global_set::{GlobalBindings, GlobalSetContents};
use super::graph_exec::GraphFrameParams;
use super::probe::{CaptureCull, FaceCull, FacePacking};
use super::probe_prefilter::{PrefilterGpu, PrefilterTarget};
use super::set_writes::SetWrites;
use super::texture::{GpuImage, ImageSpec, create_image, create_image_view};
use crate::vulkan::main_pass::{self, MainAttachments, MainClose, MainOpen, Target};
use crate::vulkan::owned::VkDevice;
use crate::vulkan::record::Recorder;
use crate::vulkan::rendering::{ImageUse, Transition};
use crate::vulkan::set_pool::PooledSet;

const FACE_DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

// The world's prop probe: where it captures this frame, and the capture it
// renders into. `None` capture until the first frame that rides one.
#[derive(Default)]
pub(in crate::vulkan) struct PropProbe {
    // Where this frame captures, and whether building the capture failed.
    pub(in crate::vulkan) schedule: PropProbeSchedule,
    gpu: Option<PropProbeGpu>,
}

// What the capture is built against; a change rebuilds it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct CaptureKey {
    resolution: u32,
    cubes: vk::Image,
    samples: vk::SampleCountFlags,
    records: usize,
    hiz: Option<vk::ImageView>,
}

// The capture and the convolution into the probe's cube, the targets the faces
// share, and per face and frame in flight a cull slot and a view.
struct PropProbeGpu {
    key: CaptureKey,
    plan: PrefilterPlan,
    prefilter: PrefilterGpu,
    // The finished tiles, which the copies into the capture read, the
    // multisampled color that resolves into them (with MSAA), and the depth.
    atlas: GpuImage,
    color: Option<GpuImage>,
    depth: GpuImage,
    frames: usize,
    // Everything below is per face and frame, at `face_ring_index`. The face's
    // view block and the global set binding it with that frame's lighting and
    // probes.
    view_bufs: Vec<PooledBuffer>,
    global_sets: Vec<PooledSet>,
    // The cull set reading that frame's records, the packing set, and the
    // lists, status and group counts they write.
    cull_sets: Vec<PooledSet>,
    compact_sets: Vec<PooledSet>,
    indirect_bufs: Vec<PooledBuffer>,
    _status_bufs: Vec<PooledBuffer>,
    _group_counts: Vec<PooledBuffer>,
    // The cull's Hi-Z set with Hi-Z off, when the world runs Hi-Z.
    hiz_set: Option<PooledSet>,
    _hiz_ubo: Option<PooledBuffer>,
}

// The size of the target the faces of `plan` share.
fn atlas_extent(plan: &PrefilterPlan) -> vk::Extent2D {
    let atlas = PropAtlas::new(plan.face_size());
    vk::Extent2D {
        width: atlas.width(),
        height: atlas.height(),
    }
}

// The prop probe's pool: a global set, a cull set and a packing set for each
// of the `ring` faces, and one Hi-Z set (an image and a UBO) when the world
// runs Hi-Z.
fn prop_pool_sizes(ring: u32, has_hiz: u32) -> PoolSizes {
    PoolSizes::default()
        .sets(&global_set(), ring)
        .sets(&super::init::main_cull_set(), ring)
        .sets(&super::compact::compact_set(), ring)
        .add(vk::DescriptorType::UNIFORM_BUFFER, has_hiz)
        .add(vk::DescriptorType::SAMPLED_IMAGE, has_hiz)
}

// What face set `i` of `frames` binds: its view, and frame `i % frames`'s
// lighting and probes.
fn face_contents(
    bindings: &GlobalBindings<'_>,
    view: vk::Buffer,
    frame: usize,
) -> GlobalSetContents {
    bindings
        .off_camera(
            view,
            bindings.uniforms.light_ubo_buffers[frame].buffer(),
            bindings.shadow.probe_ubos[frame].buffer(),
            bindings.canopy(frame),
        )
        .with_probes(bindings, frame)
}

impl PropProbe {
    // Rewrite binding `binding` of every face set from what it is built with
    // now. The caller has idled the device.
    pub(in crate::vulkan) fn rewrite_global_binding(
        &self,
        device: &VkDevice,
        bindings: &GlobalBindings<'_>,
        binding: u32,
    ) {
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        for (i, set) in gpu.global_sets.iter().enumerate() {
            face_contents(bindings, gpu.view_bufs[i].buffer(), i % gpu.frames)
                .write_binding(device, set, binding);
        }
    }

    // Point frame `frame`'s face sets at that frame's probe records, after its
    // records buffer was replaced. The frame's fence has retired.
    pub(in crate::vulkan) fn rewrite_probe_records(
        &self,
        device: &VkDevice,
        bindings: &GlobalBindings<'_>,
        frame: usize,
    ) {
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        for i in (0..gpu.global_sets.len()).filter(|i| i % gpu.frames == frame) {
            face_contents(bindings, gpu.view_bufs[i].buffer(), frame).write_binding(
                device,
                &gpu.global_sets[i],
                PROBE_RECORDS_SSBO_BINDING,
            );
        }
    }
}

impl PropProbeHost for VkContext {
    // Whether this backend can capture the world's prop probe: the bindless
    // cull and packing it draws through, the convolution kernels, and a cube
    // for it.
    fn prop_probe_supported(&self) -> bool {
        self.cull.cull_kernels.is_some()
            && self.cull.compact.is_some()
            && self.cull.bindless_pipeline_layout.is_some()
            && self.probe.prefilter.is_some()
            && self.probe.gpu.cubes.is_some()
            && self.probe.prop.schedule.available(&self.state.probes)
    }

    fn prop_probe_schedule(&mut self) -> (&mut PropProbeSchedule, &mut ProbeBook) {
        (&mut self.probe.prop.schedule, &mut self.state.probes)
    }

    // Build the capture for faces of `resolution` texels, unless the one held
    // already matches. The replaced capture's resources retire through the
    // allocator and the device's retire queue, after the frames still reading
    // them.
    fn ensure_prop_capture(&mut self, resolution: u32) -> RenderResult<()> {
        let key = self
            .prop_capture_key(resolution)
            .ok_or_else(|| RenderError::Other("probe: no cube array for the prop probe".into()))?;
        if self.probe.prop.gpu.as_ref().is_some_and(|g| g.key == key) {
            return Ok(());
        }
        self.probe.prop.gpu = None;
        self.probe.prop.gpu = Some(PropProbeGpu::new(self, key)?);
        Ok(())
    }

    fn drop_prop_capture(&mut self) {
        self.probe.prop.gpu = None;
    }
}

impl VkContext {
    // What a capture of `resolution`-texel faces is built against this frame.
    fn prop_capture_key(&self, resolution: u32) -> Option<CaptureKey> {
        let cubes = self.probe.gpu.cubes.as_ref()?;
        let object_buf = self.cull.object_buffers.first()?;
        Some(CaptureKey {
            resolution,
            cubes: cubes.image(),
            samples: self.targets.msaa_samples,
            records: object_buf.byte_len() / size_of::<GpuObjectData>(),
            hiz: self
                .cull
                .hiz
                .as_ref()
                .map(super::hiz::HiZResources::read_set_view),
        })
    }

    // The `PropProbe` node, whose steps the shared `PropProbePass` orders.
    pub(in crate::vulkan) fn encode_prop_probe(
        &self,
        rec: &Recorder<'_>,
        params: &GraphFrameParams<'_>,
    ) -> RenderResult<()> {
        let (Some(frame), Some(gpu)) = (
            self.probe.prop.schedule.frame(),
            self.probe.prop.gpu.as_ref(),
        ) else {
            return Ok(());
        };
        let Some(bindless_set) = self.cull.bindless_sets.get(params.frame_idx) else {
            return Ok(());
        };
        let shading = self.face_shading(
            concinnity_core::math::narrow_f32(params.frame.elapsed),
            FaceStorage::PROBE,
            &self.state.view.daylight,
        );
        VkPropPass {
            ctx: self,
            rec,
            gpu,
            bindless_set,
            frame: params.frame_idx % gpu.frames,
        }
        .encode(&frame.faces(&shading))
    }
}

// One frame's recording of the node: the command buffer it goes on, the
// capture it fills, and the frame slot its records and textures come from.
struct VkPropPass<'a> {
    ctx: &'a VkContext,
    rec: &'a Recorder<'a>,
    gpu: &'a PropProbeGpu,
    bindless_set: &'a PooledSet,
    frame: usize,
}

impl VkPropPass<'_> {
    // Where face `face` of this frame sits in the per-face rings.
    fn ring(&self, face: usize) -> usize {
        face_ring_index(face, self.gpu.frames, self.frame)
    }

    fn packing(&self, face: usize) -> FacePacking<'_> {
        let ring = self.ring(face);
        FacePacking {
            set: &self.gpu.compact_sets[ring],
            lists: DrawLists {
                buffer: self.gpu.indirect_bufs[ring].buffer(),
                commands: self.gpu.key.records,
            },
            records: self.gpu.key.records,
        }
    }
}

impl PropProbePass for VkPropPass<'_> {
    fn cull_faces(&self, faces: &PropFaces) -> RenderResult<()> {
        let culls: [_; CAPTURE_FACES] = std::array::from_fn(|i| {
            let face = &faces.faces[i];
            self.gpu.view_bufs[self.ring(i)].write_val(0, &face.view);
            FaceCull {
                set: &self.gpu.cull_sets[self.ring(i)],
                packing: self.packing(i),
                view: CaptureCull {
                    frustum: &face.frustum,
                    eye: faces.eye,
                    exclude: faces.exclude,
                    capture_tiles: self.ctx.state.placement.capture_tiles,
                },
            }
        });
        self.ctx
            .encode_probe_culls(self.rec, self.gpu.hiz_set.as_ref(), &culls);
        Ok(())
    }

    fn draw_faces(&self, faces: &PropFaces) -> RenderResult<()> {
        let at = self.gpu.attachments();
        let clear = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: PropAtlas::CLEAR,
            },
        };
        main_pass::begin(self.rec, &at, MainOpen::Clear(clear), MainClose::Copied);
        for (i, face) in faces.faces.iter().enumerate() {
            let tile = vk::Rect2D {
                offset: tile_offset(face.tile),
                extent: vk::Extent2D {
                    width: face.tile.width,
                    height: face.tile.height,
                },
            };
            self.ctx.draw_face(
                self.rec,
                (tile, tile),
                [&self.gpu.global_sets[self.ring(i)], self.bindless_set],
                self.packing(i),
            );
        }
        main_pass::end(self.rec, &at, MainClose::Copied);
        Ok(())
    }

    fn copy_faces(&self, faces: &PropFaces) -> RenderResult<()> {
        let capture = self.gpu.prefilter.capture_image();
        // The last convolution sampled the capture, which the copies and the
        // pyramid build refill whole.
        self.rec.transition(&[Transition::color(
            capture,
            ImageUse::Sampled,
            ImageUse::TransferDst,
        )
        .discarding()]);
        let top = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let copies: [_; CAPTURE_FACES] = std::array::from_fn(|i| {
            let tile = faces.faces[i].tile;
            let vk::Offset2D { x, y } = tile_offset(tile);
            vk::ImageCopy::default()
                .src_subresource(top)
                .src_offset(vk::Offset3D { x, y, z: 0 })
                .dst_subresource(top.base_array_layer(u32::saturating_from(i)))
                .extent(vk::Extent3D {
                    width: tile.width,
                    height: tile.height,
                    depth: 1,
                })
        });
        self.rec.copy_image(
            self.gpu.atlas.image,
            ImageUse::TransferSrc.layout(),
            capture,
            ImageUse::TransferDst.layout(),
            &copies,
        );
        Ok(())
    }

    fn convolve(&self) -> RenderResult<()> {
        let (ctx, rec, gpu) = (self.ctx, self.rec, self.gpu);
        ctx.encode_probe_pyramid(rec, &gpu.prefilter, &gpu.plan)?;
        for mip in 1..gpu.plan.mips() {
            ctx.encode_probe_ggx_mip(rec, &gpu.prefilter, &gpu.plan, mip)?;
        }
        VkContext::encode_probe_cube_readable(rec, &gpu.prefilter);
        Ok(())
    }
}

fn tile_offset(tile: PixelRect) -> vk::Offset2D {
    vk::Offset2D {
        x: i32::saturating_from(tile.x),
        y: i32::saturating_from(tile.y),
    }
}

impl PropProbeGpu {
    // The images the faces render over: the atlas, or the multisampled color
    // that resolves into it.
    fn attachments(&self) -> MainAttachments {
        let atlas = Target::of(&self.atlas);
        let (color, resolve) = match &self.color {
            Some(color) => (Target::of(color), Some(atlas)),
            None => (atlas, None),
        };
        // The last frame copied out of the atlas.
        MainAttachments::off_camera(
            (color, resolve),
            ImageUse::TransferSrc,
            &self.depth,
            vk::Rect2D::default().extent(atlas_extent(&self.plan)),
        )
    }

    fn new(ctx: &VkContext, key: CaptureKey) -> RenderResult<Self> {
        let device = &ctx.hw.device;
        let alloc = &ctx.hw.alloc;
        let missing =
            |what: &str| RenderError::Other(format!("probe: no {what} for the prop probe"));
        let pipelines = ctx
            .probe
            .prefilter
            .as_ref()
            .ok_or_else(|| missing("prefilter"))?;
        let cubes = ctx
            .probe
            .gpu
            .cubes
            .as_ref()
            .ok_or_else(|| missing("cube array"))?;
        let cube = ctx
            .state
            .probes
            .prop_cube()
            .ok_or_else(|| missing("cube"))?;
        let kernels = ctx
            .cull
            .cull_kernels
            .as_ref()
            .ok_or_else(|| missing("cull"))?;
        let compact = ctx
            .cull
            .compact
            .as_ref()
            .ok_or_else(|| missing("packing"))?;
        let plan = prop_probe_plan(key.resolution);
        let frames = ctx.cull.object_buffers.len();

        let prefilter = PrefilterGpu::new(
            device,
            alloc,
            pipelines,
            &plan,
            PrefilterTarget::probe(cubes, cube, &plan)?,
        )?;

        let vk::Extent2D { width, height } = atlas_extent(&plan);
        let target = |format, usage, samples| -> RenderResult<GpuImage> {
            let aspect = if format == FACE_DEPTH_FORMAT {
                vk::ImageAspectFlags::DEPTH
            } else {
                vk::ImageAspectFlags::COLOR
            };
            let pooled = create_image(
                alloc,
                &ImageSpec {
                    width,
                    height,
                    format,
                    tiling: vk::ImageTiling::OPTIMAL,
                    usage,
                    mem_props: vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    samples,
                },
            )?;
            let view = create_image_view(device, pooled.image(), format, aspect)?;
            Ok(GpuImage::from_pooled(pooled, view))
        };
        let msaa = key.samples != vk::SampleCountFlags::TYPE_1;
        let color = msaa
            .then(|| {
                target(
                    HDR_FORMAT,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
                    key.samples,
                )
            })
            .transpose()?;
        let atlas = target(
            HDR_FORMAT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::SampleCountFlags::TYPE_1,
        )?;
        let depth = target(
            FACE_DEPTH_FORMAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            key.samples,
        )?;

        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ring = CAPTURE_FACES * frames;
        let view_bufs = (0..ring)
            .map(|_| {
                alloc.create_buffer(
                    size_of::<ViewUniforms>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                    host,
                )
            })
            .collect::<RenderResult<Vec<_>>>()?;

        let records = key.records;
        let object_range = (records * size_of::<GpuObjectData>()).max(4) as u64;
        let args_range = (records * size_of::<GpuDrawArgs>()).max(4) as u64;
        let status_size = (records * size_of::<u32>()).max(4) as u64;
        let group_count_size = super::compact::group_count_bytes(records);
        let device_local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let per_face = |bytes, usage| {
            (0..ring)
                .map(|_| alloc.create_buffer(bytes, usage, device_local))
                .collect::<RenderResult<Vec<_>>>()
        };
        let indirect_bufs = per_face(
            super::compact::indirect_buffer_bytes(records),
            super::compact::INDIRECT_USAGE,
        )?;
        let status_bufs = per_face(status_size, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let group_counts = per_face(group_count_size, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        super::compact::zero_indirect_buffers(
            device,
            ctx.commands.command_pool,
            ctx.hw.graphics_queue,
            &indirect_bufs,
        )?;

        let has_hiz = u32::from(key.hiz.is_some());
        let ring_sets = u32::saturating_from(ring);
        let sizes = prop_pool_sizes(ring_sets, has_hiz).build();
        let pool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&sizes)
                    .max_sets(3 * ring_sets + has_hiz),
            )
            .map_err(|e| super::error::map_vk_result(e, "prop probe descriptor pool"))?;

        let bindings = ctx.global_bindings();
        let global_sets = pool.alloc(ctx.descriptors.global_set_layout.handle(), ring)?;
        for (i, set) in global_sets.iter().enumerate() {
            face_contents(&bindings, view_bufs[i].buffer(), i % frames).write(device, set);
        }
        let cull_sets = pool.alloc(kernels.set_layout.handle(), ring)?;
        let compact_sets = pool.alloc(compact.set_layout.handle(), ring)?;
        for i in 0..ring {
            let f = i % frames;
            let variants = ctx.cull.variant_buffers[f].buffer();
            let draw_args = ctx.cull.draw_args_buffers[f].buffer();
            SetWrites::new(&cull_sets[i])
                .storage_buffer(0, ctx.cull.object_buffers[f].buffer(), object_range)
                .storage_buffer(1, draw_args, args_range)
                .storage_buffer(2, group_counts[i].buffer(), group_count_size)
                .storage_buffer(3, status_bufs[i].buffer(), status_size)
                .storage_buffer(4, variants, super::init::VARIANT_BUFFER_BYTES)
                .apply(device);
            super::compact::write_compact_set(
                device,
                &compact_sets[i],
                &CompactBuffers {
                    variants: (variants, super::init::VARIANT_BUFFER_BYTES),
                    draw_args: (draw_args, args_range),
                    status: (status_bufs[i].buffer(), status_size),
                    group_counts: (group_counts[i].buffer(), group_count_size),
                    lists: DrawLists {
                        buffer: indirect_bufs[i].buffer(),
                        commands: records,
                    },
                },
            );
        }
        let (hiz_set, hiz_ubo) = match (ctx.cull.hiz.as_ref(), key.hiz) {
            (Some(hiz), Some(view)) => {
                let (set, ubo) = super::hiz::off_camera_read_set(
                    alloc,
                    device,
                    &pool,
                    hiz.read_set_layout.handle(),
                    view,
                )?;
                (Some(set), Some(ubo))
            }
            _ => (None, None),
        };

        Ok(Self {
            key,
            plan,
            prefilter,
            atlas,
            color,
            depth,
            frames,
            view_bufs,
            global_sets,
            cull_sets,
            compact_sets,
            indirect_bufs,
            _status_bufs: status_bufs,
            _group_counts: group_counts,
            hiz_set,
            _hiz_ubo: hiz_ubo,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The pool holds every binding of every set the prop probe allocates.
    #[test]
    fn the_prop_probe_pool_covers_its_sets() {
        let cull = super::super::init::main_cull_set();
        let compact = super::super::compact::compact_set();
        for ring in [6, 12, 18] {
            assert!(prop_pool_sizes(ring, 1).covers(&[
                (&global_set(), ring),
                (&cull, ring),
                (&compact, ring),
            ]));
        }
    }
}
