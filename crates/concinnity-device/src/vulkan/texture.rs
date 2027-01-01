// Vulkan image/texture creation helpers.
// Texture uploads go through `staged_texture`, on a one-shot command buffer.

use ash::vk;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::mipmap;
use concinnity_engine::gfx::render_types;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::depth::DEPTH_CLEAR;
use concinnity_engine::render::output::color_lut::{IDENTITY_LUT, IDENTITY_LUT_SIZE};

use super::allocator::{DeviceAllocator, PooledBuffer, PooledImage};
use super::depth::SHADOW_SAMPLE_COMPARE;
use super::error::map_vk_result;
use crate::vulkan::owned::{OwnedSampler, VkDevice};
use crate::vulkan::record::Recorder;
use crate::vulkan::staged_texture::{ImageShape, SampledImage, Subresource, create_view};

// Opaque handle to a GPU image: cached raw handles for the bind sites, backed
// by a pooled allocation that owns the image, its memory, and every view.
// Dropping the last holder retires all of them through the allocator.
pub(super) struct GpuImage {
    pub image: vk::Image,
    pub view: vk::ImageView,
    // Auxiliary image views for the same image (e.g. per-cascade DSVs for an
    // array shadow map). Owned by the pooled allocation alongside `view`.
    pub aux_views: Vec<vk::ImageView>,
    pooled: PooledImage,
}

impl GpuImage {
    // A null-handle placeholder, replaced by a real allocation before first use.
    pub(super) fn null() -> Self {
        Self {
            image: vk::Image::null(),
            view: vk::ImageView::null(),
            aux_views: Vec::new(),
            pooled: PooledImage::null(),
        }
    }

    // Wrap a pooled image and its primary view, tying the view's lifetime to
    // the allocation.
    pub(super) fn from_pooled(pooled: PooledImage, view: vk::ImageView) -> Self {
        pooled.attach_view(view);
        Self {
            image: pooled.image(),
            view,
            aux_views: Vec::new(),
            pooled,
        }
    }

    // Add an auxiliary view, destroyed with the image.
    pub(super) fn push_aux_view(&mut self, view: vk::ImageView) {
        self.pooled.attach_view(view);
        self.aux_views.push(view);
    }
}

// Find a memory type index that satisfies both the type filter and required properties.
pub(super) fn find_memory_type(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    type_filter: u32,
    properties: vk::MemoryPropertyFlags,
) -> RenderResult<u32> {
    // SAFETY: a property query on a live handle; it only reads.
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    for i in 0..mem_props.memory_type_count {
        if (type_filter & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(properties)
        {
            return Ok(i);
        }
    }
    Err(RenderError::Other(
        "no suitable memory type found".to_string(),
    ))
}

// Immutable description of a 2-D image to allocate.
#[derive(Clone, Copy)]
pub(super) struct ImageSpec {
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub tiling: vk::ImageTiling,
    pub usage: vk::ImageUsageFlags,
    pub mem_props: vk::MemoryPropertyFlags,
    pub samples: vk::SampleCountFlags,
}

// Allocate a pooled VkImage from `spec`.
pub(super) fn create_image(alloc: &DeviceAllocator, spec: &ImageSpec) -> RenderResult<PooledImage> {
    let &ImageSpec {
        width,
        height,
        format,
        tiling,
        usage,
        mem_props,
        samples,
    } = spec;
    let img_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .format(format)
        .tiling(tiling)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .samples(samples);
    alloc.create_image(&img_info, mem_props)
}

// Create a VkImageView for a 2-D image.
pub(super) fn create_image_view(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
) -> RenderResult<vk::ImageView> {
    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1),
        );
    // SAFETY: the create-info and every slice it borrows are live for the call, and each handle it
    // names belongs to this device.
    unsafe { device.create_image_view(&view_info, None) }
        .map_err(|e| map_vk_result(e, "create_image_view"))
}

// Submit a short-lived command buffer without waiting. The caller must not free
// it, or anything it references, until a wait or a later fence on the same
// queue proves it retired.
pub(super) fn one_shot_submit_nowait<F>(
    device: &ash::Device,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    f: F,
) -> RenderResult<vk::CommandBuffer>
where
    F: FnOnce(&Recorder<'_>),
{
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the create-info and every slice it borrows are live for the call, and each handle it
    // names belongs to this device.
    let rec = unsafe { device.allocate_command_buffers(&alloc_info) }
        .map_err(|e| map_vk_result(e, "one_shot allocate"))?[0];

    // Freshly allocated, so not in flight.
    let rec = Recorder::begin(device, rec, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .map_err(|e| map_vk_result(e, "one_shot begin"))?;
    f(&rec);
    let rec = rec.end().map_err(|e| map_vk_result(e, "one_shot end"))?;

    let submit_info = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&rec));
    // SAFETY: every command buffer in `submit_bufs` was ended and belongs to this frame slot, the
    // semaphores and fence were created from this device, and `submit_info` borrows all of them for
    // the call.
    unsafe { device.queue_submit(queue, std::slice::from_ref(&submit_info), vk::Fence::null()) }
        .map_err(|e| map_vk_result(e, "one_shot submit"))?;
    Ok(rec)
}

// Execute a short-lived command buffer and wait for it to complete.
pub(super) fn one_shot_submit<F>(
    device: &ash::Device,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    f: F,
) -> RenderResult<()>
where
    F: FnOnce(&Recorder<'_>),
{
    let cmd = one_shot_submit_nowait(device, command_pool, queue, f)?;
    // SAFETY: `queue` belongs to this device; the wait takes no borrowed state.
    unsafe { device.queue_wait_idle(queue) }.map_err(|e| map_vk_result(e, "one_shot wait"))?;
    // SAFETY: every handle here was created from this device and is destroyed exactly once; the
    // caller has already waited for the device to go idle, so no submission still references them.
    unsafe { device.free_command_buffers(command_pool, std::slice::from_ref(&cmd)) };
    Ok(())
}

// A layout transition described by its endpoints and the aspect it applies to.
#[derive(Clone, Copy)]
pub(super) struct LayoutTransition {
    pub old_layout: vk::ImageLayout,
    pub new_layout: vk::ImageLayout,
    pub aspect: vk::ImageAspectFlags,
}

// The subset of an image's layers and mips a barrier or copy touches.
#[derive(Clone, Copy)]
pub(super) struct SubresourceRange {
    pub base_layer: u32,
    pub layer_count: u32,
    pub base_mip: u32,
    pub mip_count: u32,
}

// Transition `layer_count` layers of an image from one layout to another via
// a pipeline barrier. Used by the array shadow map and cube uploads.
pub(super) fn transition_image_layout_range(
    rec: &Recorder<'_>,
    image: vk::Image,
    transition: LayoutTransition,
    range: SubresourceRange,
) {
    let LayoutTransition {
        old_layout,
        new_layout,
        aspect,
    } = transition;
    let SubresourceRange {
        base_layer,
        layer_count,
        base_mip,
        mip_count,
    } = range;
    let (src_access, dst_access, src_stage, dst_stage) =
        layout_transition_access(old_layout, new_layout);

    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(base_mip)
                .level_count(mip_count)
                .base_array_layer(base_layer)
                .layer_count(layer_count),
        )
        .src_access_mask(src_access)
        .dst_access_mask(dst_access);

    rec.pipeline_barrier(
        src_stage,
        dst_stage,
        &[],
        &[],
        std::slice::from_ref(&barrier),
    );
}

fn layout_transition_access(
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) -> (
    vk::AccessFlags,
    vk::AccessFlags,
    vk::PipelineStageFlags,
    vk::PipelineStageFlags,
) {
    match (old_layout, new_layout) {
        (vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL) => (
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
        ),
        (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) => (
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        ),
        (vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL) => (
            vk::AccessFlags::empty(),
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
        ),
        (vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL) => (
            vk::AccessFlags::empty(),
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        ),
        (vk::ImageLayout::UNDEFINED, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) => (
            vk::AccessFlags::empty(),
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        ),
        (
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        ) => (
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        ),
        (
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        ) => (
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
        ),
        _ => (
            vk::AccessFlags::empty(),
            vk::AccessFlags::empty(),
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
        ),
    }
}

// Transition an image from one layout to another via a pipeline barrier.
pub(super) fn transition_image_layout(
    rec: &Recorder<'_>,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    aspect: vk::ImageAspectFlags,
) {
    transition_image_layout_array(rec, image, old_layout, new_layout, aspect, 1);
}

// Variant of `transition_image_layout` that covers every layer of an array
// image (e.g. the 4-layer shadow array).
pub(super) fn transition_image_layout_array(
    rec: &Recorder<'_>,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    aspect: vk::ImageAspectFlags,
    layer_count: u32,
) {
    transition_image_layout_range(
        rec,
        image,
        LayoutTransition {
            old_layout,
            new_layout,
            aspect,
        },
        SubresourceRange {
            base_layer: 0,
            layer_count,
            base_mip: 0,
            mip_count: 1,
        },
    );
}

// The handles needed to allocate a resource and run a one-shot upload: the
// device allocator plus the transient command pool and the queue the copy is
// submitted to.
#[derive(Clone, Copy)]
pub(super) struct GpuUploadContext<'a> {
    pub alloc: &'a DeviceAllocator,
    pub device: &'a VkDevice,
    pub command_pool: vk::CommandPool,
    pub queue: vk::Queue,
}

// The transient resources a deferred texture upload leaves in flight: the
// staging buffer the copy reads from and the submitted one-shot command
// buffer. Neither may be freed until the GPU retired the upload; the texture
// streaming path parks these on `VkContext`'s `stream.retires`.
pub(super) struct UploadInFlight {
    pub staging: PooledBuffer,
    pub cmd: vk::CommandBuffer,
}

// A streamed texture swap's debris, parked until pending frames stop sampling
// the replaced image and the upload has retired. Only the command buffer is
// freed by hand.
pub(super) struct StreamedUploadRetire {
    pub _image: GpuImage,
    pub _staging: PooledBuffer,
    pub cmd: vk::CommandBuffer,
}

impl StreamedUploadRetire {
    pub(super) fn destroy(&self, device: &VkDevice, command_pool: vk::CommandPool) {
        // SAFETY: the handle was created from this device and is destroyed exactly once; the caller
        // has already waited for the device to go idle, so no submission still references it.
        unsafe {
            device.free_command_buffers(command_pool, std::slice::from_ref(&self.cmd));
        }
    }
}

// Upload RGBA pixels to a device-local RGBA8 image with a CPU box-filtered mip
// chain, without waiting: the final transition orders every later submission
// after the copy. For the backend's own textures; scene textures arrive with
// cooked chains through `upload_texture_image_deferred`.
pub(super) fn upload_texture_deferred(
    ctx: &GpuUploadContext<'_>,
    width: u32,
    height: u32,
    pixels: &[u8],
) -> RenderResult<(GpuImage, UploadInFlight)> {
    let base = (width as usize) * (height as usize) * 4;
    if pixels.len() < base {
        return Err(RenderError::Other(format!(
            "pixel data too short for {}x{} RGBA texture ({} bytes, need {})",
            width,
            height,
            pixels.len(),
            base
        )));
    }

    let chain = mipmap::generate_mip_chain(width, height, pixels);
    let levels: Vec<TextureLevel<'_>> = chain
        .iter()
        .map(|m| TextureLevel {
            width: m.width,
            height: m.height,
            data: &m.pixels,
        })
        .collect();
    upload_texture_levels_deferred(ctx, vk::Format::R8G8B8A8_UNORM, &levels)
}

// One mip level handed to `upload_texture_levels_deferred`: its texel
// dimensions plus the tightly packed level bytes (RGBA8 pixels or 4x4 blocks,
// per the upload's Vulkan format).
pub(super) struct TextureLevel<'a> {
    pub width: u32,
    pub height: u32,
    pub data: &'a [u8],
}

// Vulkan equivalent of a compiled texture payload format. The BC formats need
// the `textureCompressionBC` device feature, enabled in `vulkan::device`. sRGB
// color is decoded as it is sampled where `srgb`; BC5 holds no color.
fn vk_texture_format(
    format: concinnity_engine::bake::texture::TextureFormat,
    srgb: bool,
) -> vk::Format {
    use concinnity_engine::bake::texture::TextureFormat;
    match (format, srgb) {
        (TextureFormat::Rgba8, false) => vk::Format::R8G8B8A8_UNORM,
        (TextureFormat::Rgba8, true) => vk::Format::R8G8B8A8_SRGB,
        (TextureFormat::Bc1, false) => vk::Format::BC1_RGBA_UNORM_BLOCK,
        (TextureFormat::Bc1, true) => vk::Format::BC1_RGBA_SRGB_BLOCK,
        (TextureFormat::Bc3, false) => vk::Format::BC3_UNORM_BLOCK,
        (TextureFormat::Bc3, true) => vk::Format::BC3_SRGB_BLOCK,
        (TextureFormat::Bc5, _) => vk::Format::BC5_UNORM_BLOCK,
        (TextureFormat::Bc7, false) => vk::Format::BC7_UNORM_BLOCK,
        (TextureFormat::Bc7, true) => vk::Format::BC7_SRGB_BLOCK,
    }
}

// Upload a decoded texture into a 2-D image, every level exactly as the image
// carries them: RGBA8 with its cooked chain, or a block-compressed
// (BC1/BC3/BC5/BC7) container chain.
pub(super) fn upload_texture_image_deferred(
    ctx: &GpuUploadContext<'_>,
    image: &concinnity_engine::bake::texture::TextureImage,
) -> RenderResult<(GpuImage, UploadInFlight)> {
    image.validate().map_err(RenderError::Other)?;
    let levels: Vec<TextureLevel<'_>> = image
        .mips
        .iter()
        .map(|m| TextureLevel {
            width: m.width,
            height: m.height,
            data: &m.data,
        })
        .collect();
    upload_texture_levels_deferred(ctx, vk_texture_format(image.format, image.srgb), &levels)
}

// Synchronous `upload_texture_image_deferred`.
pub(super) fn upload_texture_image(
    ctx: &GpuUploadContext<'_>,
    image: &concinnity_engine::bake::texture::TextureImage,
) -> RenderResult<GpuImage> {
    let (img, in_flight) = upload_texture_image_deferred(ctx, image)?;
    finish_upload(ctx, in_flight)?;
    Ok(img)
}

// Wait out a deferred upload and free its transient resources: the queue
// idles, the command buffer returns to the pool, and the dropped staging
// retires immediately so an upload loop reuses one staging range instead of
// accumulating every upload's.
pub(super) fn finish_upload(
    ctx: &GpuUploadContext<'_>,
    in_flight: UploadInFlight,
) -> RenderResult<()> {
    // SAFETY: `ctx.queue` belongs to `ctx.device`; the wait takes no borrowed state.
    unsafe { ctx.device.queue_wait_idle(ctx.queue) }
        .map_err(|e| map_vk_result(e, "upload wait"))?;
    // SAFETY: every handle here was created from this device and is destroyed exactly once; the
    // caller has already waited for the device to go idle, so no submission still references them.
    unsafe {
        ctx.device
            .free_command_buffers(ctx.command_pool, std::slice::from_ref(&in_flight.cmd));
    }
    drop(in_flight);
    ctx.alloc.reclaim_idle();
    Ok(())
}

// Upload pre-built mip levels of any Vulkan format into a device-local image
// without waiting for the copy. `buffer_row_length(0)` keeps each region
// tightly packed, which for block-compressed formats means one row of 4x4
// blocks per image row.
fn upload_texture_levels_deferred(
    ctx: &GpuUploadContext<'_>,
    format: vk::Format,
    levels: &[TextureLevel<'_>],
) -> RenderResult<(GpuImage, UploadInFlight)> {
    let base = levels
        .first()
        .ok_or_else(|| RenderError::Other("texture upload has no mip level".into()))?;
    let subresources: Vec<Subresource<'_>> = levels
        .iter()
        .enumerate()
        .map(|(mip, level)| Subresource {
            mip: u32::saturating_from(mip),
            layer: 0,
            extent: flat_extent(level.width, level.height),
            data: level.data,
        })
        .collect();
    SampledImage {
        shape: ImageShape::Flat,
        extent: flat_extent(base.width, base.height),
        mips: u32::saturating_from(levels.len()),
        format,
        label: "texture",
    }
    .upload_deferred(ctx, &subresources)
}

fn flat_extent(width: u32, height: u32) -> vk::Extent3D {
    vk::Extent3D {
        width,
        height,
        depth: 1,
    }
}

// Synchronous `upload_texture_deferred`: waits for the copy, then frees the
// transient upload resources. The init-time upload paths use this.
pub(super) fn upload_texture(
    ctx: &GpuUploadContext<'_>,
    width: u32,
    height: u32,
    pixels: &[u8],
) -> RenderResult<GpuImage> {
    let (img, in_flight) = upload_texture_deferred(ctx, width, height, pixels)?;
    finish_upload(ctx, in_flight)?;
    Ok(img)
}

// Create a 1x1 opaque white RGBA texture (fallback when no albedo asset is present).
pub(super) fn create_fallback_white(ctx: &GpuUploadContext<'_>) -> RenderResult<GpuImage> {
    upload_texture(ctx, 1, 1, &[255u8, 255, 255, 255])
}

// Create a 1x1 flat-normal RGBA texture (tangent-space (0,0,1) = no perturbation).
pub(super) fn create_fallback_flat_normal(ctx: &GpuUploadContext<'_>) -> RenderResult<GpuImage> {
    upload_texture(ctx, 1, 1, &[128u8, 128, 255, 255])
}

// Upload a 3D color-grading LUT: `size`³ RGBA8 texels in red-fastest order,
// copied verbatim into a 3D image left SHADER_READ_ONLY.
pub(super) fn upload_color_lut(
    ctx: &GpuUploadContext<'_>,
    size: u32,
    data: &[u8],
) -> RenderResult<GpuImage> {
    let needed = (size as usize).pow(3) * 4;
    if data.len() < needed {
        return Err(RenderError::Other(format!(
            "color LUT data too short for size {}: {} bytes, need {}",
            size,
            data.len(),
            needed
        )));
    }

    let extent = vk::Extent3D {
        width: size,
        height: size,
        depth: size,
    };
    SampledImage {
        shape: ImageShape::Volume,
        extent,
        mips: 1,
        format: vk::Format::R8G8B8A8_UNORM,
        label: "color LUT",
    }
    .upload(ctx, &[whole_image(extent, &data[..needed])])
}

// Upload a square float lookup table as a 2D image. `components` selects the
// format: 4 -> R32G32B32A32_SFLOAT, 2 -> R32G32_SFLOAT. Used for the two
// area-light LTC tables, which are scene-independent (fitted at build time) and
// uploaded once at init.
pub(super) fn upload_float_lut(
    ctx: &GpuUploadContext<'_>,
    size: u32,
    components: u32,
    texels: &[f32],
) -> RenderResult<GpuImage> {
    let needed = (size as usize) * (size as usize) * components as usize;
    if texels.len() < needed {
        return Err(RenderError::Other(format!(
            "float LUT data too short for {size}x{size}x{components}: {} floats, need {needed}",
            texels.len()
        )));
    }
    let format = match components {
        4 => vk::Format::R32G32B32A32_SFLOAT,
        2 => vk::Format::R32G32_SFLOAT,
        other => {
            return Err(RenderError::Other(format!(
                "unsupported float LUT component count {other}"
            )));
        }
    };

    let extent = flat_extent(size, size);
    SampledImage {
        shape: ImageShape::Flat,
        extent,
        mips: 1,
        format,
        label: "float LUT",
    }
    .upload(
        ctx,
        &[whole_image(extent, bytemuck::cast_slice(&texels[..needed]))],
    )
}

// The one level of a single-level, single-layer image.
fn whole_image(extent: vk::Extent3D, data: &[u8]) -> Subresource<'_> {
    Subresource {
        mip: 0,
        layer: 0,
        extent,
        data,
    }
}

// Upload the identity color LUT, so the `sampler3D` binding stays valid even
// when the world declares no `ColorLut`.
pub(super) fn create_fallback_color_lut(ctx: &GpuUploadContext<'_>) -> RenderResult<GpuImage> {
    upload_color_lut(ctx, IDENTITY_LUT_SIZE, &IDENTITY_LUT)
}

// The far shadow's D16_UNORM map, `size` texels square: one view, sampled and
// attached through the same 2D view. Rests sampled, as the cascades do, so the
// graph's first producer barrier starts from the image's real layout.
pub(super) fn create_far_shadow_map(
    ctx: &GpuUploadContext<'_>,
    size: u32,
) -> RenderResult<GpuImage> {
    let &GpuUploadContext {
        alloc,
        device,
        command_pool,
        queue,
    } = ctx;
    let pooled = create_image(
        alloc,
        &ImageSpec {
            width: size,
            height: size,
            format: vk::Format::D16_UNORM,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            mem_props: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            samples: vk::SampleCountFlags::TYPE_1,
        },
    )
    .map_err(|e| e.context("create_image (far shadow)"))?;
    let image = pooled.image();
    one_shot_submit(device, command_pool, queue, |rec| {
        transition_image_layout_array(
            rec,
            image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageAspectFlags::DEPTH,
            1,
        );
    })?;
    let view = create_image_view(
        device,
        image,
        vk::Format::D16_UNORM,
        vk::ImageAspectFlags::DEPTH,
    )?;
    Ok(GpuImage::from_pooled(pooled, view))
}

// Clear the 1x1 fallback array to the depth clear value and rest it sampled. No
// pass ever renders the fallback, so this is the only write it gets.
fn clear_shadow_fallback(rec: &Recorder<'_>, image: vk::Image, layer_count: u32) {
    transition_image_layout_array(
        rec,
        image,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageAspectFlags::DEPTH,
        layer_count,
    );
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::DEPTH)
        .level_count(1)
        .layer_count(layer_count);
    rec.clear_depth_stencil_image(
        image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ClearDepthStencilValue {
            depth: DEPTH_CLEAR,
            stencil: 0,
        },
        range,
    );
    transition_image_layout_array(
        rec,
        image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::ImageAspectFlags::DEPTH,
        layer_count,
    );
}

// Create a `layers`-slice D32 array shadow map (see `shadow_map_array`), rested
// sampled. An empty request yields a 1x1 single-layer map cleared to the far
// plane, so every compare is lit; cascade selection falls back to layer 0.
pub(super) fn create_shadow_map_array(
    ctx: &GpuUploadContext<'_>,
    size: u32,
    layers: u32,
) -> RenderResult<GpuImage> {
    let img = shadow_map_array(ctx.alloc, ctx.device, size, layers)?;
    let layer_count = render_types::shadow_array_extent(size, layers).layers;
    // Rest the cascades sampled, as the graph's producer barrier expects on frame 0.
    one_shot_submit(ctx.device, ctx.command_pool, ctx.queue, |rec| {
        if size == 0 || layers == 0 {
            clear_shadow_fallback(rec, img.image, layer_count);
        } else {
            transition_image_layout_array(
                rec,
                img.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageAspectFlags::DEPTH,
                layer_count,
            );
        }
    })?;
    Ok(img)
}

// A `layers`-slice D32 array shadow map still in the undefined layout: one
// sampled array view, and one single-layer view per cascade for rendering.
pub(super) fn shadow_map_array(
    alloc: &DeviceAllocator,
    device: &VkDevice,
    size: u32,
    layers: u32,
) -> RenderResult<GpuImage> {
    let extent = render_types::shadow_array_extent(size, layers);
    let (w, h, layer_count) = (extent.size, extent.size, extent.layers);
    let fallback = size == 0 || layers == 0;
    let clear_usage = if fallback {
        vk::ImageUsageFlags::TRANSFER_DST
    } else {
        vk::ImageUsageFlags::empty()
    };
    let img_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(layer_count)
        .format(vk::Format::D32_SFLOAT)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | clear_usage,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .samples(vk::SampleCountFlags::TYPE_1);
    let pooled = alloc
        .create_image(&img_info, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .map_err(|e| e.context("create_image (shadow array)"))?;
    let image = pooled.image();

    let depth_view = |view_type, first_layer, layers, label: &str| {
        create_view(
            device,
            image,
            view_type,
            vk::Format::D32_SFLOAT,
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::DEPTH)
                .level_count(1)
                .base_array_layer(first_layer)
                .layer_count(layers),
            label,
        )
    };
    // Sampled view: 2D array over every layer.
    let view = depth_view(
        vk::ImageViewType::TYPE_2D_ARRAY,
        0,
        layer_count,
        "shadow array",
    )?;
    // Per-slice attachment views (one per cascade).
    let aux_views = (0..layer_count)
        .map(|layer| depth_view(vk::ImageViewType::TYPE_2D, layer, 1, "shadow slice"))
        .collect::<RenderResult<Vec<_>>>()?;

    let mut img = GpuImage::from_pooled(pooled, view);
    for v in aux_views {
        img.push_aux_view(v);
    }
    Ok(img)
}

// Create a device-local depth image for the main pass.
pub(super) fn create_depth_image(
    ctx: &GpuUploadContext<'_>,
    width: u32,
    height: u32,
    samples: vk::SampleCountFlags,
) -> RenderResult<GpuImage> {
    let &GpuUploadContext {
        alloc,
        device,
        command_pool,
        queue,
    } = ctx;
    let pooled = create_image(
        alloc,
        &ImageSpec {
            width,
            height,
            format: vk::Format::D32_SFLOAT,
            tiling: vk::ImageTiling::OPTIMAL,
            // SAMPLED so the passes over the scene can read depth in a fragment shader.
            usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            mem_props: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            samples,
        },
    )?;
    let image = pooled.image();
    one_shot_submit(device, command_pool, queue, |rec| {
        transition_image_layout(
            rec,
            image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::ImageAspectFlags::DEPTH,
        );
    })?;
    let view = create_image_view(
        device,
        image,
        vk::Format::D32_SFLOAT,
        vk::ImageAspectFlags::DEPTH,
    )?;
    Ok(GpuImage::from_pooled(pooled, view))
}

// Create a multisampled color image for the MSAA resolve target.
pub(super) fn create_msaa_color_image(
    ctx: &GpuUploadContext<'_>,
    width: u32,
    height: u32,
    format: vk::Format,
    samples: vk::SampleCountFlags,
) -> RenderResult<GpuImage> {
    let &GpuUploadContext {
        alloc,
        device,
        command_pool,
        queue,
    } = ctx;
    let pooled = create_image(
        alloc,
        &ImageSpec {
            width,
            height,
            format,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: vk::ImageUsageFlags::TRANSIENT_ATTACHMENT
                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            mem_props: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            samples,
        },
    )?;
    let image = pooled.image();
    one_shot_submit(device, command_pool, queue, |rec| {
        transition_image_layout(
            rec,
            image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageAspectFlags::COLOR,
        );
    })?;
    let view = create_image_view(device, image, format, vk::ImageAspectFlags::COLOR)?;
    Ok(GpuImage::from_pooled(pooled, view))
}

// A single-sample color image for the HDR resolve: rendered into by the main
// pass and sampled by the composite.
pub(super) fn create_hdr_resolve_image(
    alloc: &DeviceAllocator,
    device: &VkDevice,
    width: u32,
    height: u32,
    format: vk::Format,
) -> RenderResult<GpuImage> {
    let pooled = create_image(
        alloc,
        &ImageSpec {
            width,
            height,
            format,
            tiling: vk::ImageTiling::OPTIMAL,
            // TRANSFER_SRC so the raymarch pass can snapshot the resolved scene
            // into its `scene_color` refraction tap before compositing the SDF
            // volumes.
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
            mem_props: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            samples: vk::SampleCountFlags::TYPE_1,
        },
    )?;
    let view = create_image_view(device, pooled.image(), format, vk::ImageAspectFlags::COLOR)?;
    Ok(GpuImage::from_pooled(pooled, view))
}

// Linear repeat sampler for scene textures, unclamped LOD, with anisotropy when
// `max_anisotropy > 1.0`.
pub(super) fn create_sampler_linear_repeat(
    device: &VkDevice,
    max_anisotropy: f32,
) -> RenderResult<OwnedSampler> {
    let aniso = max_anisotropy > 1.0;
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::REPEAT)
        .address_mode_v(vk::SamplerAddressMode::REPEAT)
        .address_mode_w(vk::SamplerAddressMode::REPEAT)
        .anisotropy_enable(aniso)
        .max_anisotropy(if aniso { max_anisotropy } else { 1.0 })
        .border_color(vk::BorderColor::INT_OPAQUE_BLACK)
        .unnormalized_coordinates(false)
        .compare_enable(false)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .min_lod(0.0)
        .max_lod(vk::LOD_CLAMP_NONE);
    device
        .create_sampler(&info)
        .map_err(|e| map_vk_result(e, "linear repeat sampler"))
}

// Compare sampler for PCF shadow sampling, lit where the reference depth is no
// farther from the light than the stored caster.
pub(super) fn create_sampler_shadow(device: &VkDevice) -> RenderResult<OwnedSampler> {
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .anisotropy_enable(false)
        .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
        .unnormalized_coordinates(false)
        .compare_enable(true)
        .compare_op(SHADOW_SAMPLE_COMPARE)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR);
    device
        .create_sampler(&info)
        .map_err(|e| map_vk_result(e, "shadow sampler"))
}

// Linear clamp sampler for text atlas lookups.
pub(super) fn create_sampler_linear_clamp(device: &VkDevice) -> RenderResult<OwnedSampler> {
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .anisotropy_enable(false)
        .border_color(vk::BorderColor::INT_OPAQUE_BLACK)
        .unnormalized_coordinates(false)
        .compare_enable(false)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR);
    device
        .create_sampler(&info)
        .map_err(|e| map_vk_result(e, "linear clamp sampler"))
}

// IBL textures produced by a single `EnvironmentMap` asset. Every backend holds
// the same set, so the fragment-shader code stays portable.
// `prefilter_mip_count == 0` means no EnvironmentMap is declared; the fragment
// shader then uses the flat albedo ambient term instead of IBL.
pub(super) struct EnvironmentMapTextures {
    pub irradiance: GpuImage,
    pub prefilter: GpuImage,
    pub prefilter_mip_count: u32,
}

// Create an RGBA32F cube with `mip_count` mips and upload it. `mip_bytes[m]`
// holds `6 * (face_size >> m)² * 16` bytes, face-major (+X, -X, +Y, -Y, +Z, -Z).
fn create_cube_image(
    ctx: &GpuUploadContext<'_>,
    face_size: u32,
    mip_bytes: &[&[u8]],
) -> RenderResult<GpuImage> {
    if mip_bytes.is_empty() {
        return Err(RenderError::Other(
            "cubemap upload: mip_bytes must not be empty".into(),
        ));
    }
    let mut faces = Vec::with_capacity(mip_bytes.len() * 6);
    for (m, bytes) in mip_bytes.iter().enumerate() {
        let needed = concinnity_engine::bake::environment_map::cube_mip_byte_len(face_size, m)?;
        if bytes.len() < needed {
            return Err(RenderError::Other(format!(
                "cubemap mip {} too short: {} bytes, need {}",
                m,
                bytes.len(),
                needed
            )));
        }
        let face_len = needed / 6;
        let mip = u32::saturating_from(m);
        // `cube_mip_byte_len` refused a level with no texels, so `mip` is a valid shift.
        let extent = flat_extent(face_size >> mip, face_size >> mip);
        faces.extend(
            (0u32..6)
                .zip(bytes.chunks_exact(face_len))
                .map(|(layer, data)| Subresource {
                    mip,
                    layer,
                    extent,
                    data,
                }),
        );
    }
    SampledImage {
        shape: ImageShape::Cube,
        extent: flat_extent(face_size, face_size),
        mips: u32::saturating_from(mip_bytes.len()),
        format: vk::Format::R32G32B32A32_SFLOAT,
        label: "cube",
    }
    .upload(ctx, &faces)
}

// Create a 1×1 RGBA32F cube of `value` for every face. Used as the IBL
// fallback when no `EnvironmentMap` is bound: the fragment shader keys off
// `prefilter_mip_count == 0` and skips IBL math, but the cube binding must
// still resolve to a valid texture.
pub(super) fn create_fallback_cubemap(
    ctx: &GpuUploadContext<'_>,
    value: [f32; 4],
) -> RenderResult<GpuImage> {
    let mut face_bytes = Vec::with_capacity(6 * 16);
    for _ in 0..6 {
        for v in &value {
            face_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    create_cube_image(ctx, 1, &[&face_bytes])
}

// Upload an `EnvironmentMap` payload into two cube textures: a single-mip
// irradiance cube and a multi-mip prefiltered radiance cube. Mirrors the
// Metal and DirectX upload paths.
pub(super) fn upload_environment_map(
    ctx: &GpuUploadContext<'_>,
    irradiance_face: u32,
    irradiance_bytes: &[u8],
    prefilter_face: u32,
    mip_bytes: &[&[u8]],
) -> RenderResult<EnvironmentMapTextures> {
    if mip_bytes.is_empty() {
        return Err(RenderError::Other(
            "envmap upload: prefilter mip_bytes must not be empty".into(),
        ));
    }
    let irradiance = create_cube_image(ctx, irradiance_face, &[irradiance_bytes])
        .map_err(|e| e.context("envmap irradiance"))?;
    let prefilter = create_cube_image(ctx, prefilter_face, mip_bytes)
        .map_err(|e| e.context("envmap prefilter"))?;
    Ok(EnvironmentMapTextures {
        irradiance,
        prefilter,
        prefilter_mip_count: u32::saturating_from(mip_bytes.len()),
    })
}

// Linear-clamp sampler with full mipmap support, used by the IBL prefilter
// cube (roughness → mip selection) and the irradiance cube.
pub(super) fn create_sampler_cube_linear(device: &VkDevice) -> RenderResult<OwnedSampler> {
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .anisotropy_enable(false)
        .border_color(vk::BorderColor::INT_OPAQUE_BLACK)
        .unnormalized_coordinates(false)
        .compare_enable(false)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .min_lod(0.0)
        .max_lod(vk::LOD_CLAMP_NONE);
    device
        .create_sampler(&info)
        .map_err(|e| map_vk_result(e, "cube sampler"))
}

// A snapshot of the HDR scene a later pass samples (SAMPLED | TRANSFER_DST,
// GPU-local), rested in SHADER_READ_ONLY so the first frame's snapshot barrier
// (SHADER_READ_ONLY -> TRANSFER_DST) matches.
pub(super) fn create_hdr_snapshot(
    alloc: &DeviceAllocator,
    device: &VkDevice,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    width: u32,
    height: u32,
) -> RenderResult<GpuImage> {
    let pooled = create_image(
        alloc,
        &ImageSpec {
            width: width.max(1),
            height: height.max(1),
            format: super::context::HDR_FORMAT,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            mem_props: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            samples: vk::SampleCountFlags::TYPE_1,
        },
    )?;
    let image = pooled.image();
    one_shot_submit(device, command_pool, queue, |rec| {
        transition_image_layout_range(
            rec,
            image,
            LayoutTransition {
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                aspect: vk::ImageAspectFlags::COLOR,
            },
            SubresourceRange {
                base_layer: 0,
                layer_count: 1,
                base_mip: 0,
                mip_count: 1,
            },
        );
    })?;
    let view = create_image_view(
        device,
        image,
        super::context::HDR_FORMAT,
        vk::ImageAspectFlags::COLOR,
    )?;
    Ok(GpuImage::from_pooled(pooled, view))
}

#[cfg(test)]
mod tests;
