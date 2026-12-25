//! A sampled image's texels on their way to the GPU: packed into one staging
//! buffer, then copied into a device-local image by a one-shot command buffer
//! that leaves it `SHADER_READ_ONLY_OPTIMAL`.

use ash::vk;
use concinnity_engine::render::backend::error::RenderResult;

use super::error::map_vk_result;
use super::owned::VkDevice;
use super::texture::{
    GpuImage, GpuUploadContext, LayoutTransition, SubresourceRange, UploadInFlight, finish_upload,
    one_shot_submit_nowait, transition_image_layout_range,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ImageShape {
    Flat,
    // Six layers, in the order +X, -X, +Y, -Y, +Z, -Z.
    Cube,
    Volume,
}

impl ImageShape {
    const fn layers(self) -> u32 {
        match self {
            Self::Cube => 6,
            Self::Flat | Self::Volume => 1,
        }
    }

    const fn image_type(self) -> vk::ImageType {
        match self {
            Self::Flat | Self::Cube => vk::ImageType::TYPE_2D,
            Self::Volume => vk::ImageType::TYPE_3D,
        }
    }

    const fn view_type(self) -> vk::ImageViewType {
        match self {
            Self::Flat => vk::ImageViewType::TYPE_2D,
            Self::Cube => vk::ImageViewType::CUBE,
            Self::Volume => vk::ImageViewType::TYPE_3D,
        }
    }

    fn flags(self) -> vk::ImageCreateFlags {
        match self {
            Self::Cube => vk::ImageCreateFlags::CUBE_COMPATIBLE,
            Self::Flat | Self::Volume => vk::ImageCreateFlags::empty(),
        }
    }
}

// A single-sample image filled once and then only sampled.
#[derive(Clone, Copy)]
pub(super) struct SampledImage<'a> {
    pub shape: ImageShape,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub format: vk::Format,
    // Names the image in errors.
    pub label: &'a str,
}

// One level of one layer: its texels, or its 4x4 blocks, tightly packed.
#[derive(Clone, Copy)]
pub(super) struct Subresource<'a> {
    pub mip: u32,
    pub layer: u32,
    pub extent: vk::Extent3D,
    pub data: &'a [u8],
}

impl SampledImage<'_> {
    // Create the image and fill it with `subresources`, without waiting for the
    // copy. The final transition orders every later submission after it.
    pub(super) fn upload_deferred(
        &self,
        ctx: &GpuUploadContext<'_>,
        subresources: &[Subresource<'_>],
    ) -> RenderResult<(GpuImage, UploadInFlight)> {
        let total: usize = subresources.iter().map(|s| s.data.len()).sum();
        let staging = ctx.alloc.create_buffer(
            total as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mut offset = 0;
        for subresource in subresources {
            staging.write_bytes(offset, subresource.data);
            offset += subresource.data.len();
        }

        let image = self.create(ctx)?;
        let regions = copy_regions(subresources);
        let all = SubresourceRange {
            base_layer: 0,
            layer_count: self.shape.layers(),
            base_mip: 0,
            mip_count: self.mips,
        };
        let cmd = one_shot_submit_nowait(ctx.device, ctx.command_pool, ctx.queue, |rec| {
            let to = |old_layout, new_layout| {
                let transition = LayoutTransition {
                    old_layout,
                    new_layout,
                    aspect: vk::ImageAspectFlags::COLOR,
                };
                transition_image_layout_range(rec, image.image, transition, all);
            };
            to(
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            rec.copy_buffer_to_image(
                staging.buffer(),
                image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
            to(
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        })?;
        Ok((image, UploadInFlight { staging, cmd }))
    }

    // Synchronous `upload_deferred`: waits for the copy, then frees the staging.
    pub(super) fn upload(
        &self,
        ctx: &GpuUploadContext<'_>,
        subresources: &[Subresource<'_>],
    ) -> RenderResult<GpuImage> {
        let (image, in_flight) = self.upload_deferred(ctx, subresources)?;
        finish_upload(ctx, in_flight)?;
        Ok(image)
    }

    // The empty image, with one view over all of it.
    fn create(&self, ctx: &GpuUploadContext<'_>) -> RenderResult<GpuImage> {
        let info = vk::ImageCreateInfo::default()
            .flags(self.shape.flags())
            .image_type(self.shape.image_type())
            .extent(self.extent)
            .mip_levels(self.mips)
            .array_layers(self.shape.layers())
            .format(self.format)
            .tiling(vk::ImageTiling::OPTIMAL)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .samples(vk::SampleCountFlags::TYPE_1);
        let pooled = ctx
            .alloc
            .create_image(&info, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .map_err(|e| e.context(format_args!("create_image ({})", self.label)))?;
        let view = create_view(
            ctx.device,
            pooled.image(),
            self.shape.view_type(),
            self.format,
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(self.mips)
                .layer_count(self.shape.layers()),
            self.label,
        )?;
        Ok(GpuImage::from_pooled(pooled, view))
    }
}

// Where each subresource goes from its place in the staging buffer. A row
// length of 0 means tightly packed rows, of blocks for a compressed format.
fn copy_regions(subresources: &[Subresource<'_>]) -> Vec<vk::BufferImageCopy> {
    let mut offset = 0;
    subresources
        .iter()
        .map(|subresource| {
            let region = vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(subresource.mip)
                        .base_array_layer(subresource.layer)
                        .layer_count(1),
                )
                .image_extent(subresource.extent);
            offset += subresource.data.len() as vk::DeviceSize;
            region
        })
        .collect()
}

// A view of `range` of `image`. `label` names it in errors.
pub(super) fn create_view(
    device: &VkDevice,
    image: vk::Image,
    view_type: vk::ImageViewType,
    format: vk::Format,
    range: vk::ImageSubresourceRange,
    label: &str,
) -> RenderResult<vk::ImageView> {
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(view_type)
        .format(format)
        .subresource_range(range);
    // SAFETY: the create-info is live for the call, and each handle it names belongs to this
    // device.
    unsafe { device.create_image_view(&info, None) }
        .map_err(|e| map_vk_result(e, &format!("create_image_view ({label})")))
}

#[cfg(test)]
mod tests;
