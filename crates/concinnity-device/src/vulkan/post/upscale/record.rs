// Recording one frame's upscale: the barriers that hand the inputs and the
// output to a backend's dispatch, and the one that hands the output on to the
// bloom + composite sampling.

use ash::vk;
use concinnity_engine::render::backend::error::RenderResult;

use super::{UpscaleBackend, UpscaleImage, UpscaleInputs};
use crate::upscale_sdk::UpscaleCamera;
use crate::vulkan::reactive_mask::clear_outside_pass;
use crate::vulkan::record::Recorder;
use crate::vulkan::texture::LayoutTransition;

// The source / destination stage + access scopes one `image_barrier`
// synchronizes.
#[derive(Clone, Copy)]
pub(super) struct BarrierSync {
    pub(super) src_stage: vk::PipelineStageFlags,
    pub(super) src_access: vk::AccessFlags,
    pub(super) dst_stage: vk::PipelineStageFlags,
    pub(super) dst_access: vk::AccessFlags,
}

// One image barrier with explicit stages/access (the upscalers read their
// inputs in the COMPUTE stage; the generic `transition_image_layout` helper
// targets FRAGMENT, which would not synchronize the compute reads).
pub(super) fn image_barrier(
    rec: &Recorder<'_>,
    image: vk::Image,
    transition: LayoutTransition,
    sync: BarrierSync,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(transition.old_layout)
        .new_layout(transition.new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: transition.aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
        .src_access_mask(sync.src_access)
        .dst_access_mask(sync.dst_access);
    rec.pipeline_barrier(
        sync.src_stage,
        sync.dst_stage,
        &[],
        &[],
        std::slice::from_ref(&barrier),
    );
}

// Where the reactive mask a dispatch reads comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReactiveSource {
    // A particle or transparent pass wrote it this frame.
    Written,
    // Nothing wrote it, and the backend must have one, so it is cleared first.
    Cleared,
}

impl ReactiveSource {
    // The mask's source this frame, or `None` when the dispatch goes without.
    pub(super) fn pick(written: bool, required: bool) -> Option<Self> {
        if written {
            Some(Self::Written)
        } else if required {
            Some(Self::Cleared)
        } else {
            None
        }
    }
}

// The render-resolution images one frame's upscale reads: color, motion and the
// mask in SHADER_READ_ONLY_OPTIMAL, depth in DEPTH_STENCIL_ATTACHMENT_OPTIMAL.
pub(super) struct UpscaleSources {
    pub(super) color: UpscaleImage,
    pub(super) depth: UpscaleImage,
    pub(super) motion: UpscaleImage,
    pub(super) reactive: Option<(UpscaleImage, ReactiveSource)>,
}

// Record `upscaler`'s dispatch over `sources`, leaving its output in
// SHADER_READ_ONLY_OPTIMAL for bloom + composite. The inputs are left where
// the upscaler leaves them; the next frame's passes reset them.
pub(super) fn record_upscale(
    rec: &Recorder<'_>,
    upscaler: &dyn UpscaleBackend,
    sources: &UpscaleSources,
    camera: UpscaleCamera,
) -> RenderResult<()> {
    let written_mask = match sources.reactive {
        Some((mask, ReactiveSource::Written)) => Some(mask.image),
        Some((mask, ReactiveSource::Cleared)) => {
            clear_outside_pass(rec, mask.image);
            None
        }
        None => None,
    };
    // Make the producers' writes visible to the upscaler's compute reads and
    // move depth to SHADER_READ_ONLY; color and velocity already rest there.
    let color_read = BarrierSync {
        src_stage: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        src_access: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        dst_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
        dst_access: vk::AccessFlags::SHADER_READ,
    };
    let stay_read_only = LayoutTransition {
        old_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        aspect: vk::ImageAspectFlags::COLOR,
    };
    for image in [sources.color.image, sources.motion.image]
        .into_iter()
        .chain(written_mask)
    {
        image_barrier(rec, image, stay_read_only, color_read);
    }
    image_barrier(
        rec,
        sources.depth.image,
        LayoutTransition {
            old_layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            aspect: vk::ImageAspectFlags::DEPTH,
        },
        BarrierSync {
            src_stage: vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            src_access: vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            dst_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
            dst_access: vk::AccessFlags::SHADER_READ,
        },
    );
    // The output rests in SHADER_READ_ONLY after the previous frame's bloom +
    // composite sampled it; flip it back to GENERAL for the write (skipped on
    // the first frame, where it starts in GENERAL).
    let output = upscaler.output();
    if output.layout.get() != vk::ImageLayout::GENERAL {
        image_barrier(
            rec,
            output.image.image,
            LayoutTransition {
                old_layout: output.layout.get(),
                new_layout: vk::ImageLayout::GENERAL,
                aspect: vk::ImageAspectFlags::COLOR,
            },
            output.writes.acquire(
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::SHADER_READ,
            ),
        );
        output.layout.set(vk::ImageLayout::GENERAL);
    }

    upscaler.dispatch(
        rec.raw(),
        UpscaleInputs {
            color: &sources.color,
            depth: &sources.depth,
            motion: &sources.motion,
            reactive: sources.reactive.as_ref().map(|(mask, _)| mask),
        },
        camera,
    )?;

    image_barrier(
        rec,
        output.image.image,
        LayoutTransition {
            old_layout: vk::ImageLayout::GENERAL,
            new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            aspect: vk::ImageAspectFlags::COLOR,
        },
        output.writes.release_to_sampling(),
    );
    output.layout.set(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    Ok(())
}

#[cfg(test)]
mod tests;
