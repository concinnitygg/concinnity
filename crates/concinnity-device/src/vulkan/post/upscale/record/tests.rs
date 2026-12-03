use std::cell::Cell;

use ash::vk;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::output::upscaler::VendorUpscaler;
use concinnity_engine::render::temporal::reactive_mask::ReactiveReader;
use concinnity_engine::transform::IDENTITY;

use super::super::{OutputGpu, OutputWrites, UpscaleOutput};
use super::*;
use crate::upscale_sdk::UpscaleExtent;
use crate::vulkan::allocator::DeviceAllocator;
use crate::vulkan::context::HDR_FORMAT;
use crate::vulkan::reactive_mask::REACTIVE_MASK_FORMAT;
use crate::vulkan::test_gpu::{TestGpu, test_gpu};
use crate::vulkan::texture::{
    GpuImage, ImageSpec, create_image, create_image_view, one_shot_submit,
};

const RENDER: (u32, u32) = (8, 8);
const OUTPUT: (u32, u32) = (16, 16);
// A different jitter each frame, so a dispatch shows it was handed its own frame's camera.
const JITTERS: [[f32; 2]; 3] = [[0.25, -0.25], [-0.375, 0.125], [0.0, 0.5]];

#[test]
fn a_written_mask_is_read_as_is_and_a_required_one_is_cleared() {
    assert_eq!(
        ReactiveSource::pick(true, false),
        Some(ReactiveSource::Written)
    );
    assert_eq!(
        ReactiveSource::pick(true, true),
        Some(ReactiveSource::Written)
    );
    assert_eq!(
        ReactiveSource::pick(false, true),
        Some(ReactiveSource::Cleared)
    );
    assert_eq!(ReactiveSource::pick(false, false), None);
}

// What one dispatch was handed.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Dispatched {
    color: vk::Image,
    depth: vk::Image,
    motion: vk::Image,
    reactive: Option<vk::Image>,
    jitter: [f32; 2],
}

// A backend whose dispatch clears its output and notes its inputs.
struct ClearingUpscaler {
    device: ash::Device,
    output: UpscaleOutput,
    jitter: Cell<[f32; 2]>,
    last: Cell<Option<Dispatched>>,
}

impl UpscaleBackend for ClearingUpscaler {
    fn vendor(&self) -> VendorUpscaler {
        VendorUpscaler::Fsr
    }

    fn extent(&self) -> UpscaleExtent {
        UpscaleExtent {
            render: RENDER,
            output: OUTPUT,
            scale: 0.5,
        }
    }

    fn output(&self) -> &UpscaleOutput {
        &self.output
    }

    fn jitter_offset(&self, frame_index: u32) -> [f32; 2] {
        JITTERS[frame_index as usize % JITTERS.len()]
    }

    fn jitter(&self) -> &Cell<[f32; 2]> {
        &self.jitter
    }

    fn dispatch(
        &self,
        cmd: vk::CommandBuffer,
        inputs: UpscaleInputs<'_>,
        camera: UpscaleCamera,
    ) -> RenderResult<()> {
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        // SAFETY: `cmd` is recording, and `record_upscale` put the output, which this device
        // created with TRANSFER_DST usage, in GENERAL before the dispatch.
        unsafe {
            self.device.cmd_clear_color_image(
                cmd,
                self.output.image.image,
                vk::ImageLayout::GENERAL,
                &vk::ClearColorValue {
                    float32: [0.5, 0.25, 0.125, 1.0],
                },
                std::slice::from_ref(&range),
            );
        }
        self.last.set(Some(Dispatched {
            color: inputs.color.image,
            depth: inputs.depth.image,
            motion: inputs.motion.image,
            reactive: inputs.reactive.map(|mask| mask.image),
            jitter: camera.jitter_offset,
        }));
        Ok(())
    }

    fn request_history_reset(&self) {}

    fn reactive_reader(&self) -> ReactiveReader {
        ReactiveReader::Xess
    }

    fn destroy(&mut self) {
        self.output.release();
    }
}

// The device, its allocator and a queue to submit each frame on.
struct Harness {
    gpu: TestGpu,
    alloc: DeviceAllocator,
    pool: vk::CommandPool,
    queue: vk::Queue,
}

impl Harness {
    fn new(gpu: TestGpu) -> Self {
        let alloc = DeviceAllocator::new(&gpu.instance, gpu.physical_device, &gpu.device, 2);
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(0);
        // SAFETY: the create-info is live for the call and names this device's queue family.
        let pool = unsafe { gpu.device.create_command_pool(&info, None) }.expect("pool");
        // SAFETY: family 0, index 0 is the one queue `test_gpu` created.
        let queue = unsafe { gpu.device.get_device_queue(0, 0) };
        Self {
            gpu,
            alloc,
            pool,
            queue,
        }
    }

    fn image(&self, format: vk::Format, usage: vk::ImageUsageFlags) -> GpuImage {
        let aspect = aspect_of(format);
        let pooled = create_image(
            &self.alloc,
            &ImageSpec {
                width: RENDER.0,
                height: RENDER.1,
                format,
                tiling: vk::ImageTiling::OPTIMAL,
                usage: usage | vk::ImageUsageFlags::SAMPLED,
                mem_props: vk::MemoryPropertyFlags::DEVICE_LOCAL,
                samples: vk::SampleCountFlags::TYPE_1,
            },
        )
        .expect("image");
        let view =
            create_image_view(&self.gpu.device, pooled.image(), format, aspect).expect("view");
        GpuImage::from_pooled(pooled, view)
    }

    fn submit(&self, record: impl FnOnce(&Recorder<'_>)) {
        one_shot_submit(&self.gpu.device, self.pool, self.queue, record).expect("submit");
    }

    fn destroy(self) {
        self.alloc.destroy();
        // SAFETY: every submit waited for the queue, so no command buffer from the pool is in
        // flight.
        unsafe { self.gpu.device.destroy_command_pool(self.pool, None) };
    }
}

fn aspect_of(format: vk::Format) -> vk::ImageAspectFlags {
    if format == vk::Format::D32_SFLOAT {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

fn described(image: &GpuImage, format: vk::Format) -> UpscaleImage {
    UpscaleImage {
        image: image.image,
        view: image.view,
        format,
        width: RENDER.0,
        height: RENDER.1,
        aspect: aspect_of(format),
    }
}

// Move `image` from `from` to the layout the frame's passes leave it in.
fn settle(rec: &Recorder<'_>, image: &UpscaleImage, from: vk::ImageLayout) {
    let new_layout = if image.aspect == vk::ImageAspectFlags::DEPTH {
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    } else {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    };
    image_barrier(
        rec,
        image.image,
        LayoutTransition {
            old_layout: from,
            new_layout,
            aspect: image.aspect,
        },
        BarrierSync {
            src_stage: vk::PipelineStageFlags::ALL_COMMANDS,
            src_access: vk::AccessFlags::MEMORY_WRITE,
            dst_stage: vk::PipelineStageFlags::ALL_COMMANDS,
            dst_access: vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        },
    );
}

#[test]
fn each_frame_hands_the_backend_its_inputs_and_leaves_the_output_sampled_on_gpu() {
    let Some(gpu) = test_gpu() else {
        return;
    };
    let harness = Harness::new(gpu);
    let attachment = vk::ImageUsageFlags::COLOR_ATTACHMENT;
    let color = harness.image(HDR_FORMAT, attachment);
    let motion = harness.image(vk::Format::R16G16_SFLOAT, attachment);
    let depth = harness.image(
        vk::Format::D32_SFLOAT,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    );
    let mask = harness.image(
        REACTIVE_MASK_FORMAT,
        attachment | vk::ImageUsageFlags::TRANSFER_DST,
    );
    let output = UpscaleOutput::create(
        OutputGpu {
            alloc: &harness.alloc,
            device: &harness.gpu.device,
            command_pool: harness.pool,
            queue: harness.queue,
        },
        OUTPUT,
        OutputWrites::storage_and_clear(),
    )
    .expect("output");
    let mut upscaler = ClearingUpscaler {
        device: harness.gpu.device.clone(),
        output,
        jitter: Cell::new(JITTERS[0]),
        last: Cell::new(None),
    };
    assert_eq!(upscaler.output.layout.get(), vk::ImageLayout::GENERAL);

    let mut sources = UpscaleSources {
        color: described(&color, HDR_FORMAT),
        depth: described(&depth, vk::Format::D32_SFLOAT),
        motion: described(&motion, vk::Format::R16G16_SFLOAT),
        reactive: None,
    };
    let mask_image = described(&mask, REACTIVE_MASK_FORMAT);
    let frames = [
        Some(ReactiveSource::Written),
        Some(ReactiveSource::Cleared),
        None,
    ];
    for (frame, source) in frames.into_iter().enumerate() {
        sources.reactive = source.map(|source| (mask_image, source));
        let rested = if frame == 0 {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        let mut recorded = Ok(());
        harness.submit(|rec| {
            for image in [&sources.color, &sources.motion, &sources.depth, &mask_image] {
                settle(rec, image, rested);
            }
            let camera = UpscaleCamera::new(JITTERS[frame], 0.0, 0.1, 1.0, 1.0, IDENTITY);
            recorded = record_upscale(rec, &upscaler, &sources, camera);
        });
        recorded.expect("record");
        assert_eq!(
            upscaler.last.take(),
            Some(Dispatched {
                color: color.image,
                depth: depth.image,
                motion: motion.image,
                reactive: source.map(|_| mask.image),
                jitter: JITTERS[frame],
            }),
            "frame {frame}"
        );
        assert_eq!(
            upscaler.output.layout.get(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
    }

    upscaler.destroy();
    drop((upscaler, color, motion, depth, mask));
    harness.destroy();
}
