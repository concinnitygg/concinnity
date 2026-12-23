use super::*;
use crate::vulkan::test_gpu::{TestDevice, TestQueue, test_device};
use concinnity_engine::bake::texture::TextureFormat;

// Every pair the texture paths transition through gets the access and stage
// scope of what wrote before and what reads after.
#[test]
fn known_transitions_scope_their_writer_and_reader() {
    use vk::ImageLayout as L;
    let cases = [
        (
            L::UNDEFINED,
            L::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TRANSFER,
        ),
        (
            L::TRANSFER_DST_OPTIMAL,
            L::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        ),
        (
            L::UNDEFINED,
            L::COLOR_ATTACHMENT_OPTIMAL,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        ),
        (
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            L::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        ),
        (
            L::SHADER_READ_ONLY_OPTIMAL,
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
        ),
    ];
    for (old, new, dst_access, dst_stage) in cases {
        let (_, access, _, stage) = layout_transition_access(old, new);
        assert_eq!(
            (access, stage),
            (dst_access, dst_stage),
            "{old:?} -> {new:?}"
        );
    }

    // A depth target read after it was written waits on the late depth tests.
    let (src_access, _, src_stage, _) = layout_transition_access(
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        L::SHADER_READ_ONLY_OPTIMAL,
    );
    assert_eq!(src_access, vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE);
    assert_eq!(src_stage, vk::PipelineStageFlags::LATE_FRAGMENT_TESTS);
}

// A pair the table does not know falls back to a full barrier rather than an
// empty one that would order nothing.
#[test]
fn an_unknown_transition_waits_on_everything() {
    let (src_access, dst_access, src_stage, dst_stage) =
        layout_transition_access(vk::ImageLayout::GENERAL, vk::ImageLayout::PRESENT_SRC_KHR);
    assert!(src_access.is_empty() && dst_access.is_empty());
    assert_eq!(src_stage, vk::PipelineStageFlags::ALL_COMMANDS);
    assert_eq!(dst_stage, vk::PipelineStageFlags::ALL_COMMANDS);
}

#[test]
fn each_cooked_format_has_its_vulkan_format() {
    let cases = [
        (
            TextureFormat::Rgba8,
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_SRGB,
        ),
        (
            TextureFormat::Bc1,
            vk::Format::BC1_RGBA_UNORM_BLOCK,
            vk::Format::BC1_RGBA_SRGB_BLOCK,
        ),
        (
            TextureFormat::Bc3,
            vk::Format::BC3_UNORM_BLOCK,
            vk::Format::BC3_SRGB_BLOCK,
        ),
        (
            TextureFormat::Bc5,
            vk::Format::BC5_UNORM_BLOCK,
            vk::Format::BC5_UNORM_BLOCK,
        ),
        (
            TextureFormat::Bc7,
            vk::Format::BC7_UNORM_BLOCK,
            vk::Format::BC7_SRGB_BLOCK,
        ),
    ];
    for (cooked, linear, srgb) in cases {
        assert_eq!(vk_texture_format(cooked, false), linear, "{cooked:?}");
        assert_eq!(vk_texture_format(cooked, true), srgb, "{cooked:?}");
    }
}

// A test device and the queue its uploads run on.
struct Uploads {
    gpu: TestDevice,
    queue: TestQueue,
}

impl Uploads {
    fn new() -> Option<Self> {
        let gpu = test_device(2)?;
        let queue = gpu.queue();
        Some(Self { gpu, queue })
    }

    fn ctx(&self) -> GpuUploadContext<'_> {
        GpuUploadContext {
            alloc: &self.queue.alloc,
            device: &self.gpu.device,
            command_pool: self.queue.pool,
            queue: self.queue.queue,
        }
    }

    // Free the queue's resources once every image is gone.
    fn finish(self) {
        self.queue.destroy(&self.gpu.device);
    }
}

// RGBA32F texels for one cube mip of `face` texels a side.
fn cube_mip(face: usize) -> Vec<u8> {
    vec![0; 6 * face * face * 16]
}

#[test]
fn texture_uploads_refuse_too_few_pixels_on_gpu() {
    let Some(up) = Uploads::new() else {
        return;
    };
    let error = upload_texture(&up.ctx(), 2, 2, &[0; 15])
        .err()
        .expect("short");
    assert_eq!(
        error.to_string(),
        "pixel data too short for 2x2 RGBA texture (15 bytes, need 16)"
    );
    let white = create_fallback_white(&up.ctx()).expect("a 1x1 white texture");
    let normal = create_fallback_flat_normal(&up.ctx()).expect("a flat normal");
    assert_ne!(white.image, normal.image);
    drop((white, normal));
    up.finish();
}

#[test]
fn lookup_tables_check_their_size_and_format_on_gpu() {
    let Some(up) = Uploads::new() else {
        return;
    };
    let ctx = up.ctx();
    let error = upload_color_lut(&ctx, 2, &[0; 31]).err().expect("short");
    assert_eq!(
        error.to_string(),
        "color LUT data too short for size 2: 31 bytes, need 32"
    );
    let error = upload_float_lut(&ctx, 2, 4, &[0.0; 15])
        .err()
        .expect("short");
    assert_eq!(
        error.to_string(),
        "float LUT data too short for 2x2x4: 15 floats, need 16"
    );
    let error = upload_float_lut(&ctx, 2, 3, &[0.0; 12])
        .err()
        .expect("three components");
    assert_eq!(error.to_string(), "unsupported float LUT component count 3");

    let luts = [
        upload_color_lut(&ctx, 2, &[0; 32]).expect("color LUT"),
        upload_float_lut(&ctx, 2, 4, &[0.0; 16]).expect("RGBA32F LUT"),
        upload_float_lut(&ctx, 2, 2, &[0.0; 8]).expect("RG32F LUT"),
        create_fallback_color_lut(&ctx).expect("identity LUT"),
    ];
    drop(luts);
    up.finish();
}

#[test]
fn cube_uploads_check_every_mip_on_gpu() {
    let Some(up) = Uploads::new() else {
        return;
    };
    let ctx = up.ctx();
    let error = create_cube_image(&ctx, 2, &[]).err().expect("no mips");
    assert_eq!(
        error.to_string(),
        "cubemap upload: mip_bytes must not be empty"
    );
    let full = cube_mip(2);
    let short = vec![0; cube_mip(1).len() - 1];
    let error = create_cube_image(&ctx, 2, &[&full, &short])
        .err()
        .expect("short mip 1");
    assert!(error.to_string().starts_with("cubemap mip 1 too short: "));

    let error = upload_environment_map(&ctx, 1, &cube_mip(1), 2, &[])
        .err()
        .expect("no prefilter mips");
    assert_eq!(
        error.to_string(),
        "envmap upload: prefilter mip_bytes must not be empty"
    );
    let error = upload_environment_map(&ctx, 2, &cube_mip(1), 2, &[&full])
        .err()
        .expect("short irradiance");
    assert!(
        error
            .to_string()
            .starts_with("envmap irradiance: cubemap mip 0 too short")
    );

    let env = upload_environment_map(&ctx, 1, &cube_mip(1), 2, &[&full, &cube_mip(1)])
        .expect("both cubes");
    assert_eq!(env.prefilter_mip_count, 2);
    let fallback = create_fallback_cubemap(&ctx, [0.0, 0.0, 0.0, 1.0]).expect("1x1 cube");
    drop((env, fallback));
    up.finish();
}

#[test]
fn render_targets_are_created_in_their_attachment_layouts_on_gpu() {
    let Some(up) = Uploads::new() else {
        return;
    };
    let ctx = up.ctx();
    let targets = [
        create_depth_image(&ctx, 8, 8, vk::SampleCountFlags::TYPE_1).expect("depth"),
        create_msaa_color_image(
            &ctx,
            8,
            8,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::SampleCountFlags::TYPE_4,
        )
        .expect("multisampled color"),
    ];
    assert!(targets.iter().all(|t| t.view != vk::ImageView::null()));
    drop(targets);
    up.finish();
}
