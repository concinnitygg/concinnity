//! The system's default Metal device for GPU-gated unit tests, held under the
//! process's GPU lease, and the textures they read. Each test skips when the
//! machine has no Metal device.

use std::ptr::NonNull;

use concinnity_testing::OnGpu;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLDevice, MTLOrigin, MTLPixelFormat, MTLRegion, MTLSize, MTLStorageMode, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage,
};

pub(in crate::metal) type TestDevice = OnGpu<Retained<ProtocolObject<dyn MTLDevice>>>;

pub(in crate::metal) fn test_device() -> Option<TestDevice> {
    let lease = concinnity_testing::gpu_lease();
    objc2_metal::MTLCreateSystemDefaultDevice().map(|device| lease.hold(device))
}

// A shader-readable R32Float texture whose texel (x, y) holds `depth_at(x, y)`.
pub(in crate::metal) fn depth_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    [width, height]: [u32; 2],
    depth_at: impl Fn(u32, u32) -> f32,
) -> Retained<ProtocolObject<dyn MTLTexture>> {
    let size = MTLSize {
        width: width as usize,
        height: height as usize,
        depth: 1,
    };
    let desc = MTLTextureDescriptor::new();
    desc.setPixelFormat(MTLPixelFormat::R32Float);
    // SAFETY: the tests ask for extents within every device's limits.
    unsafe { desc.setWidth(size.width) };
    // SAFETY: as for the width.
    unsafe { desc.setHeight(size.height) };
    desc.setStorageMode(MTLStorageMode::Shared);
    desc.setUsage(MTLTextureUsage::ShaderRead);
    let texture = device.newTextureWithDescriptor(&desc).expect("texture");
    let mut texels: Vec<f32> = Vec::with_capacity(size.width * size.height);
    for y in 0..height {
        texels.extend((0..width).map(|x| depth_at(x, y)));
    }
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size,
    };
    // SAFETY: `region` covers the whole single-level texture, and `texels` holds one f32 per
    // texel at a row stride of `width` floats for the call.
    unsafe {
        texture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
            region,
            0,
            NonNull::from(texels.as_slice()).cast(),
            size.width * size_of::<f32>(),
        );
    }
    texture
}
