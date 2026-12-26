//! A device-local buffer filled once, through a staging copy.

use ash::vk;
use concinnity_engine::render::backend::error::RenderResult;

use super::allocator::{DeviceAllocator, PooledBuffer};
use crate::vulkan::owned::VkDevice;

pub(in crate::vulkan) fn upload_static_buffer(
    alloc: &DeviceAllocator,
    device: &VkDevice,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    data: &[u8],
    usage: vk::BufferUsageFlags,
) -> RenderResult<PooledBuffer> {
    let size = data.len() as vk::DeviceSize;
    let staging = alloc.create_buffer(
        size,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    staging.write_bytes(0, data);
    let buf = alloc.create_buffer(
        size,
        usage | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    super::texture::one_shot_submit(device, command_pool, queue, |rec| {
        let region = vk::BufferCopy::default().size(size);
        rec.copy_buffer(
            staging.buffer(),
            buf.buffer(),
            std::slice::from_ref(&region),
        );
    })?;
    Ok(buf)
}
