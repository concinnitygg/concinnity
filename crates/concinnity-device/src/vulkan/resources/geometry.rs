//! The scene `VkContext` lends to the `SceneHost` defaults, whose streamed
//! geometry is staged for the next geometry submit (see `geometry_upload`), so no
//! write waits on the GPU. Also the blocking `write_geometry_region` helper, which
//! copies into a buffer through its own one-shot submit, for the init and
//! rebuild paths that write fresh buffers.

use ash::vk;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::backend::{GeometryEdit, SceneHost};
use concinnity_engine::render::scene_state::SceneState;

use super::super::context::VkContext;
use super::super::texture;

impl SceneHost for VkContext {
    fn scene(&self) -> Option<&SceneState> {
        Some(&self.state)
    }

    fn scene_mut(&mut self) -> Option<&mut SceneState> {
        Some(&mut self.state)
    }

    fn edit_geometry(&mut self, edit: GeometryEdit<'_>) -> Option<RenderResult<()>> {
        let mut writer = self.geometry_uploads.get_mut().writer(&self.hw.alloc);
        Some(edit(&mut self.state, &mut writer))
    }
}

impl VkContext {
    // Copy `data` into a region of a device-local geometry buffer through staging.
    // The caller must `wait_idle` first.
    pub(in crate::vulkan) fn write_geometry_region(
        &self,
        dest: vk::Buffer,
        offset: u64,
        data: &[u8],
    ) -> RenderResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let size = data.len() as u64;
        let staging = self.hw.alloc.create_buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        staging.write_bytes(0, data);
        texture::one_shot_submit(
            &self.hw.device,
            self.commands.command_pool,
            self.hw.graphics_queue,
            |rec| {
                let copy = vk::BufferCopy::default().dst_offset(offset).size(size);
                rec.copy_buffer(staging.buffer(), dest, std::slice::from_ref(&copy));
            },
        )?;
        // The one-shot idled the queue; drop the staging buffer and retire it
        // immediately so a per-region upload loop reuses one staging range.
        drop(staging);
        self.hw.alloc.reclaim_idle();
        Ok(())
    }
}
