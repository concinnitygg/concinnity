//! The shadowed spot lights' projections: a shadow block per slice of the spot
//! map, holding that spot's matrix as its one projection, and the frustum each
//! slice culls its casters against. Built from the world's spots and rewritten
//! in place when they move.

use concinnity_engine::gfx::frustum::Frustum;
use concinnity_engine::gfx::render_types::{ShadowUniforms, SpotShadowData};
use concinnity_engine::render::shadow::{csm, spot};

use super::shadow_pass::uniform_stride;

/// The spot slices' shadow blocks and frusta.
pub(super) struct SpotProjections {
    uniforms: wgpu::Buffer,
    stride: u64,
    frusta: Vec<Frustum>,
}

impl SpotProjections {
    /// The projections of `spots`, a slice each, written through `queue`.
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        spots: &[SpotShadowData],
    ) -> Self {
        let stride = uniform_stride(
            size_of::<ShadowUniforms>(),
            device.limits().min_uniform_buffer_offset_alignment,
        );
        let mut projections = Self {
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spot shadow blocks"),
                size: stride * spots.len() as u64,
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST
                    | super::READ_BACK,
                mapped_at_creation: false,
            }),
            stride,
            frusta: spots.iter().map(spot::slice_frustum).collect(),
        };
        projections.rewrite(queue, spots);
        projections
    }

    /// The slices.
    pub(super) fn len(&self) -> usize {
        self.frusta.len()
    }

    /// The shadow blocks, and the bytes between them.
    pub(super) fn blocks(&self) -> (&wgpu::Buffer, u64) {
        (&self.uniforms, self.stride)
    }

    /// The frustum slice `slice` culls against.
    pub(super) fn frustum(&self, slice: usize) -> Option<Frustum> {
        self.frusta.get(slice).copied()
    }

    /// Rewrite each slice's block and frustum from `spots`, which holds the
    /// same spots in the same order.
    pub(super) fn rewrite(&mut self, queue: &wgpu::Queue, spots: &[SpotShadowData]) {
        for ((slice, frustum), data) in (0u64..).zip(&mut self.frusta).zip(spots) {
            queue.write_buffer(
                &self.uniforms,
                slice * self.stride,
                bytemuck::bytes_of(&slice_uniforms(data)),
            );
            *frustum = spot::slice_frustum(data);
        }
    }
}

// A slice's shadow block: the spot's matrix as its only projection.
fn slice_uniforms(data: &SpotShadowData) -> ShadowUniforms {
    let mut uniforms = csm::empty_shadow_uniforms();
    uniforms.light_vps[0] = data.light_vp;
    uniforms.active_cascades = 1;
    uniforms
}

#[cfg(test)]
mod tests {
    use super::*;

    // A slice draws through its spot's matrix alone.
    #[test]
    fn a_slice_block_holds_its_spot_alone() {
        let mut data = SpotShadowData::ZERO;
        data.light_vp[3][0] = 7.0;
        let uniforms = slice_uniforms(&data);
        assert_eq!(uniforms.light_vps[0], data.light_vp);
        assert_eq!(uniforms.active_cascades, 1);
    }

    // A rewrite moves each slice's block and frustum.
    #[test]
    fn a_rewrite_moves_each_slice_on_gpu() {
        let Some(gpu) = crate::webgpu::headless_or_skip() else {
            return;
        };
        let slices = 3;
        let spots = vec![SpotShadowData::ZERO; slices];
        let mut projections = SpotProjections::new(&gpu.device, &gpu.queue, &spots);
        assert_eq!(projections.len(), slices);
        let before = projections.frustum(0).map(|f| f.packed_planes());
        let mut moved = SpotShadowData::ZERO;
        moved.light_vp[3][0] = 3.0;
        projections.rewrite(&gpu.queue, &vec![moved; slices]);
        assert_eq!(projections.len(), slices);
        assert_ne!(projections.frustum(0).map(|f| f.packed_planes()), before);
        assert!(projections.frustum(slices).is_none());
        let (buffer, stride) = projections.blocks();
        let size = buffer.size();
        assert_eq!(size, stride * slices as u64);
        let encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let bytes = crate::webgpu::read_back(
            &gpu,
            encoder,
            |encoder, readback| encoder.copy_buffer_to_buffer(buffer, 0, readback, 0, size),
            size,
        );
        let last = usize::try_from(stride).expect("a small stride") * (slices - 1);
        let matrix_bytes = size_of::<[[f32; 4]; 4]>();
        assert_eq!(std::mem::offset_of!(ShadowUniforms, light_vps), 0);
        for at in [0, last] {
            let vp: [[f32; 4]; 4] = bytemuck::pod_read_unaligned(&bytes[at..at + matrix_bytes]);
            assert_eq!(vp, moved.light_vp);
        }
    }
}
