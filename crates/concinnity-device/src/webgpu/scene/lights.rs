//! The per-light tables the main pass indexes: the local lights, the area
//! lights' extents and the shadowed spots' projections, sized once for the
//! capacity init asks for and rewritten in place when the lights change, and
//! the area lights' lookup tables, stored as half floats since a browser filters no 32-bit
//! float texture without a feature.

use concinnity_core::math::{f16_bits, saturating_u32};
use concinnity_engine::gfx::render_types::{AreaLightData, GpuLight, SpotShadowData};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::light::capacity::LightCapacity;
use concinnity_engine::render::light::lights::LightData;
use concinnity_engine::render::light::ltc::{LTC_LUT_SIZE, magnitude_texels, matrix_texels};

/// The light tables and the area lights' lookup tables.
pub(super) struct LightTables {
    pub(super) local: wgpu::Buffer,
    pub(super) area: wgpu::Buffer,
    pub(super) spot: wgpu::Buffer,
    pub(super) ltc_matrix: wgpu::TextureView,
    pub(super) ltc_magnitude: wgpu::TextureView,
    capacity: LightCapacity,
}

/// The world's lights, as a scene starts with them.
pub(super) struct Lights<'a> {
    pub(super) local: &'a [GpuLight],
    pub(super) area: &'a [AreaLightData],
    pub(super) spot: &'a [SpotShadowData],
}

impl LightTables {
    /// The tables for `lights` with room for `capacity`, uploaded through
    /// `queue`.
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lights: &Lights<'_>,
        capacity: LightCapacity,
    ) -> Self {
        Self {
            local: table(device, queue, "local lights", lights.local, capacity.local),
            area: table(device, queue, "area lights", lights.area, capacity.area),
            spot: table(
                device,
                queue,
                "spot shadows",
                lights.spot,
                capacity.spot_slices,
            ),
            ltc_matrix: lookup_table(
                device,
                queue,
                wgpu::TextureFormat::Rgba16Float,
                matrix_texels(),
            ),
            ltc_magnitude: lookup_table(
                device,
                queue,
                wgpu::TextureFormat::Rg16Float,
                magnitude_texels(),
            ),
            capacity,
        }
    }

    /// Rewrite the tables in place from `data`.
    ///
    /// # Errors
    ///
    /// Returns an error, writing nothing, if they have no room for `data`.
    pub(super) fn rewrite(&self, queue: &wgpu::Queue, data: &LightData) -> RenderResult<()> {
        if !self.capacity.holds(data) {
            return Err(RenderError::Other(format!(
                "WebGPU: the light tables have room for {:?}, not {:?}",
                self.capacity,
                LightCapacity::of(data)
            )));
        }
        queue.write_buffer(&self.local, 0, bytemuck::cast_slice(&data.lights));
        queue.write_buffer(&self.area, 0, bytemuck::cast_slice(&data.area_lights));
        queue.write_buffer(&self.spot, 0, bytemuck::cast_slice(&data.spot_shadows));
        Ok(())
    }
}

// A storage table holding `records` with room for `capacity`, and for one at
// least, since WebGPU binds no empty buffer; a buffer starts zeroed.
fn table<T: bytemuck::NoUninit>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    records: &[T],
    capacity: usize,
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (capacity.max(records.len()).max(1) * size_of::<T>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | super::READ_BACK,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(records));
    buffer
}

// A square lookup table of `LTC_LUT_SIZE` texels a side in `format`, from its
// 32-bit float `texels`.
fn lookup_table(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    format: wgpu::TextureFormat,
    texels: &[f32],
) -> wgpu::TextureView {
    let side = saturating_u32(LTC_LUT_SIZE);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("area light lookup"),
        size: wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let halves = half_floats(texels);
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&halves),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: format.block_copy_size(None).map(|texel| texel * side),
            rows_per_image: Some(side),
        },
        texture.size(),
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

// `values` as half floats.
fn half_floats(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&value| f16_bits(value)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // The tables hold four and two channels a texel, which their formats take.
    #[test]
    fn the_lookup_tables_fill_their_formats() {
        let texels = LTC_LUT_SIZE * LTC_LUT_SIZE;
        assert_eq!(matrix_texels().len(), texels * 4);
        assert_eq!(magnitude_texels().len(), texels * 2);
        assert_eq!(half_floats(&[1.0, -2.0]), [0x3C00, 0xC000]);
    }

    // A rewrite replaces the records in place with as many as there is room
    // for, refusing more of any kind; an empty table still binds one record.
    #[test]
    fn a_rewrite_replaces_the_records_on_gpu() {
        let Some(gpu) = crate::webgpu::headless_or_skip() else {
            return;
        };
        let light = |intensity| GpuLight {
            intensity,
            ..GpuLight::ZERO
        };
        let tables = LightTables::new(
            &gpu.device,
            &gpu.queue,
            &Lights {
                local: &[light(1.0)],
                area: &[AreaLightData::ZERO; 2],
                spot: &[SpotShadowData::ZERO],
            },
            LightCapacity {
                local: 2,
                area: 2,
                spot_slices: 1,
            },
        );
        let empty = table::<AreaLightData>(&gpu.device, &gpu.queue, "empty", &[], 0);
        assert_eq!(empty.size(), size_of::<AreaLightData>() as u64);
        let moved = |lights| LightData {
            lights,
            spot_shadows: vec![SpotShadowData::ZERO],
            area_lights: vec![AreaLightData::ZERO; 2],
        };
        assert!(
            tables
                .rewrite(&gpu.queue, &moved(vec![light(3.0); 3]))
                .is_err()
        );
        let more_areas = LightData {
            area_lights: vec![AreaLightData::ZERO; 3],
            ..moved(vec![light(3.0)])
        };
        assert!(tables.rewrite(&gpu.queue, &more_areas).is_err());
        let more_spots = LightData {
            spot_shadows: vec![SpotShadowData::ZERO; 2],
            ..moved(vec![light(3.0)])
        };
        assert!(tables.rewrite(&gpu.queue, &more_spots).is_err());
        let added = [light(2.0), light(4.0)];
        tables
            .rewrite(&gpu.queue, &moved(added.to_vec()))
            .expect("there is room");
        let size = size_of_val(&added) as u64;
        let encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let bytes = crate::webgpu::read_back(
            &gpu,
            encoder,
            |encoder, readback| encoder.copy_buffer_to_buffer(&tables.local, 0, readback, 0, size),
            size,
        );
        assert_eq!(bytes, bytemuck::cast_slice::<_, u8>(&added));
    }
}
