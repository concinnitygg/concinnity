//! Textures the frame samples, uploaded once, and the sampler they share.

/// An RGBA8 texture of `extent` texels, filled from `texels`, row by row and
/// then layer by layer, as `dimension` lays them out.
pub(super) fn rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    dimension: wgpu::TextureDimension,
    extent: wgpu::Extent3d,
    texels: &[u8],
) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        texture.as_image_copy(),
        texels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * extent.width),
            rows_per_image: Some(extent.height),
        },
        extent,
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

/// Whether `bytes` of texels fill a `width` by `height` RGBA8 image, one that
/// has texels at all and no side past `max_side`. Texels past the image go
/// unread, as on the native backends.
pub(super) fn holds_rgba8(width: u32, height: u32, bytes: usize, max_side: u32) -> bool {
    (1..=max_side).contains(&width)
        && (1..=max_side).contains(&height)
        && u64::from(width) * u64::from(height) * 4 <= bytes as u64
}

/// A clamped, linearly filtered sampler.
pub(super) fn linear_sampler(device: &wgpu::Device, label: &str) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_texels_that_fill_the_image_hold_it() {
        assert!(holds_rgba8(2, 3, 24, 8192));
        assert!(holds_rgba8(2, 3, 28, 8192));
        assert!(!holds_rgba8(2, 3, 23, 8192));
        assert!(!holds_rgba8(0, 3, 0, 8192));
        assert!(!holds_rgba8(9000, 1, 36_000, 8192));
    }
}
