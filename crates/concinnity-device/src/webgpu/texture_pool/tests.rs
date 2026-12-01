use super::*;
use concinnity_engine::bake::block_decode::BC7_RED_BLOCK;

// A class image `edge` square in `format`, its whole chain filled with `unit`:
// one texel for RGBA8, one block for BC7.
fn class_image(format: TextureFormat, edge: u32, unit: &[u8]) -> TextureImage {
    let texels_per_unit = if format == TextureFormat::Bc7 { 4 } else { 1 };
    TextureImage {
        format,
        mips: (0..=edge.ilog2())
            .map(|level| {
                let side = (edge >> level).max(1);
                let units = side.div_ceil(texels_per_unit).pow(2) as usize;
                TextureMip {
                    width: side,
                    height: side,
                    data: unit.repeat(units),
                }
            })
            .collect(),
    }
}

fn placeholder() -> TextureImage {
    TextureImage::rgba8(1, 1, vec![0, 0, 0, 255])
}

#[test]
fn class_textures_take_layers_and_the_rest_read_the_placeholder() {
    let bc7 = class_image(TextureFormat::Bc7, 512, &[]);
    let rgba = class_image(TextureFormat::Rgba8, 1024, &[]);
    let flat = placeholder();
    let white = class_layer([255; 4]);
    let images = [&bc7, &flat, &bc7, &rgba, &white];
    let placement = place(&images, &class_layer(PLACEHOLDER_TEXEL));
    assert_eq!(placement.slots, [(0, 0), (3, 1), (0, 1), (4, 0), (3, 0)]);
    assert_eq!(placement.owned, [true, false, true, true, true]);
    assert_eq!(placement.placeholder, Some((3, 1)));
    assert_eq!(placement.layers, [2, 0, 0, 2, 1, 0]);
}

// A world of class textures alone needs no placeholder layer.
#[test]
fn only_an_image_without_a_class_takes_the_placeholder() {
    let rgba = class_image(TextureFormat::Rgba8, 512, &[]);
    let placement = place(&[&rgba], &class_layer(PLACEHOLDER_TEXEL));
    assert_eq!(placement.placeholder, None);
    assert_eq!(placement.layers[3], 1);
}

#[test]
fn decoding_counts_only_bc7_textures_that_fill_their_layers() {
    let bc7 = class_image(TextureFormat::Bc7, 512, &[]);
    let rgba = class_image(TextureFormat::Rgba8, 512, &[]);
    // A BC7 image short of its chain is no class texture.
    let mut partial = class_image(TextureFormat::Bc7, 512, &[]);
    partial.mips.pop();
    let images = [&bc7, &rgba, &partial];
    let placement = place(&images, &class_layer(PLACEHOLDER_TEXEL));
    let chain: usize = (0..=9).map(|level| (512usize >> level).pow(2) * 4).sum();
    assert_eq!(decoded_bytes(&images, &placement.owned), chain);
}

#[test]
fn an_entry_holds_the_class_above_the_layer() {
    assert_eq!(entry(4, 7), 0x0004_0007);
    assert_eq!(entry(0, 0), 0);
}

#[test]
fn a_class_past_the_array_limit_is_refused() {
    let mut layers = [1; POOL_CLASSES];
    assert!(check_layers(&layers, 1).is_ok());
    layers[4] = 2;
    let error = check_layers(&layers, 1)
        .expect_err("past the limit")
        .to_string();
    assert!(error.contains("1024-texel"), "{error}");
}

// The pool's arrays and table, read back.
struct Readback<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
}

impl Readback<'_> {
    fn bytes(
        &self,
        encode: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
        size: u64,
    ) -> Vec<u8> {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encode(&mut encoder, &buffer);
        self.queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |result| {
            result.expect("the readback maps");
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the copy finishes");
        buffer
            .slice(..)
            .get_mapped_range()
            .expect("the readback is mapped")
            .to_vec()
    }

    // The base level of `layer` in `view`'s array, `row` bytes to a row.
    fn layer(&self, view: &wgpu::TextureView, layer: u32, row: u32, rows: u32) -> Vec<u8> {
        let texture = view.texture();
        self.level(
            view,
            layer,
            0,
            (texture.width(), texture.height()),
            (row, rows),
        )
    }

    // Level `mip` of `layer` in `view`'s array, `extent` texels copied as
    // `rows` rows of `row` bytes.
    fn level(
        &self,
        view: &wgpu::TextureView,
        layer: u32,
        mip: u32,
        extent: (u32, u32),
        (row, rows): (u32, u32),
    ) -> Vec<u8> {
        let texture = view.texture();
        self.bytes(
            |encoder, buffer| {
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: mip,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(row),
                            rows_per_image: Some(rows),
                        },
                    },
                    wgpu::Extent3d {
                        width: extent.0,
                        height: extent.1,
                        depth_or_array_layers: 1,
                    },
                );
            },
            u64::from(row * rows),
        )
    }
}

// The pool for a BC7 texture, an RGBA8 one and a placeholder, its BC7 class
// stored as `compressed` says.
fn pool_reads_back(compressed: bool) {
    let Some(gpu) = crate::webgpu::headless_or_skip() else {
        return;
    };
    if compressed
        && !gpu
            .device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    {
        eprintln!("skipped: the adapter has no BC compression");
        return;
    }
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let textures = [
        class_image(TextureFormat::Bc7, 512, &BC7_RED_BLOCK),
        class_image(TextureFormat::Rgba8, 1024, &[10, 20, 30, 255]),
        placeholder(),
    ];
    // A device with BC compression builds the compressed pool on its own.
    let pool = if compressed {
        TexturePool::new(&gpu.device, &gpu.queue, &textures)
    } else {
        TexturePool::build(&gpu.device, &gpu.queue, &textures, false)
    }
    .expect("the pool");
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "{error:?}");

    let read = Readback {
        device: &gpu.device,
        queue: &gpu.queue,
    };
    let table = read.bytes(
        |encoder, buffer| encoder.copy_buffer_to_buffer(&pool.layers, 0, buffer, 0, 20),
        20,
    );
    let entries: &[u32] = bytemuck::cast_slice(&table);
    // The flat normal and white fallbacks are layers 0 and 1 of class 3, the
    // placeholder the next.
    assert_eq!(
        entries,
        [
            entry(0, 0),
            entry(4, 0),
            entry(3, 2),
            entry(3, 0),
            entry(3, 1)
        ]
    );

    let bc7 = if compressed {
        read.layer(&pool.classes[0], 0, 128 * 16, 128)
    } else {
        read.layer(&pool.classes[0], 0, 512 * 4, 512)
    };
    if compressed {
        assert!(
            bc7.as_chunks::<16>()
                .0
                .iter()
                .all(|block| *block == BC7_RED_BLOCK)
        );
    } else {
        assert!(
            bc7.as_chunks::<4>()
                .0
                .iter()
                .all(|t| *t == [255, 1, 1, 255])
        );
    }
    let rgba = read.layer(&pool.classes[4], 0, 1024 * 4, 1024);
    assert!(
        rgba.as_chunks::<4>()
            .0
            .iter()
            .all(|t| *t == [10, 20, 30, 255])
    );
    let white = read.layer(&pool.classes[3], 1, 512 * 4, 512);
    assert!(white.iter().all(|&b| b == 255));
    let black = read.layer(&pool.classes[3], 2, 512 * 4, 512);
    assert!(
        black
            .as_chunks::<4>()
            .0
            .iter()
            .all(|t| *t == PLACEHOLDER_TEXEL)
    );
    // The 1x1 level, stored as one whole block where it stays compressed.
    let last = if compressed {
        read.level(&pool.classes[0], 0, 9, (4, 4), (256, 1))
    } else {
        read.level(&pool.classes[0], 0, 9, (1, 1), (256, 1))
    };
    if compressed {
        assert_eq!(last[..16], BC7_RED_BLOCK);
    } else {
        assert_eq!(last[..4], [255, 1, 1, 255]);
    }
}

#[test]
fn a_pool_keeps_bc7_compressed_where_the_device_takes_it() {
    pool_reads_back(true);
}

#[test]
fn a_pool_decodes_bc7_where_the_device_does_not_take_it() {
    pool_reads_back(false);
}
