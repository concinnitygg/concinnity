use super::*;
use concinnity_engine::bake::texture_class::class_of;

// A smooth RGBA8 image `width` x `height`, alpha varying too.
fn gradient(width: u32, height: u32) -> TextureImage {
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            pixels.extend([
                u8::saturating_from(x * 255 / width.max(1)),
                u8::saturating_from(y * 255 / height.max(1)),
                128,
                u8::saturating_from((x + y) * 255 / (width + height)),
            ]);
        }
    }
    TextureImage::rgba8(width, height, pixels)
}

// Mean absolute difference per channel between two RGBA8 images.
fn mean_error(a: &[u8], b: &[u8]) -> f64 {
    let total: u64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| u64::from(x.abs_diff(*y)))
        .sum();
    total as f64 / a.len() as f64
}

#[test]
fn a_lossless_texture_is_square_at_its_class_with_every_level() {
    let shaped = shape(&gradient(300, 200), TextureCompression::Lossless, 0).expect("shape");
    assert_eq!(shaped.format, TextureFormat::Rgba8);
    assert_eq!((shaped.mips[0].width, shaped.mips[0].height), (512, 512));
    assert_eq!(shaped.mips.len(), 10, "512 down to 1");
    assert!(class_of(&shaped).is_some());
}

// BC7 stays close to the uncompressed class texture, level for level.
#[test]
fn a_compressed_texture_is_bc7_close_to_the_lossless_one() {
    let source = gradient(256, 256);
    let lossless = shape(&source, TextureCompression::Lossless, 0).expect("lossless");
    let compressed = shape(&source, TextureCompression::Compressed, 0).expect("compressed");
    assert_eq!(compressed.format, TextureFormat::Bc7);
    assert_eq!(compressed.mips.len(), lossless.mips.len());
    assert!(class_of(&compressed).is_some());
    assert_ne!(
        class_of(&compressed),
        class_of(&lossless),
        "two encodings, two classes"
    );
    let last = compressed.mips.last().expect("a chain");
    assert_eq!(
        (last.width, last.height, last.data.len()),
        (1, 1, 16),
        "one block"
    );
    let decoded = block_decode::texels(TextureFormat::Bc7, &compressed.mips[0]).expect("decode");
    let error = mean_error(&decoded, &lossless.mips[0].data);
    assert!(error < 2.0, "mean error {error}");
}

#[test]
fn a_size_cap_picks_a_smaller_class() {
    let shaped = shape(&gradient(1500, 1500), TextureCompression::Lossless, 1100).expect("shape");
    assert_eq!(shaped.mips[0].width, 1024, "the class at or below the cap");
    let shaped = shape(&gradient(1500, 1500), TextureCompression::Lossless, 0).expect("shape");
    assert_eq!(shaped.mips[0].width, CLASS_EDGES[2]);
}

// Resampling keeps a flat color exact, whether it shrinks or stretches.
#[test]
fn a_flat_color_survives_resampling() {
    let flat: Vec<u8> = [10u8, 200, 30, 255].repeat(7 * 5);
    for edge in [2, 4, 16] {
        let out = resample(&flat, (7, 5), edge);
        assert!(
            out.as_chunks::<4>()
                .0
                .iter()
                .all(|t| *t == [10, 200, 30, 255]),
            "{edge}"
        );
    }
}

// An image shorter than its size says, compressed or not, is refused before
// anything reads it.
#[test]
fn a_short_image_is_refused() {
    for (format, data) in [
        (TextureFormat::Bc7, vec![0; 16]),
        (TextureFormat::Rgba8, vec![0; 12]),
    ] {
        let short = TextureImage {
            format,
            srgb: false,
            mips: vec![TextureMip {
                width: 8,
                height: 8,
                data,
            }],
        };
        assert!(
            shape(&short, TextureCompression::Lossless, 0).is_err(),
            "{format:?}"
        );
    }
}

#[test]
fn an_image_with_no_texels_is_refused() {
    for (width, height) in [(0, 4), (4, 0)] {
        let empty = TextureImage::rgba8(width, height, Vec::new());
        assert!(shape(&empty, TextureCompression::Lossless, 0).is_err());
    }
}

// A stretch keeps a gradient's order inside, and the texels at either edge
// blend with the opposite one, since a texture tiles.
#[test]
fn a_stretch_keeps_the_gradient_and_wraps_at_the_edges() {
    let source = gradient(300, 100);
    let out = resample(&source.mips[0].data, (300, 100), 512);
    let row: Vec<u8> = out[..512 * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|t| t[0])
        .collect();
    assert!(row[1..500].windows(2).all(|w| w[0] <= w[1]), "{row:?}");
    assert!(row[0] > row[1], "the first texel wraps toward the last");
    assert!(row[511] < row[505], "the last texel wraps toward the first");
}

// A stored chain gives up its base where a smaller level still holds what the
// class shows along each axis.
#[test]
fn the_source_level_is_the_smallest_that_holds_the_class() {
    let level = |width, height| TextureMip {
        width,
        height,
        data: Vec::new(),
    };
    let chain = |sizes: &[(u32, u32)]| TextureImage {
        format: TextureFormat::Bc7,
        srgb: false,
        mips: sizes.iter().map(|&(w, h)| level(w, h)).collect(),
    };
    let square = chain(&[(4096, 4096), (2048, 2048), (1024, 1024), (512, 512)]);
    assert_eq!(source_level(&square, 1024).width, 1024);
    assert_eq!(source_level(&square, 2048).width, 2048);
    // The short axis is below the edge at every level, so only the base keeps it.
    let wide = chain(&[(4096, 256), (2048, 128)]);
    assert_eq!(source_level(&wide, 2048).width, 4096);
}

#[test]
fn halving_averages_pairs_along_one_axis() {
    // Two by two: red and blue on the top row, black and white below.
    let pixels = [
        [255, 0, 0, 255],
        [0, 0, 255, 255],
        [0, 0, 0, 255],
        [255, 255, 255, 255],
    ]
    .concat();
    // 255 + 0 ties between 127 and 128 and rounds to the even one.
    assert_eq!(
        halve(&pixels, (2, 2), Axis::Across),
        [[128, 0, 128, 255], [128, 128, 128, 255]].concat()
    );
    assert_eq!(
        halve(&pixels, (2, 2), Axis::Down),
        [[128, 0, 0, 255], [128, 128, 255, 255]].concat()
    );
    // 1 + 2 ties between 1 and 2 and rounds to 2; 3 + 4 rounds to 4.
    assert_eq!(
        halve(&[1, 3, 0, 0, 2, 4, 0, 0], (2, 1), Axis::Across),
        [2, 4, 0, 0]
    );
}

// An odd width drops its last texel.
#[test]
fn halving_an_odd_axis_drops_its_last_texel() {
    let pixels = [[10u8, 0, 0, 0], [20, 0, 0, 0], [99, 99, 99, 99]].concat();
    assert_eq!(halve(&pixels, (3, 1), Axis::Across), [15, 0, 0, 0]);
    let column = [[10u8, 0, 0, 0], [30, 0, 0, 0], [99, 99, 99, 99]].concat();
    assert_eq!(halve(&column, (1, 3), Axis::Down), [20, 0, 0, 0]);
}

// A block-compressed chain decodes its smaller level when that level holds
// the class, and the class shows that level's color.
#[test]
fn a_chain_shapes_from_a_smaller_level() {
    // One color per level: the base decodes red, the 1024 level green.
    let level = |edge: u32, color: u16| {
        let [lo, hi] = color.to_le_bytes();
        let blocks = (edge / 4) as usize * (edge / 4) as usize;
        TextureMip {
            width: edge,
            height: edge,
            data: [lo, hi, 0, 0, 0, 0, 0, 0].repeat(blocks),
        }
    };
    let chain = TextureImage {
        format: TextureFormat::Bc1,
        srgb: false,
        mips: vec![level(2048, 0xF800), level(1024, 0x07E0)],
    };
    let shaped = shape(&chain, TextureCompression::Lossless, 1024).expect("shape");
    assert_eq!(shaped.mips[0].width, 1024);
    assert!(
        shaped.mips[0]
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .all(|t| *t == [0, 255, 0, 255])
    );
}

// A source past twice the class edge is halved first and still lands at the
// class with its color.
#[test]
fn a_large_source_shrinks_to_its_class() {
    let flat = TextureImage::rgba8(4096, 64, [40u8, 80, 120, 255].repeat(4096 * 64));
    let shaped = shape(&flat, TextureCompression::Lossless, 1024).expect("shape");
    assert_eq!(shaped.mips[0].width, 1024);
    assert!(
        shaped.mips[0]
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .all(|t| *t == [40, 80, 120, 255])
    );
}

#[test]
fn the_shape_key_names_the_classes_and_the_effort() {
    let key = shape_key();
    assert!(
        key.contains("[512, 1024, 2048]") && key.contains("Balanced"),
        "{key}"
    );
}
