//! Block-compressed texture levels decoded to tightly packed RGBA8, row-major,
//! top row first: BC1 (DXT1), BC3 (DXT5), BC5 (ATI2, two-channel) and BC7.
//!
//! BC5 holds only red and green. It is used for tangent-space normal maps, so
//! the blue channel is reconstructed as the unit-length Z and written back in
//! [0, 1] encoding, matching the RGB normal maps the shader already reads.

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use concinnity_core::math::{SaturatingFrom, round, sqrt};

use crate::bake::texture::{TextureFormat, TextureMip};
use crate::codec::checked_product;

// Decodes one 4x4 block into RGBA8 texels at a row pitch in bytes.
type DecodeBlock = fn(&[u8], &mut [u8], usize);

/// Decode a block-compressed level `width` x `height` to RGBA8, selecting the
/// decoder from the format tag.
///
/// # Errors
///
/// Returns an error if `format` is RGBA8, or `blocks` is shorter than the
/// level's size says.
pub fn decode(
    format: TextureFormat,
    blocks: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let (decode_block, block_bytes): (DecodeBlock, usize) = match format {
        TextureFormat::Bc1 => (bcdec_rs::bc1, 8),
        TextureFormat::Bc3 => (bcdec_rs::bc3, 16),
        TextureFormat::Bc5 => (decode_bc5_block, 16),
        TextureFormat::Bc7 => (bcdec_rs::bc7, 16),
        TextureFormat::Rgba8 => return Err("RGBA8 is not block compressed".to_string()),
    };
    let (width, height) = (width as usize, height as usize);
    let (blocks_x, blocks_y) = (width.div_ceil(4), height.div_ceil(4));
    let needed = checked_product("block-compressed data", &[blocks_x, blocks_y, block_bytes])?;
    if blocks.len() < needed {
        return Err(format!(
            "block-compressed data too short: have {}, need {needed} for {width}x{height}",
            blocks.len()
        ));
    }
    let mut out = vec![0u8; checked_product("block-compressed output", &[width, height, 4])?];
    let mut texels = [0u8; 4 * 4 * 4];
    for (index, block) in blocks
        .chunks_exact(block_bytes)
        .take(blocks_x * blocks_y)
        .enumerate()
    {
        decode_block(block, &mut texels, 4 * 4);
        let (x, y) = (index % blocks_x * 4, index / blocks_x * 4);
        let columns = (width - x).min(4) * 4;
        for (row, line) in texels
            .as_chunks::<16>()
            .0
            .iter()
            .take(height - y)
            .enumerate()
        {
            let at = ((y + row) * width + x) * 4;
            out[at..at + columns].copy_from_slice(&line[..columns]);
        }
    }
    Ok(out)
}

/// The RGBA8 texels of `level`, which holds `format`: borrowed where it is
/// already RGBA8, decoded otherwise.
///
/// # Errors
///
/// Returns an error if a block-compressed level is shorter than its size says.
pub fn texels(format: TextureFormat, level: &TextureMip) -> Result<Cow<'_, [u8]>, String> {
    match format {
        TextureFormat::Rgba8 => Ok(Cow::Borrowed(&level.data)),
        _ => decode(format, &level.data, level.width, level.height).map(Cow::Owned),
    }
}

// A BC5 block as RGBA8, blue the normal's reconstructed Z and alpha opaque.
fn decode_bc5_block(block: &[u8], out: &mut [u8], pitch: usize) {
    let mut rg = [0u8; 4 * 4 * 2];
    bcdec_rs::bc5(block, &mut rg, 4 * 2, false);
    for y in 0..4 {
        for x in 0..4 {
            let [r, g] = [rg[(y * 4 + x) * 2], rg[(y * 4 + x) * 2 + 1]];
            let nx = f32::from(r) / 255.0 * 2.0 - 1.0;
            let ny = f32::from(g) / 255.0 * 2.0 - 1.0;
            let nz = sqrt((1.0 - nx * nx - ny * ny).max(0.0));
            let blue = u8::saturating_from(round((nz * 0.5 + 0.5) * 255.0));
            out[y * pitch + x * 4..][..4].copy_from_slice(&[r, g, blue, u8::MAX]);
        }
    }
}

/// A BC7 block whose every texel decodes to (255, 1, 1, 255): mode 6, then
/// each RGBA endpoint channel in 7 bits and a p-bit per endpoint, red and alpha
/// 127 with both p-bits set, every index 0.
#[cfg(any(test, feature = "test-support"))]
pub const BC7_RED_BLOCK: [u8; 16] =
    (0x40u128 | 0x7F << 7 | 0x7F << 14 | 0x7F << 49 | 0x7F << 56 | 1 << 63 | 1 << 64).to_le_bytes();

#[cfg(test)]
mod tests {
    use super::*;

    // A BC1 block of one RGB565 color, every index 0.
    fn bc1_block(color: u16) -> [u8; 8] {
        let [lo, hi] = color.to_le_bytes();
        [lo, hi, 0, 0, 0, 0, 0, 0]
    }

    // A BC1 block with c0 > c1 and all indices 0 yields a solid color0 fill.
    #[test]
    fn bc1_solid_color0() {
        let px = decode(TextureFormat::Bc1, &bc1_block(0xF800), 4, 4).unwrap();
        for chunk in px.chunks(4) {
            assert_eq!(chunk, &[255, 0, 0, 255]);
        }
    }

    // c0 <= c1 with index 3 selects the transparent-black slot (punch-through).
    #[test]
    fn bc1_punchthrough_alpha() {
        let block = [0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
        let px = decode(TextureFormat::Bc1, &block, 4, 4).unwrap();
        for chunk in px.chunks(4) {
            assert_eq!(chunk, &[0, 0, 0, 0]);
        }
    }

    // BC3 alpha endpoints with a0 > a1 and index 0 give alpha a0 everywhere.
    #[test]
    fn bc3_alpha_endpoint() {
        let mut block = [0u8; 16];
        block[0] = 200;
        block[1] = 10;
        block[8] = 0xFF;
        block[9] = 0xFF;
        let px = decode(TextureFormat::Bc3, &block, 4, 4).unwrap();
        for chunk in px.chunks(4) {
            assert_eq!(chunk, &[255, 255, 255, 200]);
        }
    }

    // BC5 with red = green = 128 (about 0 in [-1, 1]) reconstructs a full Z.
    #[test]
    fn bc5_reconstructs_flat_normal() {
        let mut block = [0u8; 16];
        block[0] = 128;
        block[1] = 128;
        block[8] = 128;
        block[9] = 128;
        let px = decode(TextureFormat::Bc5, &block, 4, 4).unwrap();
        for chunk in px.chunks(4) {
            assert_eq!(&chunk[..2], &[128, 128]);
            assert!(chunk[2] >= 253, "expected near-255 blue, got {}", chunk[2]);
            assert_eq!(chunk[3], 255);
        }
    }

    #[test]
    fn bc7_decodes() {
        let px = decode(TextureFormat::Bc7, &BC7_RED_BLOCK, 4, 4).unwrap();
        for chunk in px.chunks(4) {
            assert_eq!(chunk, &[255, 1, 1, 255]);
        }
    }

    #[test]
    fn rejects_short_buffer() {
        assert!(decode(TextureFormat::Bc1, &[0u8; 4], 4, 4).is_err());
        assert!(decode(TextureFormat::Bc7, &[0u8; 16], 8, 4).is_err());
    }

    // A level that is not a whole number of blocks keeps each block's texels in
    // place and drops the part past its edge.
    #[test]
    fn a_part_block_level_is_cropped_in_place() {
        let data: Vec<u8> = [0xF800, 0x07E0, 0x001F, 0xFFFF]
            .into_iter()
            .flat_map(bc1_block)
            .collect();
        let px = decode(TextureFormat::Bc1, &data, 6, 6).unwrap();
        assert_eq!(px.len(), 6 * 6 * 4);
        let at = |x: usize, y: usize| &px[(y * 6 + x) * 4..][..4];
        assert_eq!(at(3, 3), [255, 0, 0, 255]);
        assert_eq!(at(5, 0), [0, 255, 0, 255]);
        assert_eq!(at(0, 5), [0, 0, 255, 255]);
        assert_eq!(at(5, 5), [255, 255, 255, 255]);
    }

    #[test]
    fn rgba8_texels_are_borrowed() {
        let level = TextureMip {
            width: 1,
            height: 1,
            data: vec![1, 2, 3, 4],
        };
        assert!(matches!(
            texels(TextureFormat::Rgba8, &level),
            Ok(Cow::Borrowed(_))
        ));
        assert!(decode(TextureFormat::Rgba8, &level.data, 1, 1).is_err());
    }
}
