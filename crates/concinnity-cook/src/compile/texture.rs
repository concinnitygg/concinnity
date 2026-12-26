//! Compiles a Texture component's args into the binary payload that
//! `GraphicsSystem` reads at runtime, and decodes file-backed texture sources
//! (PNG / JPEG / DDS / TGA / glb-embedded images) into RGBA pixels for both the
//! build pipeline and the `cn run -f` asset hot-reload path.
//!
//! Payload format: `concinnity_engine::bake::texture::serialize`. RGBA8 images
//! are stored with their full box-filtered mip chain, so the runtime uploads
//! levels without generating any.
//!
//! File-backed textures are decoded by extension: PNG and JPEG files on disk,
//! or an image embedded in a `.glb`. Procedural generators produce pixel data
//! directly and require no file I/O.
//!
//! Adding a new procedural generator
//! 1. Add a branch to the match in `compile_texture_payload()`.
//! 2. Write a private generate_* function that returns (u32, u32, `Vec<u8>`)
//!    for (width, height, RGBA pixels).
//! 3. No other files need to change.

// The pre-compiled payload `deserialize` / `serialize` and the resolution-cap
// `downscale_rgba` stay in concinnity-engine (no image-decode deps); the file ->
// pixels decoders below live here in the build crate alongside the png / jpeg /
// gltf crates.
use super::surface;
use crate::compile::CompileError;
use concinnity_core::math::SaturatingFrom;
use concinnity_core::math::noise::{lattice_hash, lattice_value, lcg_hash};
use concinnity_engine::bake::block_decode;
use concinnity_engine::bake::texture::{
    TextureFormat, TextureImage, TextureMip, downscale_rgba, serialize,
};
use concinnity_engine::components::Texture;
use concinnity_host::store::source::Root;
use serde::Deserialize;
use std::path::Path;

// Validate the texture generator name in args without generating pixel data.
pub(crate) fn validate_texture_generator(args: &serde_json::Value) -> Result<(), String> {
    let generator = args.get("generator").and_then(|v| v.as_str()).unwrap_or("");
    match generator {
        "checker" | "brick" | "concrete" | "grass" | "sky" | "wood" | "tile" | "metal"
        | "terrain" | "stone" | "plaster" | "puff" | "" => Ok(()),
        other => Err(format!("unknown texture generator '{other}'")),
    }
}

// Compile a Texture component's JSON args into the tagged texture payload,
// with the mip chain an RGBA8 image minifies through, or for a target that
// takes textures in size classes (`classes`), reshaped to its class.
pub(crate) fn compile_texture_payload(
    args: &serde_json::Value,
    root: Option<&Root>,
    classes: bool,
) -> Result<Vec<u8>, CompileError> {
    let tex = texture_args(args)?;
    let image = if classes {
        let source = texture_image(&tex, root, 0)?;
        super::texture_class::shape(&source, tex.compression, tex.max_size)?
    } else {
        texture_image(&tex, root, tex.max_size)?.with_mip_chain()
    };
    Ok(serialize(&image.with_srgb(tex.srgb)))
}

// A Texture's args decoded to RGBA8 pixels: (width, height, pixels). For the
// assets that read a texture's texels at build time rather than sampling it on
// the GPU, which take an RGBA8 source only.
pub(crate) fn texture_rgba8(
    args: &serde_json::Value,
    root: Option<&Root>,
) -> Result<(u32, u32, Vec<u8>), CompileError> {
    let tex = texture_args(args)?;
    texture_image(&tex, root, tex.max_size)?
        .into_rgba8()
        .map_err(CompileError::from)
}

/// The mean of `image`'s RGB channels in [0, 1] as the GPU samples them, read
/// from its smallest level, which is decoded first where it is block
/// compressed.
pub(crate) fn mean_rgb(image: &TextureImage) -> Option<[f32; 3]> {
    let texels = block_decode::texels(image.format, image.mips.last()?).ok()?;
    let (texels, _) = texels.as_chunks::<4>();
    if texels.is_empty() {
        return None;
    }
    let sum = texels.iter().fold([0.0_f32; 3], |acc, t| {
        core::array::from_fn(|c| acc[c] + channel(t[c], image.srgb))
    });
    Some(sum.map(|c| c / texels.len() as f32))
}

/// An 8-bit color channel in [0, 1], decoded to linear where it is `srgb`.
pub(crate) fn channel(value: u8, srgb: bool) -> f32 {
    let value = f32::from(value) / 255.0;
    if srgb {
        crate::codec::srgb::srgb_to_linear(value)
    } else {
        value
    }
}

// A Texture's args.
fn texture_args(args: &serde_json::Value) -> Result<Texture, CompileError> {
    Deserialize::deserialize(args)
        .map_err(|e| CompileError::Invalid(format!("Texture: invalid args: {e}")))
}

// The image a Texture describes, before it is tagged into a payload, a file's
// longest edge capped at `max_size` where it is not 0.
fn texture_image(
    tex: &Texture,
    root: Option<&Root>,
    max_size: u32,
) -> Result<TextureImage, CompileError> {
    if let Some(sand) = &tex.sand {
        return Ok(rgba8_image(surface::sand_texture(
            sand,
            tex.surface_map,
            tex.resolution,
        )));
    }
    if let Some(dirt) = &tex.dirt {
        return Ok(rgba8_image(surface::dirt_texture(
            dirt,
            tex.surface_map,
            tex.resolution,
        )));
    }
    if let Some(look) = &tex.surface {
        return Ok(rgba8_image(surface::look_texture(
            look,
            tex.surface_map,
            tex.resolution,
        )));
    }
    Ok(match tex.generator.as_str() {
        "checker" => rgba8_image(generate_checker(tex.resolution)),
        "brick" => rgba8_image(generate_brick(tex.resolution)),
        "concrete" => rgba8_image(generate_concrete(tex.resolution)),
        "grass" => rgba8_image(generate_grass(tex.resolution)),
        "sky" => rgba8_image(generate_sky(tex.resolution)),
        "wood" => rgba8_image(generate_wood(tex.resolution)),
        "tile" => rgba8_image(generate_tile(tex.resolution)),
        "metal" => rgba8_image(generate_metal(tex.resolution)),
        "terrain" => rgba8_image(generate_terrain(tex.resolution)),
        "stone" => rgba8_image(generate_stone(tex.resolution)),
        "plaster" => rgba8_image(generate_plaster(tex.resolution)),
        "puff" => rgba8_image(generate_puff(tex.resolution)),
        "" => {
            if tex.source.is_empty() {
                return Err(CompileError::Invalid(
                    "file-backed Texture requires a `source` path".to_string(),
                ));
            }
            compile_image_source(&tex.source, tex.image_index, max_size, root)?
        }
        other => {
            return Err(CompileError::Invalid(format!(
                "unknown texture generator '{other}'"
            )));
        }
    })
}

fn rgba8_image((width, height, pixels): (u32, u32, Vec<u8>)) -> TextureImage {
    TextureImage::rgba8(width, height, pixels)
}

// Compile a file-backed texture source, read under `root`, into a tagged image.
// KTX2 and DDS keep their block-compressed mip chains; everything else decodes
// to RGBA8.
fn compile_image_source(
    source: &str,
    image_index: u32,
    max_size: u32,
    root: Option<&Root>,
) -> Result<TextureImage, CompileError> {
    let lower = source.to_lowercase();
    let path = CompileError::find(source, root)?;
    let image = if Path::new(&lower)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ktx2"))
    {
        let bytes = read_source(&path.to_string_lossy(), "KTX2 texture")?;
        crate::codec::ktx2::compile_ktx2(&bytes)
            .map_err(|e| CompileError::Invalid(format!("'{source}': {e}")))?
    } else if Path::new(&lower)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("dds"))
    {
        compile_dds_source(&path.to_string_lossy(), max_size)?
    } else {
        let (w, h, px) = decode_source(source, image_index, root)?;
        TextureImage::rgba8(w, h, px)
    };
    Ok(cap_image(image, max_size))
}

// DDS with a stored mip chain passes its BCn blocks through; a top-mip-only DDS
// decodes to RGBA8 so the cooked RGBA8 chain applies.
fn compile_dds_source(source: &str, max_size: u32) -> Result<TextureImage, CompileError> {
    let bytes = read_source(source, "DDS texture")?;
    let blocks = crate::codec::dds::decode_dds_blocks(&bytes)
        .map_err(|e| CompileError::Invalid(format!("'{source}': {e}")))?;
    let mips = cap_block_mips(blocks.mips, max_size);
    if mips.len() >= 2 {
        return Ok(TextureImage {
            format: blocks.format,
            srgb: false,
            mips,
        });
    }
    let (w, h, px) = crate::codec::dds::decode_dds(&bytes)
        .map_err(|e| CompileError::Invalid(format!("'{source}': {e}")))?;
    Ok(TextureImage::rgba8(w, h, px))
}

// Apply the resolution cap. RGBA8 is resampled; a block-compressed chain drops
// leading mips instead, which caps the base level without re-encoding.
fn cap_image(image: TextureImage, max_size: u32) -> TextureImage {
    if max_size == 0 {
        return image;
    }
    if image.format != TextureFormat::Rgba8 {
        return TextureImage {
            format: image.format,
            srgb: image.srgb,
            mips: cap_block_mips(image.mips, max_size),
        };
    }
    let (w, h) = (image.width(), image.height());
    if w <= max_size && h <= max_size {
        return image;
    }
    let Ok((w, h, px)) = image.into_rgba8() else {
        // Unreachable: the format guard above already ensured RGBA8.
        return TextureImage::rgba8(0, 0, Vec::new());
    };
    let (dw, dh, dpx) = downscale_rgba(w, h, px, max_size);
    TextureImage::rgba8(dw, dh, dpx)
}

// Drop leading mips until the base level fits the cap, always keeping at least
// the smallest stored level.
fn cap_block_mips(mips: Vec<TextureMip>, max_size: u32) -> Vec<TextureMip> {
    if max_size == 0 {
        return mips;
    }
    let first_fit = mips
        .iter()
        .position(|m| m.width <= max_size && m.height <= max_size)
        .unwrap_or_else(|| mips.len().saturating_sub(1));
    mips.into_iter().skip(first_fit).collect()
}

// File-backed source decode
//
// Turns a PNG / JPEG / DDS / TGA file on disk, or an image embedded in a
// `.glb`, into (width, height, RGBA8 pixels).

/// Decode a file-backed texture source into (width, height, RGBA pixels).
/// Dispatches on the lower-cased extension: an image embedded in a `.glb`, a
/// `.jpg` / `.jpeg`, a `.dds`, a `.ktx2`, a `.tga`, or a PNG (the default).
/// The single dispatch behind both the compiled payload and a re-decode of an
/// edited file, so a texture that builds also reloads. The source is read
/// under `root`.
///
/// # Errors
///
/// Returns an error if the file cannot be read or does not decode in the format
/// its extension names.
pub fn decode_source(
    source: &str,
    image_index: u32,
    root: Option<&Root>,
) -> Result<(u32, u32, Vec<u8>), CompileError> {
    let lower = source.to_lowercase();
    if Path::new(&lower)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
        || Path::new(&lower)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gltf"))
    {
        return load_gltf_image(source, image_index, root);
    }
    let path = CompileError::find(source, root)?;
    let source = &*path.to_string_lossy();
    if Path::new(&lower)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("jpg"))
        || Path::new(&lower)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("jpeg"))
    {
        load_jpg(source)
    } else if Path::new(&lower)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("dds"))
    {
        load_dds(source)
    } else if Path::new(&lower)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ktx2"))
    {
        load_ktx2(source)
    } else if Path::new(&lower)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("tga"))
    {
        load_tga(source)
    } else {
        load_png(source)
    }
}

// Decode a KTX2 to RGBA8 for the runtime asset hot-reload live preview. The
// build path keeps KTX2 block-compressed; this decodes/transcodes the base
// level so `cn run -f` can show an edited texture without a compressed upload.
fn load_ktx2(source: &str) -> Result<(u32, u32, Vec<u8>), CompileError> {
    let bytes = read_source(source, "KTX2 texture")?;
    crate::codec::ktx2::decode_ktx2_rgba8(&bytes)
        .map_err(|e| CompileError::Invalid(format!("'{source}': {e}")))
}

// Read an authored image file, naming the kind in the open error. Every
// file-backed decoder below reports a missing or unreadable source the same way.
fn read_source(source: &str, label: &str) -> Result<Vec<u8>, CompileError> {
    CompileError::read(source, &format!("failed to open {label}"))
}

// Decode a block-compressed DDS (DXT1/DXT5/ATI2) from disk into RGBA.
fn load_dds(source: &str) -> Result<(u32, u32, Vec<u8>), CompileError> {
    let bytes = read_source(source, "DDS texture")?;
    crate::codec::dds::decode_dds(&bytes)
        .map_err(|e| CompileError::Invalid(format!("'{source}': {e}")))
}

// Decode a Targa (.tga) image from disk into RGBA.
fn load_tga(source: &str) -> Result<(u32, u32, Vec<u8>), CompileError> {
    let bytes = read_source(source, "TGA texture")?;
    crate::codec::tga::decode_tga(&bytes)
        .map_err(|e| CompileError::Invalid(format!("'{source}': {e}")))
}

// Decode a PNG file from disk into (width, height, RGBA pixels).
fn load_png(source: &str) -> Result<(u32, u32, Vec<u8>), CompileError> {
    let bytes = read_source(source, "texture source")?;
    decode_png_bytes(&bytes).map_err(|e| CompileError::Invalid(format!("'{source}': {e}")))
}

// Decode a JPEG file to RGBA.
fn load_jpg(source: &str) -> Result<(u32, u32, Vec<u8>), CompileError> {
    use jpeg_decoder::PixelFormat;
    let bytes = read_source(source, "JPEG texture")?;
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(bytes));
    let raw = decoder
        .decode()
        .map_err(|e| CompileError::Invalid(format!("'{source}': failed to decode JPEG: {e}")))?;
    let info = decoder
        .info()
        .ok_or_else(|| format!("'{source}': JPEG has no info after decode"))?;
    let w = u32::from(info.width);
    let h = u32::from(info.height);
    let pixels = match info.pixel_format {
        PixelFormat::RGB24 => {
            let mut out = Vec::with_capacity(w as usize * h as usize * 4);
            for chunk in raw.as_chunks::<3>().0 {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        PixelFormat::L8 => {
            let mut out = Vec::with_capacity(w as usize * h as usize * 4);
            for &v in &raw {
                out.extend_from_slice(&[v, v, v, 255]);
            }
            out
        }
        PixelFormat::L16 => {
            // 16-bit luminance, downsample to 8-bit so the RGBA8 output
            // upload path stays unchanged. Two bytes per source pixel,
            // little-endian.
            let mut out = Vec::with_capacity(w as usize * h as usize * 4);
            for chunk in raw.as_chunks::<2>().0 {
                let v = u16::from_le_bytes([chunk[0], chunk[1]]);
                let v8 = (v >> 8) as u8;
                out.extend_from_slice(&[v8, v8, v8, 255]);
            }
            out
        }
        PixelFormat::CMYK32 => {
            // Approximate CMYK->RGB via the standard `R = (1-C)*(1-K)` etc.
            // Good enough for the rare PolyHaven asset that ships CMYK.
            let mut out = Vec::with_capacity(w as usize * h as usize * 4);
            for chunk in raw.as_chunks::<4>().0 {
                let c = f32::from(chunk[0]) / 255.0;
                let m = f32::from(chunk[1]) / 255.0;
                let y = f32::from(chunk[2]) / 255.0;
                let k = f32::from(chunk[3]) / 255.0;
                let r = u8::saturating_from((1.0 - c) * (1.0 - k) * 255.0);
                let g = u8::saturating_from((1.0 - m) * (1.0 - k) * 255.0);
                let b = u8::saturating_from((1.0 - y) * (1.0 - k) * 255.0);
                out.extend_from_slice(&[r, g, b, 255]);
            }
            out
        }
    };
    Ok((w, h, pixels))
}

// Decode an in-memory PNG byte buffer into (width, height, RGBA pixels). Used
// for both file-on-disk PNGs and PNG image buffers embedded in a .glb.
fn decode_png_bytes(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    use png::ColorType;

    // Textures are RGBA8 downstream, so a 16-bit source is narrowed here.
    // Without this its samples stay two bytes wide and the buffer this returns
    // is twice the length every caller assumes, which reads as garbage.
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("failed to read PNG info: {e}"))?;

    let mut img_data = vec![
        0u8;
        reader
            .output_buffer_size()
            .ok_or("failed to compute PNG output buffer size")?
    ];
    let info = reader
        .next_frame(&mut img_data)
        .map_err(|e| format!("failed to decode PNG frame: {e}"))?;

    let width = info.width;
    let height = info.height;
    let raw = &img_data[..info.buffer_size()];

    // normalize all color types to RGBA
    let pixels = match info.color_type {
        ColorType::Rgba => raw.to_vec(),
        ColorType::Rgb => {
            let mut out = Vec::with_capacity(width as usize * height as usize * 4);
            for chunk in raw.as_chunks::<3>().0 {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(width as usize * height as usize * 4);
            for chunk in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
            out
        }
        ColorType::Grayscale => {
            let mut out = Vec::with_capacity(width as usize * height as usize * 4);
            for &v in raw {
                out.extend_from_slice(&[v, v, v, 255]);
            }
            out
        }
        other @ ColorType::Indexed => {
            return Err(format!(
                "unsupported PNG color type {other:?}; convert to RGBA or RGB first"
            ));
        }
    };

    Ok((width, height, pixels))
}

// Decode an in-memory JPEG byte buffer into (width, height, RGBA pixels).
// JPEG has no alpha channel, so every output pixel ends up fully opaque.
fn decode_jpeg_bytes(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    use jpeg_decoder::{Decoder, PixelFormat};

    let mut decoder = Decoder::new(std::io::Cursor::new(bytes));
    let raw = decoder
        .decode()
        .map_err(|e| format!("failed to decode JPEG: {e}"))?;
    let info = decoder
        .info()
        .ok_or("JPEG decode succeeded but produced no metadata")?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);

    let pixels = match info.pixel_format {
        PixelFormat::RGB24 => {
            let mut out = Vec::with_capacity(width as usize * height as usize * 4);
            for chunk in raw.as_chunks::<3>().0 {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        PixelFormat::L8 => {
            let mut out = Vec::with_capacity(width as usize * height as usize * 4);
            for &v in &raw {
                out.extend_from_slice(&[v, v, v, 255]);
            }
            out
        }
        other => {
            return Err(format!(
                "unsupported JPEG pixel format {other:?}; use RGB or grayscale"
            ));
        }
    };
    Ok((width, height, pixels))
}

// Extract the indexed image from a `.glb` / `.gltf`. The image's bytes can
// live in a `bufferView`, in an external file beside the source, or in a data
// URI. The MIME type (or file extension) selects the decoder.
fn load_gltf_image(
    source: &str,
    image_index: u32,
    root: Option<&Root>,
) -> Result<(u32, u32, Vec<u8>), CompileError> {
    let doc = crate::import::glb::parse_glb(source, root)?;
    decode_glb_image_from_doc(&doc, source, image_index)
}

/// Pulled out of `load_glb_image` so the caller can amortize `parse_glb`
/// across every texture / mesh / skinned mesh that shares a `.glb` in a
/// single asset hot-reload pass: the worker thread keeps a
/// `HashMap<String, gltf::Gltf>` and calls this entry point per texture
/// instead of re-parsing the file 43+ times.
///
/// # Errors
///
/// Returns an error if the image cannot be read from `doc`, is not PNG or JPEG,
/// or does not decode.
pub fn decode_glb_image_from_doc(
    doc: &crate::import::gltf_source::GltfDoc,
    source: &str,
    image_index: u32,
) -> Result<(u32, u32, Vec<u8>), CompileError> {
    let (bytes, mime_type) = doc
        .image_bytes(image_index)
        .map_err(|e| CompileError::Invalid(format!("'{source}': {e}")))?;

    match mime_type.as_deref() {
        Some("image/png") | None => decode_png_bytes(&bytes)
            .map_err(|e| CompileError::Invalid(format!("'{source}': image {image_index}: {e}"))),
        Some("image/jpeg") => decode_jpeg_bytes(&bytes)
            .map_err(|e| CompileError::Invalid(format!("'{source}': image {image_index}: {e}"))),
        Some(other) => Err(CompileError::Invalid(format!(
            "'{source}': image {image_index} has unsupported MIME type '{other}'; only image/png and \
             image/jpeg are handled"
        ))),
    }
}

// 8x8 gray/white checkerboard tiled across the requested resolution.
// Cell size scales so the pattern stays visually consistent regardless of
// resolution.
fn generate_checker(resolution: u32) -> (u32, u32, Vec<u8>) {
    let size = resolution.max(8);
    let cell = (size / 8).max(1);
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let cx = x / cell;
            let cy = y / cell;
            let v: u8 = if (cx + cy).is_multiple_of(2) { 200 } else { 80 };
            pixels.extend_from_slice(&[v, v, v, 255]);
        }
    }
    (size, size, pixels)
}

// Running-bond brick pattern: warm terracotta bricks separated by light gray
// mortar lines.  Every other row is offset by half a brick width.
fn generate_brick(resolution: u32) -> (u32, u32, Vec<u8>) {
    let size = resolution.max(8);
    // brick proportions: roughly 3:1 width-to-height ratio per brick
    let brick_h = (size / 8).max(1);
    let brick_w = (size / 4).max(1);
    let mortar = (brick_h / 4).max(1);

    let brick_color = [178u8, 90, 62, 255]; // terracotta
    let mortar_color = [200u8, 195, 188, 255]; // off-white

    let mut pixels = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        let row = y / brick_h;
        let local_y = y % brick_h;
        let is_mortar_row = local_y < mortar;
        // every other row of bricks is offset by half a brick width
        let offset = if row % 2 == 1 { brick_w / 2 } else { 0 };

        for x in 0..size {
            let shifted_x = (x + size - offset) % size;
            let local_x = shifted_x % brick_w;
            let is_mortar_col = local_x < mortar;

            let color = if is_mortar_row || is_mortar_col {
                mortar_color
            } else {
                // small per-brick brightness variation for visual variety
                let brick_idx = (shifted_x / brick_w + row * 4) % 5;
                let delta = i16::saturating_from(brick_idx * 8);
                let r = u8::saturating_from(i16::from(brick_color[0]) + delta - 16);
                let g = u8::saturating_from(i16::from(brick_color[1]) + delta / 2 - 8);
                [r, g, brick_color[2], 255]
            };
            pixels.extend_from_slice(&color);
        }
    }
    (size, size, pixels)
}

// Low-frequency smooth noise approximating a bare concrete surface.
// Uses a deterministic hash so the output is identical across builds.
fn generate_concrete(resolution: u32) -> (u32, u32, Vec<u8>) {
    let size = resolution.max(8);
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let v = smooth_noise(x, y, size);
            // concrete sits in the 140-190 gray range
            let g = 140u8.saturating_add(u8::saturating_from(v >> 2)).min(190);
            pixels.extend_from_slice(&[g, g, g, 255]);
        }
    }
    (size, size, pixels)
}

// Natural grass: green blade strokes over a noisy soil base, deterministic per
// build.
fn generate_grass(resolution: u32) -> (u32, u32, Vec<u8>) {
    let size = resolution.max(64);
    let mut pixels = vec![0u8; (size * size * 4) as usize];

    // base soil layer: low-frequency noise in earthy green-brown tones
    for y in 0..size {
        for x in 0..size {
            let v = smooth_noise(x, y, size);
            // bias toward green-brown; darker than the blades to read as ground
            let r = 38u8.saturating_add(u8::saturating_from(v >> 3));
            let g = 52u8.saturating_add(u8::saturating_from(v >> 2));
            let b = 18u8.saturating_add(u8::saturating_from(v >> 4));
            let idx = ((y * size + x) * 4) as usize;
            pixels[idx] = r;
            pixels[idx + 1] = g;
            pixels[idx + 2] = b;
            pixels[idx + 3] = 255;
        }
    }

    // blade layer: one blade per cell in a grid, offset and height varied by hash
    let cell = (size / 32).max(2);
    let num_cells = size / cell;

    for cy in 0..num_cells {
        for cx in 0..num_cells {
            // hash the cell position to derive blade properties
            let h1 = lattice_hash(cx, cy);
            let h2 = lcg_hash(h1);
            let h3 = lcg_hash(h2);

            // horizontal position within the cell (0..cell range)
            let bx = cx * cell + (h1 & 0xFF) % cell;
            // blade height: 40-90% of cell height
            let blade_h = cell / 2 + (h2 & 0xFF) % (cell / 2).max(1);
            // hue variation: shift red and green channels slightly per blade
            let r_shift = (h3 & 0x0F) as i16 - 8;
            let g_shift = ((h3 >> 4) & 0x1F) as i16;

            let base_y = (cy + 1) * cell; // bottom of the blade row
            for dy in 0..blade_h {
                let y = base_y.saturating_sub(dy);
                if y >= size || bx >= size {
                    continue;
                }
                // brightness increases toward the blade tip
                let t = dy as f32 / blade_h as f32;
                let bright = (0.6 + t * 0.4).min(1.0);
                let r = u8::saturating_from((40.0 + f32::from(r_shift)) * bright);
                let g = u8::saturating_from((100.0 + f32::from(g_shift)) * bright);
                let b = u8::saturating_from(20.0 * bright);
                let idx = ((y * size + bx) * 4) as usize;
                pixels[idx] = r;
                pixels[idx + 1] = g;
                pixels[idx + 2] = b;
                pixels[idx + 3] = 255;
            }
        }
    }

    (size, size, pixels)
}

// Sky gradient, 4 pixels wide, from azure at the zenith (row 0) to pale
// blue-white at the horizon.
fn generate_sky(resolution: u32) -> (u32, u32, Vec<u8>) {
    let height = resolution.max(64);
    let width = 4u32;
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);

    // zenith color: deep azure
    let zenith = [28u8, 82u8, 185u8];
    // mid-sky color: clear cornflower blue
    let mid = [100u8, 160u8, 220u8];
    // horizon color: pale blue-white
    let horizon = [195u8, 220u8, 240u8];

    // row 0 = V = 0 = zenith (dark azure, overhead);
    // last row = V = 1 = horizon (pale blue-white, near ground).
    for row in 0..height {
        // t = 1 at zenith (row 0), 0 at horizon (last row)
        let t = 1.0 - row as f32 / (height - 1) as f32;

        let (r, g, b) = if t > 0.5 {
            // zenith -> mid-sky
            let s = (t - 0.5) * 2.0;
            (
                lerp_u8(mid[0], zenith[0], s),
                lerp_u8(mid[1], zenith[1], s),
                lerp_u8(mid[2], zenith[2], s),
            )
        } else {
            // mid-sky -> horizon
            let s = t * 2.0;
            // faint warm haze near the horizon
            let warm = u8::saturating_from((1.0 - s) * (1.0 - s) * 18.0);
            (
                lerp_u8(horizon[0], mid[0], s).saturating_add(warm / 2),
                lerp_u8(horizon[1], mid[1], s).saturating_add(warm / 4),
                lerp_u8(horizon[2], mid[2], s),
            )
        };

        for _ in 0..width {
            pixels.extend_from_slice(&[r, g, b, 255]);
        }
    }

    (width, height, pixels)
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    u8::saturating_from((f32::from(a) + (f32::from(b) - f32::from(a)) * t).round())
}

// Bilinear smooth noise: interpolates between four deterministic lattice hashes.
fn smooth_noise(x: u32, y: u32, size: u32) -> u32 {
    let scale = (size / 8).max(1);
    let gx = x / scale;
    let gy = y / scale;
    let fx = (x % scale) as f32 / scale as f32;
    let fy = (y % scale) as f32 / scale as f32;

    let g = |lx: u32, ly: u32| -> f32 { (lattice_hash(lx, ly) & 0xFF) as f32 };

    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let top = lerp(g(gx, gy), g(gx + 1, gy), fx);
    let bot = lerp(g(gx, gy + 1), g(gx + 1, gy + 1), fx);
    u32::saturating_from(lerp(top, bot, fy))
}

// Horizontal wood grain: warm brown base with alternating lighter/darker bands
// driven by a sine wave plus low-frequency noise for a natural feel.
fn generate_wood(resolution: u32) -> (u32, u32, Vec<u8>) {
    let size = resolution.max(64);
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);

    for y in 0..size {
        for x in 0..size {
            // Grain runs horizontally; band frequency scales with resolution.
            let freq = size as f32 / 32.0;
            let noise_val = smooth_noise(x, y, size) as f32 / 255.0; // [0, 1]
            let grain = ((y as f32 / size as f32 * freq + noise_val * 0.4) * std::f32::consts::TAU)
                .sin()
                * 0.5
                + 0.5;

            // Base brown range: [130, 80, 40] to [200, 140, 80]
            let r = u8::saturating_from(130.0 + grain * 70.0);
            let g = u8::saturating_from(80.0 + grain * 60.0);
            let b = u8::saturating_from(40.0 + grain * 40.0);
            pixels.extend_from_slice(&[r, g, b, 255]);
        }
    }
    (size, size, pixels)
}

// Ceramic tile: square light-gray tiles separated by narrow dark grout lines.
fn generate_tile(resolution: u32) -> (u32, u32, Vec<u8>) {
    let size = resolution.max(64);
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);

    // Tile covers ~90 % of each cell; the remaining ~10 % is grout.
    let tile_count = 4u32; // tiles per axis within the texture
    let cell = size / tile_count;
    let grout = (cell / 10).max(1);

    let tile_color = [210u8, 210, 215, 255];
    let grout_color = [100u8, 100, 105, 255];

    for y in 0..size {
        for x in 0..size {
            let cx = x % cell;
            let cy = y % cell;
            let is_grout = cx < grout || cy < grout;
            if is_grout {
                pixels.extend_from_slice(&grout_color);
            } else {
                // Slight per-tile brightness variation using the tile index as a seed.
                let tx = x / cell;
                let ty = y / cell;
                let seed = lcg_hash(tx.wrapping_mul(17).wrapping_add(ty.wrapping_mul(31)));
                let var = i32::saturating_from(seed & 0x0F) - 8; // ±8 brightness offset
                let r = u8::saturating_from(i32::from(tile_color[0]) + var);
                let g = u8::saturating_from(i32::from(tile_color[1]) + var);
                let b = u8::saturating_from(i32::from(tile_color[2]) + var);
                pixels.extend_from_slice(&[r, g, b, 255]);
            }
        }
    }
    (size, size, pixels)
}

// Brushed metal: cool gray base with horizontal brush-stroke bands plus
// a fine vertical highlight stripe to simulate directional polishing.
fn generate_metal(resolution: u32) -> (u32, u32, Vec<u8>) {
    let size = resolution.max(64);
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);

    for y in 0..size {
        // Coarse horizontal band: low-frequency noise along Y.
        let band = smooth_noise(0, y, size) as f32 / 255.0; // [0, 1]

        for x in 0..size {
            // Fine vertical highlight: a narrow specular stripe.
            let highlight_u = (x as f32 / size as f32 - 0.5).abs();
            let highlight = (1.0 - highlight_u * 6.0).clamp(0.0, 1.0) * 0.15;

            // Base: cool gray [165, 172, 178] modulated by band noise.
            let base = 165.0 + band * 30.0 + highlight * 60.0;
            let r = u8::saturating_from(base * 0.97);
            let g = u8::saturating_from(base);
            let b = u8::saturating_from(base * 1.04);
            pixels.extend_from_slice(&[r, g, b, 255]);
        }
    }
    (size, size, pixels)
}

// Natural terrain ground: soil and rock blended by two noise octaves, about one
// repeat per meter.
fn generate_terrain(resolution: u32) -> (u32, u32, Vec<u8>) {
    let size = resolution.max(64);
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);

    for y in 0..size {
        for x in 0..size {
            // Low-frequency zone: broad patches of sand/soil/rock.
            let zone = smooth_noise(x, y, size) as f32 / 255.0; // [0, 1]
            // High-frequency detail: fine grain variation.
            let detail = smooth_noise(
                x.wrapping_mul(3).wrapping_add(137),
                y.wrapping_mul(3).wrapping_add(211),
                size,
            ) as f32
                / 255.0;

            // Blend between three ground types by zone value:
            //   0.0-0.35  sandy soil  [185, 155, 100]
            //   0.35-0.65 earthy brown [130, 100, 65]
            //   0.65-1.0  rocky gray  [120, 115, 108]
            let (base_r, base_g, base_b) = if zone < 0.35 {
                let t = zone / 0.35;
                (
                    lerp_u8(185, 130, t),
                    lerp_u8(155, 100, t),
                    lerp_u8(100, 65, t),
                )
            } else {
                let t = (zone - 0.35) / 0.65;
                (
                    lerp_u8(130, 120, t),
                    lerp_u8(100, 115, t),
                    lerp_u8(65, 108, t),
                )
            };

            // Apply fine detail as a brightness modulation (±15 levels).
            let d = i32::saturating_from(detail * 30.0) - 15;
            let r = u8::saturating_from(i32::from(base_r) + d);
            let g = u8::saturating_from(i32::from(base_g) + d / 2);
            let b = u8::saturating_from(i32::from(base_b) + d / 3);
            pixels.extend_from_slice(&[r, g, b, 255]);
        }
    }

    (size, size, pixels)
}

// Rough-cut stone: dark gray base with natural variation and faint horizontal
// stratification lines, suitable for cave walls, dungeon floors, or fortress
// exteriors. Color sits in the 60-120 gray range with a cool blue-gray cast.
fn generate_stone(resolution: u32) -> (u32, u32, Vec<u8>) {
    let size = resolution.max(64);
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);

    for y in 0..size {
        for x in 0..size {
            // Base noise: mid-frequency variation in cool gray tones.
            let base = smooth_noise(x, y, size) as f32 / 255.0;
            // Fine detail: higher-frequency grain.
            let detail = smooth_noise(
                x.wrapping_mul(5).wrapping_add(73),
                y.wrapping_mul(5).wrapping_add(149),
                size,
            ) as f32
                / 255.0;
            // Horizontal stratification: faint banding every ~1/16 of texture height.
            let strat_period = (size / 16).max(4);
            let strat = smooth_noise(x / 4, y / strat_period, size / strat_period) as f32 / 255.0;

            // Combine layers: base controls overall tone, detail adds grain,
            // strat adds subtle horizontal banding.
            let t = base * 0.6 + detail * 0.25 + strat * 0.15;

            // Cool gray-blue stone: [60, 65, 75] to [115, 118, 125]
            let r = u8::saturating_from(60.0 + t * 55.0);
            let g = u8::saturating_from(65.0 + t * 53.0);
            let b = u8::saturating_from(75.0 + t * 50.0);
            pixels.extend_from_slice(&[r, g, b, 255]);
        }
    }

    (size, size, pixels)
}

// A soft white puff for sprites: opaque in the middle, fading to clear at the
// rim along `(1 - r^2)^2`, so a particle drawn with it reads as a droplet or a
// wisp rather than a square.
fn generate_puff(resolution: u32) -> (u32, u32, Vec<u8>) {
    let size = resolution.max(8);
    let half = size as f32 * 0.5;
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let dx = (x as f32 + 0.5 - half) / half;
            let dy = (y as f32 + 0.5 - half) / half;
            let fade = (1.0 - (dx * dx + dy * dy)).max(0.0);
            pixels.extend_from_slice(&[255, 255, 255, u8::saturating_from(255.0 * fade * fade)]);
        }
    }
    (size, size, pixels)
}

// Smooth painted plaster: near-white base with very low-frequency noise that
// simulates slight surface irregularities from hand-application. Suitable for
// interior room walls, ceilings, and any neutral indoor surface. Color sits
// in the 200-240 range, slightly warm (cream-white rather than pure white).
fn generate_plaster(resolution: u32) -> (u32, u32, Vec<u8>) {
    let size = resolution.max(64);
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);

    for y in 0..size {
        for x in 0..size {
            // Very low-frequency noise for subtle surface undulation.
            let scale = (size / 4).max(1);
            let gx = x / scale;
            let gy = y / scale;
            let fx = (x % scale) as f32 / scale as f32;
            let fy = (y % scale) as f32 / scale as f32;
            let g = lattice_value;
            let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
            let coarse = lerp(
                lerp(g(gx, gy), g(gx + 1, gy), fx),
                lerp(g(gx, gy + 1), g(gx + 1, gy + 1), fx),
                fy,
            );

            // Fine grain: very subtle texture.
            let fine = smooth_noise(
                x.wrapping_mul(7).wrapping_add(211),
                y.wrapping_mul(7).wrapping_add(83),
                size,
            ) as f32
                / 255.0;

            let t = coarse * 0.7 + fine * 0.3;

            // Cream-white: [210, 205, 195] to [240, 238, 230]
            let r = u8::saturating_from(210.0 + t * 30.0);
            let g_ch = u8::saturating_from(205.0 + t * 33.0);
            let b = u8::saturating_from(195.0 + t * 35.0);
            pixels.extend_from_slice(&[r, g_ch, b, 255]);
        }
    }

    (size, size, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::glb::test_fixtures::make_glb;

    use concinnity_testing::fixtures::png::encode as encode_png;

    // The payload for a target that takes each texture as it is.
    fn compile_unclassed(
        args: &serde_json::Value,
        root: Option<&Root>,
    ) -> Result<Vec<u8>, CompileError> {
        compile_texture_payload(args, root, false)
    }

    // For a target that takes textures in size classes, a generated texture
    // comes out square at its class, BC7 unless it asks to stay lossless.
    #[test]
    fn a_texture_for_a_class_taking_target_is_reshaped_to_its_class() {
        use concinnity_engine::bake::texture_class::class_of;
        let compressed = concinnity_engine::bake::texture::deserialize(
            &compile_texture_payload(
                &serde_json::json!({"generator": "checker", "resolution": 64}),
                None,
                true,
            )
            .expect("compile"),
        )
        .expect("payload");
        assert_eq!(compressed.format, TextureFormat::Bc7);
        assert_eq!(compressed.mips[0].width, 512);
        assert!(class_of(&compressed).is_some());

        let lossless = concinnity_engine::bake::texture::deserialize(
            &compile_texture_payload(
                &serde_json::json!({"generator": "checker", "resolution": 64, "compression": "lossless"}),
                None,
                true,
            )
            .expect("compile"),
        )
        .expect("payload");
        assert_eq!(lossless.format, TextureFormat::Rgba8);
        assert!(class_of(&lossless).is_some());
    }

    // The payload carries the asset's color encoding, resized, reshaped to a
    // class or neither, and leaves the texels encoded.
    #[test]
    fn the_payload_carries_the_color_encoding() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("paint.png");
        std::fs::write(
            &path,
            encode_png(4, 4, png::ColorType::Rgba, &[200, 30, 30, 255].repeat(16)),
        )
        .unwrap();
        for srgb in [false, true] {
            for (max_size, classes) in [(0, false), (2, false), (0, true)] {
                let args = serde_json::json!({
                    "source": path.to_str().unwrap(),
                    "srgb": srgb,
                    "max_size": max_size,
                    "compression": "lossless",
                });
                let payload = compile_texture_payload(&args, None, classes).expect("compile");
                let image =
                    concinnity_engine::bake::texture::deserialize(&payload).expect("payload");
                assert_eq!(image.srgb, srgb, "max_size {max_size}, classes {classes}");
                assert_eq!(image.mips[0].data[..4], [200, 30, 30, 255]);
            }
        }
    }

    #[test]
    fn the_mean_color_reads_the_smallest_level() {
        let flat = TextureImage::rgba8(2, 2, [255u8, 51, 0, 9].repeat(4)).with_mip_chain();
        assert_eq!(mean_rgb(&flat), Some([1.0, 0.2, 0.0]));
        // sRGB color averages in linear light, as the GPU samples it.
        let encoded = mean_rgb(&flat.with_srgb(true)).expect("srgb mean");
        assert_eq!((encoded[0], encoded[2]), (1.0, 0.0));
        assert!((encoded[1] - 0.0331).abs() < 1e-4, "{encoded:?}");
        let empty = TextureImage::rgba8(0, 0, Vec::new());
        assert_eq!(mean_rgb(&empty), None);
    }

    // A BC7 texture's mean color matches the uncompressed one's, so a web cook
    // keeps the color a texture shows from afar.
    #[test]
    fn a_compressed_texture_keeps_its_mean_color() {
        let checker = generate_checker(64);
        let rgba = rgba8_image(checker).with_mip_chain();
        let expected = mean_rgb(&rgba).expect("rgba8 mean");
        let shaped = crate::compile::texture_class::shape(
            &rgba,
            concinnity_engine::components::TextureCompression::Compressed,
            0,
        )
        .expect("shape");
        assert_eq!(shaped.format, TextureFormat::Bc7);
        let mean = mean_rgb(&shaped).expect("bc7 mean");
        for (got, want) in mean.iter().zip(expected) {
            assert!((got - want).abs() < 0.02, "{mean:?} vs {expected:?}");
        }
    }

    fn write_file(dir: &tempfile::TempDir, name: &str, bytes: &[u8]) -> String {
        concinnity_testing::utf8(&concinnity_testing::write_into(dir.path(), name, bytes))
    }

    // PNG decode

    #[test]
    fn decode_source_reads_an_rgba_png() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let src = write_file(
            &dir,
            "t.png",
            &encode_png(2, 1, png::ColorType::Rgba, &data),
        );
        let (w, h, px) = decode_source(&src, 0, None).expect("decode");
        assert_eq!((w, h), (2, 1));
        assert_eq!(px, data);
    }

    #[test]
    fn decode_source_expands_rgb_png_to_opaque_rgba() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data = [10u8, 20, 30, 40, 50, 60];
        let src = write_file(&dir, "t.png", &encode_png(2, 1, png::ColorType::Rgb, &data));
        let (w, h, px) = decode_source(&src, 0, None).expect("decode");
        assert_eq!((w, h), (2, 1));
        assert_eq!(px, vec![10, 20, 30, 255, 40, 50, 60, 255]);
    }

    #[test]
    fn decode_source_expands_grayscale_png() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(
            &dir,
            "t.png",
            &encode_png(2, 1, png::ColorType::Grayscale, &[7, 200]),
        );
        let (_, _, px) = decode_source(&src, 0, None).expect("decode");
        assert_eq!(px, vec![7, 7, 7, 255, 200, 200, 200, 255]);
    }

    #[test]
    fn decode_source_expands_grayscale_alpha_png() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(
            &dir,
            "t.png",
            &encode_png(1, 1, png::ColorType::GrayscaleAlpha, &[9, 128]),
        );
        let (_, _, px) = decode_source(&src, 0, None).expect("decode");
        assert_eq!(px, vec![9, 9, 9, 128]);
    }

    #[test]
    fn decode_source_narrows_a_sixteen_bit_png_to_rgba8() {
        // A 16-bit source keeps two bytes per sample unless the decoder is told
        // to narrow it, which would hand callers a buffer twice the length they
        // size against width * height * 4.
        let dir = tempfile::tempdir().expect("tempdir");
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, 2, 1);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Sixteen);
            let mut writer = enc.write_header().expect("png header");
            let samples: [u16; 8] = [0, 16384, 32768, 65535, 65535, 32768, 16384, 0];
            let data: Vec<u8> = samples.iter().flat_map(|s| s.to_be_bytes()).collect();
            writer.write_image_data(&data).expect("png data");
            writer.finish().expect("png finish");
        }
        let src = write_file(&dir, "t.png", &out);
        let (w, h, px) = decode_source(&src, 0, None).expect("decode");
        assert_eq!((w, h), (2, 1));
        // Two pixels of RGBA, one byte per channel rather than two.
        assert_eq!(px.len(), 8);
        assert_eq!(px, vec![0, 64, 128, 255, 255, 128, 64, 0]);
    }

    #[test]
    fn decode_source_rejects_garbage_png_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.png", b"definitely not a png");
        let err = decode_source(&src, 0, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to read PNG info"),
            "got: {err}"
        );
    }

    #[test]
    fn decode_source_rejects_an_indexed_png() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, 2, 1);
            enc.set_color(png::ColorType::Indexed);
            enc.set_depth(png::BitDepth::Eight);
            enc.set_palette(vec![255u8, 0, 0, 0, 255, 0]);
            let mut writer = enc.write_header().expect("png header");
            writer.write_image_data(&[0, 1]).expect("png data");
            writer.finish().expect("png finish");
        }
        let src = write_file(&dir, "t.png", &out);
        let err = decode_source(&src, 0, None).unwrap_err();
        assert!(
            err.to_string()
                .contains("unsupported PNG color type Indexed"),
            "got: {err}"
        );
    }

    // JPEG decode: zeroed 1x1 JPEGs covering every component count and precision.
    fn jpeg_1x1(components: usize, lossless: bool) -> Vec<u8> {
        let (sof, precision) = if lossless { (0xC3u8, 16u8) } else { (0xC0, 8) };
        let mut v = vec![0xFF, 0xD8]; // SOI
        if !lossless {
            // DQT: table 0 with unit quantization.
            v.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
            v.extend_from_slice(&[1u8; 64]);
        }
        // Frame header: one 1x1 pixel, every component at 1x1 sampling.
        v.extend_from_slice(&[0xFF, sof]);
        v.extend_from_slice(&(8 + 3 * u16::saturating_from(components)).to_be_bytes());
        v.extend_from_slice(&[precision, 0, 1, 0, 1, u8::saturating_from(components)]);
        for c in 0..components {
            v.extend_from_slice(&[u8::saturating_from(c) + 1, 0x11, 0]);
        }
        // Huffman tables: a single one-bit code for symbol 0. A lossless frame
        // codes no AC coefficients, so it carries the DC table alone.
        let classes: &[u8] = if lossless { &[0x00] } else { &[0x00, 0x10] };
        for &class in classes {
            v.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, class, 1]);
            v.extend_from_slice(&[0u8; 15]);
            v.push(0);
        }
        // Scan header, then entropy-coded data: one bit per coded coefficient,
        // with the final byte padded out with ones.
        v.extend_from_slice(&[0xFF, 0xDA]);
        v.extend_from_slice(&(6 + 2 * u16::saturating_from(components)).to_be_bytes());
        v.push(u8::saturating_from(components));
        for c in 0..components {
            v.extend_from_slice(&[u8::saturating_from(c) + 1, 0x00]);
        }
        let coded_bits = if lossless {
            v.extend_from_slice(&[1, 0, 0]); // predictor 1, no point transform
            components // one zero difference per component
        } else {
            v.extend_from_slice(&[0, 63, 0]); // full spectral selection
            2 * components // a zero DC difference plus an end-of-block
        };
        v.push(u8::saturating_from(0xFFu16 >> coded_bits));
        v.extend_from_slice(&[0xFF, 0xD9]); // EOI
        v
    }

    #[test]
    fn decode_source_expands_a_grayscale_jpeg_to_opaque_rgba() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.jpg", &jpeg_1x1(1, false));
        let (w, h, px) = decode_source(&src, 0, None).expect("decode");
        assert_eq!((w, h), (1, 1));
        assert_eq!(px, vec![128, 128, 128, 255]);
    }

    #[test]
    fn decode_source_expands_an_rgb_jpeg_to_opaque_rgba() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.jpg", &jpeg_1x1(3, false));
        let (w, h, px) = decode_source(&src, 0, None).expect("decode");
        assert_eq!((w, h), (1, 1));
        assert_eq!(px, vec![128, 128, 128, 255]);
    }

    #[test]
    fn decode_source_narrows_a_16_bit_jpeg_to_8_bit_channels() {
        // The 16-bit mid-point sample is 0x8000, whose high byte is 128.
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.jpg", &jpeg_1x1(1, true));
        let (_, _, px) = decode_source(&src, 0, None).expect("decode");
        assert_eq!(px, vec![128, 128, 128, 255]);
    }

    #[test]
    fn decode_source_converts_a_cmyk_jpeg_to_rgb() {
        // Every ink at the mid-point: (1 - 0.502) * (1 - 0.502) * 255.
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.jpg", &jpeg_1x1(4, false));
        let (_, _, px) = decode_source(&src, 0, None).expect("decode");
        assert_eq!(px, vec![64, 64, 64, 255]);
    }

    // Non-PNG formats: error paths only (no encoder available for these).

    #[test]
    fn decode_source_rejects_garbage_jpeg_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.jpg", b"not a jpeg");
        let err = decode_source(&src, 0, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to decode JPEG"),
            "got: {err}"
        );
    }

    #[test]
    fn decode_source_rejects_garbage_dds_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.dds", b"nope");
        let err = decode_source(&src, 0, None).unwrap_err();
        assert!(err.to_string().contains(".dds"), "got: {err}");
    }

    #[test]
    fn decode_source_rejects_garbage_tga_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.tga", b"x");
        assert!(decode_source(&src, 0, None).is_err());
    }

    // GLB-embedded images

    fn glb_with_image(image_bytes: &[u8], mime: &str) -> Vec<u8> {
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": image_bytes.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": image_bytes.len()}
            ],
            "images": [{"bufferView": 0, "mimeType": mime}]
        });
        make_glb(&json, Some(image_bytes))
    }

    #[test]
    fn decode_glb_image_reads_an_embedded_png() {
        let png_bytes = encode_png(1, 1, png::ColorType::Rgba, &[11, 22, 33, 44]);
        let glb = glb_with_image(&png_bytes, "image/png");
        let doc = crate::import::glb::test_fixtures::parse(&glb);
        let (w, h, px) = decode_glb_image_from_doc(&doc, "t.glb", 0).expect("decode");
        assert_eq!((w, h), (1, 1));
        assert_eq!(px, vec![11, 22, 33, 44]);
    }

    #[test]
    fn decode_glb_image_rejects_an_out_of_range_index() {
        let png_bytes = encode_png(1, 1, png::ColorType::Rgba, &[0, 0, 0, 0]);
        let glb = glb_with_image(&png_bytes, "image/png");
        let doc = crate::import::glb::test_fixtures::parse(&glb);
        let err = decode_glb_image_from_doc(&doc, "t.glb", 5).unwrap_err();
        assert!(
            err.to_string().contains("image_index 5 is out of range"),
            "got: {err}"
        );
    }

    #[test]
    fn decode_glb_image_rejects_a_missing_binary_chunk() {
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 16}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 16}],
            "images": [{"bufferView": 0, "mimeType": "image/png"}]
        });
        let doc = crate::import::glb::test_fixtures::parse(&make_glb(&json, None));
        let err = decode_glb_image_from_doc(&doc, "t.glb", 0).unwrap_err();
        assert!(err.to_string().contains("does not carry"), "got: {err}");
    }

    #[test]
    fn decode_glb_image_rejects_a_buffer_view_past_the_blob() {
        // Declared view is much larger than the actual binary chunk.
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 4096}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 4096}],
            "images": [{"bufferView": 0, "mimeType": "image/png"}]
        });
        let doc = crate::import::glb::test_fixtures::parse(&make_glb(&json, Some(&[0u8; 4])));
        let err = decode_glb_image_from_doc(&doc, "t.glb", 0).unwrap_err();
        assert!(
            err.to_string().contains("exceeds buffer size"),
            "got: {err}"
        );
    }

    #[test]
    fn decode_glb_image_without_a_source_dir_rejects_an_external_uri() {
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "images": [{"uri": "external.png"}]
        });
        let doc = crate::import::glb::test_fixtures::parse(&make_glb(&json, None));
        let err = decode_glb_image_from_doc(&doc, "t.glb", 0).unwrap_err();
        assert!(
            err.to_string().contains("without a source directory"),
            "got: {err}"
        );
    }

    #[test]
    fn decode_gltf_image_reads_an_external_file_beside_the_source() {
        let dir = tempfile::tempdir().expect("tempdir");
        let png_bytes = encode_png(1, 1, png::ColorType::Rgba, &[9, 8, 7, 255]);
        std::fs::write(dir.path().join("albedo.png"), &png_bytes).expect("write png");
        // No mimeType on purpose: it is optional for URI images and must be
        // inferred from the extension.
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "images": [{"uri": "albedo.png"}]
        });
        let src = write_file(&dir, "scene.gltf", &serde_json::to_vec(&json).unwrap());
        let (w, h, px) = decode_source(&src, 0, None).expect("decode");
        assert_eq!((w, h), (1, 1));
        assert_eq!(px, vec![9, 8, 7, 255]);
    }

    #[test]
    fn decode_glb_image_rejects_an_unsupported_mime_type() {
        let png_bytes = encode_png(1, 1, png::ColorType::Rgba, &[0, 0, 0, 0]);
        let glb = glb_with_image(&png_bytes, "image/webp");
        let doc = crate::import::glb::test_fixtures::parse(&glb);
        let err = decode_glb_image_from_doc(&doc, "t.glb", 0).unwrap_err();
        assert!(
            err.to_string().contains("unsupported MIME type"),
            "got: {err}"
        );
    }

    #[test]
    fn decode_glb_image_reads_an_embedded_rgb_jpeg() {
        let glb = glb_with_image(&jpeg_1x1(3, false), "image/jpeg");
        let doc = crate::import::glb::test_fixtures::parse(&glb);
        let (w, h, px) = decode_glb_image_from_doc(&doc, "t.glb", 0).expect("decode");
        assert_eq!((w, h), (1, 1));
        assert_eq!(px, vec![128, 128, 128, 255]);
    }

    #[test]
    fn decode_glb_image_reads_an_embedded_grayscale_jpeg() {
        let glb = glb_with_image(&jpeg_1x1(1, false), "image/jpeg");
        let doc = crate::import::glb::test_fixtures::parse(&glb);
        let (_, _, px) = decode_glb_image_from_doc(&doc, "t.glb", 0).expect("decode");
        assert_eq!(px, vec![128, 128, 128, 255]);
    }

    #[test]
    fn decode_glb_image_rejects_a_cmyk_jpeg() {
        // The embedded-image decoder handles RGB and grayscale only.
        let glb = glb_with_image(&jpeg_1x1(4, false), "image/jpeg");
        let doc = crate::import::glb::test_fixtures::parse(&glb);
        let err = decode_glb_image_from_doc(&doc, "t.glb", 0).unwrap_err();
        assert!(
            err.to_string()
                .contains("unsupported JPEG pixel format CMYK32"),
            "got: {err}"
        );
    }

    #[test]
    fn decode_glb_image_reports_a_corrupt_jpeg() {
        let glb = glb_with_image(b"not a jpeg", "image/jpeg");
        let doc = crate::import::glb::test_fixtures::parse(&glb);
        let err = decode_glb_image_from_doc(&doc, "t.glb", 0).unwrap_err();
        assert!(
            err.to_string().contains("failed to decode JPEG"),
            "got: {err}"
        );
    }

    // compile_texture_payload: file-backed branch and payload envelope

    fn deserialize(payload: &[u8]) -> TextureImage {
        concinnity_engine::bake::texture::deserialize(payload).expect("deserialize payload")
    }

    #[test]
    fn compile_texture_payload_wraps_file_pixels_in_the_tagged_payload() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let src = write_file(
            &dir,
            "t.png",
            &encode_png(2, 1, png::ColorType::Rgba, &data),
        );
        let payload = compile_unclassed(&serde_json::json!({"source": src}), None).expect("ok");
        let image = deserialize(&payload);
        assert_eq!(image.format, TextureFormat::Rgba8);
        assert_eq!((image.width(), image.height()), (2, 1));
        assert_eq!(image.mips[0].data, data);
        // The stored chain is the one the backends used to box-filter at upload.
        let reference = concinnity_engine::gfx::mipmap::generate_mip_chain(2, 1, &data);
        assert_eq!(image.mips.len(), reference.len());
        for (mip, level) in image.mips.iter().zip(&reference) {
            assert_eq!((mip.width, mip.height), (level.width, level.height));
            assert_eq!(mip.data, level.pixels);
        }
    }

    #[test]
    fn compile_texture_payload_downscales_to_max_size() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data = vec![128u8; 4 * 4 * 4];
        let src = write_file(
            &dir,
            "t.png",
            &encode_png(4, 4, png::ColorType::Rgba, &data),
        );
        let payload = compile_unclassed(&serde_json::json!({"source": src, "max_size": 2}), None)
            .expect("ok");
        let image = deserialize(&payload);
        assert_eq!((image.width(), image.height()), (2, 2));
        assert_eq!(image.mips[0].data.len(), 2 * 2 * 4);
    }

    // A class applies `max_size` to the source itself: a 1024 source of 4-texel
    // stripes capped at 300 lands at 512 straight from 1024, keeping stripes a
    // cap to 300 first would blur away.
    #[test]
    fn a_class_texture_is_shaped_from_the_uncapped_source() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data: Vec<u8> = (0..1024 * 1024)
            .flat_map(|i| {
                if i % 8 < 4 {
                    [255u8; 4]
                } else {
                    [0, 0, 0, 255]
                }
            })
            .collect();
        let src = write_file(
            &dir,
            "stripes.png",
            &encode_png(1024, 1024, png::ColorType::Rgba, &data),
        );
        let payload = compile_texture_payload(
            &serde_json::json!({"source": src, "max_size": 300, "compression": "lossless"}),
            None,
            true,
        )
        .expect("compile");
        let image = deserialize(&payload);
        assert_eq!(image.width(), 512);
        let row: Vec<u8> = image.mips[0].data[..512 * 4]
            .iter()
            .step_by(4)
            .copied()
            .collect();
        let (low, high) = (row.iter().min().unwrap(), row.iter().max().unwrap());
        assert!(high - low > 150, "stripes blurred to {low}..{high}");
    }

    #[test]
    fn compile_texture_payload_leaves_an_image_under_the_cap_alone() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let src = write_file(
            &dir,
            "t.png",
            &encode_png(2, 1, png::ColorType::Rgba, &data),
        );
        let payload = compile_unclassed(&serde_json::json!({"source": src, "max_size": 64}), None)
            .expect("ok");
        let image = deserialize(&payload);
        assert_eq!((image.width(), image.height()), (2, 1));
        assert_eq!(image.mips[0].data, data);
    }

    // Block-compressed sources: KTX2 and DDS keep their mip chains.

    #[test]
    fn compile_texture_payload_keeps_a_ktx2_mip_chain_compressed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(
            &dir,
            "t.ktx2",
            &crate::codec::ktx2::test_fixtures::bc1_mip_chain_ktx2(),
        );
        let payload =
            compile_unclassed(&serde_json::json!({"source": src}), None).expect("compile");
        let image = deserialize(&payload);
        assert_eq!(image.format, TextureFormat::Bc1);
        assert_eq!(image.mips.len(), 2);
        assert_eq!((image.width(), image.height()), (4, 4));
    }

    // A compressed chain honors `max_size` by starting at a smaller stored
    // level instead of resampling, which would need a block encoder.
    #[test]
    fn compile_texture_payload_caps_a_compressed_chain_by_dropping_mips() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(
            &dir,
            "t.ktx2",
            &crate::codec::ktx2::test_fixtures::bc1_mip_chain_ktx2(),
        );
        let payload = compile_unclassed(&serde_json::json!({"source": src, "max_size": 2}), None)
            .expect("compile");
        let image = deserialize(&payload);
        assert_eq!(image.format, TextureFormat::Bc1);
        assert_eq!((image.width(), image.height()), (2, 2));
        assert_eq!(image.mips.len(), 1);
    }

    #[test]
    fn compile_texture_payload_surfaces_a_corrupt_ktx2() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.ktx2", b"not a ktx2 container");
        let err = compile_unclassed(&serde_json::json!({"source": src}), None).unwrap_err();
        assert!(
            err.to_string().contains("not a valid KTX2 container"),
            "got: {err}"
        );
        assert!(
            err.to_string().contains("t.ktx2"),
            "error should name the source: {err}"
        );
    }

    #[test]
    fn compile_texture_payload_surfaces_a_missing_ktx2() {
        let args = serde_json::json!({"source": "zzz_missing_texture.ktx2"});
        let err = compile_unclassed(&args, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to open KTX2 texture"),
            "got: {err}"
        );
    }

    #[test]
    fn decode_source_expands_a_ktx2_to_rgba8_for_hot_reload() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(
            &dir,
            "t.ktx2",
            &crate::codec::ktx2::test_fixtures::bc1_mip_chain_ktx2(),
        );
        let (w, h, px) = decode_source(&src, 0, None).expect("decode");
        assert_eq!((w, h), (4, 4));
        assert!(px.as_chunks::<4>().0.iter().all(|c| *c == [255, 0, 0, 255]));
    }

    #[test]
    fn decode_source_routes_ktx2_to_the_ktx2_loader() {
        let err = decode_source("zzz_missing_texture.ktx2", 0, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to open KTX2 texture"),
            "expected .ktx2 to route to the KTX2 loader, got: {err}"
        );
    }

    fn bc1_dds(width: u32, height: u32, mip_count: u32) -> Vec<u8> {
        let block = crate::codec::dds::test_fixtures::bc1_red_block();
        let mut data = Vec::new();
        for level in 0..mip_count {
            let mw = (width >> level).max(1);
            let mh = (height >> level).max(1);
            let blocks = (mw.div_ceil(4) * mh.div_ceil(4)) as usize;
            data.extend_from_slice(&block.repeat(blocks));
        }
        crate::codec::dds::test_fixtures::wrap_dds_mips(*b"DXT1", width, height, mip_count, &data)
    }

    #[test]
    fn compile_texture_payload_passes_a_dds_mip_chain_through() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.dds", &bc1_dds(8, 8, 4));
        let payload =
            compile_unclassed(&serde_json::json!({"source": src}), None).expect("compile");
        let image = deserialize(&payload);
        assert_eq!(image.format, TextureFormat::Bc1);
        assert_eq!(image.mips.len(), 4);
        assert_eq!((image.width(), image.height()), (8, 8));
        assert_eq!((image.mips[3].width, image.mips[3].height), (1, 1));
    }

    // A DDS chain honors `max_size` by starting at a smaller stored level;
    // scenes that cap imported textures must not ship the full-size blocks.
    #[test]
    fn compile_texture_payload_caps_a_dds_chain_by_dropping_mips() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.dds", &bc1_dds(8, 8, 4));
        let payload = compile_unclassed(&serde_json::json!({"source": src, "max_size": 2}), None)
            .expect("compile");
        let image = deserialize(&payload);
        assert_eq!(image.format, TextureFormat::Bc1);
        assert_eq!((image.width(), image.height()), (2, 2));
        assert_eq!(image.mips.len(), 2);
    }

    // ATI2 normal maps carry no blue channel, but the shaders reconstruct Z
    // from X and Y, so the chain ships as blocks rather than paying 4x the VRAM
    // for a decoded RGBA8 copy.
    #[test]
    fn compile_texture_payload_ships_a_bc5_dds_as_blocks() {
        let dir = tempfile::tempdir().expect("tempdir");
        let block = [128u8, 128, 0, 0, 0, 0, 0, 0, 128, 128, 0, 0, 0, 0, 0, 0];
        let data = block.repeat(4 + 1);
        let dds = crate::codec::dds::test_fixtures::wrap_dds_mips(*b"ATI2", 8, 8, 2, &data);
        let src = write_file(&dir, "n.dds", &dds);

        let payload =
            compile_unclassed(&serde_json::json!({"source": src}), None).expect("compile");
        let image = deserialize(&payload);

        assert_eq!(image.format, TextureFormat::Bc5);
        assert_eq!((image.width(), image.height()), (8, 8));
        assert_eq!(image.mips.len(), 2);
        assert_eq!(image.mips[0].data, block.repeat(4));
    }

    #[test]
    fn compile_texture_payload_decodes_a_single_mip_dds_to_rgba8() {
        // Without a stored chain the blocks decode so the cooked mip chain
        // still has full-resolution pixels to filter.
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.dds", &bc1_dds(4, 4, 1));
        let payload =
            compile_unclassed(&serde_json::json!({"source": src}), None).expect("compile");
        let image = deserialize(&payload);
        assert_eq!(image.format, TextureFormat::Rgba8);
        assert_eq!((image.width(), image.height()), (4, 4));
        assert!(
            image.mips[0]
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .all(|c| *c == [255, 0, 0, 255])
        );
    }

    #[test]
    fn compile_texture_payload_surfaces_a_corrupt_dds() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.dds", b"nope");
        let err = compile_unclassed(&serde_json::json!({"source": src}), None).unwrap_err();
        assert!(err.to_string().contains("DDS too short"), "got: {err}");
        assert!(
            err.to_string().contains("t.dds"),
            "error should name the source: {err}"
        );
    }

    #[test]
    fn compile_texture_payload_surfaces_a_missing_dds() {
        let args = serde_json::json!({"source": "zzz_missing_texture.dds"});
        let err = compile_unclassed(&args, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to open DDS texture"),
            "got: {err}"
        );
    }

    #[test]
    fn compile_texture_payload_surfaces_a_missing_png() {
        let args = serde_json::json!({"source": "zzz_missing_texture.png"});
        let err = compile_unclassed(&args, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to open texture source"),
            "got: {err}"
        );
    }

    #[test]
    fn decode_source_surfaces_a_corrupt_ktx2() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.ktx2", b"not a ktx2 container");
        let err = decode_source(&src, 0, None).unwrap_err();
        assert!(
            err.to_string().contains("not a valid KTX2 container"),
            "got: {err}"
        );
    }

    #[test]
    fn decode_source_rejects_a_truncated_png() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut bytes = encode_png(4, 4, png::ColorType::Rgba, &[0u8; 4 * 4 * 4]);
        // Keep the header chunks but cut the compressed image data short.
        bytes.truncate(bytes.len() - 20);
        let src = write_file(&dir, "t.png", &bytes);
        let err = decode_source(&src, 0, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to decode PNG frame"),
            "got: {err}"
        );
    }

    #[test]
    fn decode_source_surfaces_a_corrupt_glb() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_file(&dir, "t.glb", b"not a glb");
        assert!(decode_source(&src, 0, None).is_err());
    }

    #[test]
    fn decode_glb_image_reports_a_corrupt_png() {
        let glb = glb_with_image(b"not a png at all", "image/png");
        let doc = crate::import::glb::test_fixtures::parse(&glb);
        let err = decode_glb_image_from_doc(&doc, "t.glb", 0).unwrap_err();
        assert!(
            err.to_string().contains("failed to read PNG info"),
            "got: {err}"
        );
    }

    #[test]
    fn compile_texture_payload_requires_a_source_when_no_generator() {
        let err = compile_unclassed(&serde_json::json!({}), None).unwrap_err();
        assert!(
            err.to_string().contains("requires a `source` path"),
            "got: {err}"
        );
    }

    #[test]
    fn compile_texture_payload_rejects_mistyped_args() {
        let err = compile_unclassed(&serde_json::json!({"generator": 5}), None).unwrap_err();
        assert!(err.to_string().contains("invalid args"), "got: {err}");
    }

    #[test]
    fn compile_texture_payload_sky_is_a_narrow_vertical_gradient() {
        let payload = compile_unclassed(
            &serde_json::json!({"generator": "sky", "resolution": 64}),
            None,
        )
        .expect("ok");
        // Sky is always 4 pixels wide by `resolution` tall.
        let image = deserialize(&payload);
        assert_eq!((image.width(), image.height()), (4, 64));
        assert_eq!(image.mips[0].data.len(), 4 * 64 * 4);
    }

    // The reload decoder dispatches by extension, so a missing file's error
    // text reveals which loader it routed to. These lock in parity with the
    // build-time path and guard the regression where `.jpg` reloads fell
    // through to the PNG decoder and failed with "Invalid PNG signature".

    #[test]
    fn decode_source_routes_jpg_to_jpeg_loader() {
        let err = decode_source("zzz_missing_texture.jpg", 0, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to open JPEG texture"),
            "expected .jpg to route to the JPEG loader, got: {err}"
        );
    }

    #[test]
    fn decode_source_routes_jpeg_extension_to_jpeg_loader() {
        let err = decode_source("zzz_missing_texture.jpeg", 0, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to open JPEG texture"),
            "expected .jpeg to route to the JPEG loader, got: {err}"
        );
    }

    #[test]
    fn decode_source_routes_uppercase_jpg_to_jpeg_loader() {
        // Extension matching is case-insensitive (build path lower-cases too).
        let err = decode_source("zzz_missing_texture.JPG", 0, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to open JPEG texture"),
            "expected .JPG to route to the JPEG loader, got: {err}"
        );
    }

    #[test]
    fn decode_source_routes_png_to_png_loader() {
        let err = decode_source("zzz_missing_texture.png", 0, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to open texture source"),
            "expected .png to route to the PNG loader, got: {err}"
        );
    }

    #[test]
    fn decode_source_routes_dds_to_dds_loader() {
        let err = decode_source("zzz_missing_texture.dds", 0, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to open DDS texture"),
            "expected .dds to route to the DDS loader, got: {err}"
        );
    }

    #[test]
    fn decode_source_routes_tga_to_tga_loader() {
        // Mixed-case extension still routes correctly (dispatch lower-cases).
        let err = decode_source("zzz_missing_texture.TGA", 0, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to open TGA texture"),
            "expected .TGA to route to the TGA loader, got: {err}"
        );
    }

    #[test]
    fn compile_texture_payload_checker_succeeds() {
        let args = serde_json::json!({"generator": "checker", "resolution": 64});
        assert!(compile_unclassed(&args, None).is_ok());
    }

    #[test]
    fn texture_rgba8_reads_the_texels_the_payload_carries() {
        let args = serde_json::json!({"generator": "checker", "resolution": 16});
        let (w, h, px) = texture_rgba8(&args, None).unwrap();
        assert_eq!((w, h, px.len()), (16, 16, 16 * 16 * 4));
        let tagged = serialize(&TextureImage::rgba8(w, h, px).with_mip_chain());
        assert_eq!(tagged, compile_unclassed(&args, None).unwrap());
        assert!(texture_rgba8(&serde_json::json!({}), None).is_err());
    }

    #[test]
    fn compile_texture_payload_wood_succeeds() {
        let args = serde_json::json!({"generator": "wood", "resolution": 64});
        assert!(compile_unclassed(&args, None).is_ok());
    }

    #[test]
    fn compile_texture_payload_tile_succeeds() {
        let args = serde_json::json!({"generator": "tile", "resolution": 64});
        assert!(compile_unclassed(&args, None).is_ok());
    }

    #[test]
    fn compile_texture_payload_metal_succeeds() {
        let args = serde_json::json!({"generator": "metal", "resolution": 64});
        assert!(compile_unclassed(&args, None).is_ok());
    }

    #[test]
    fn compile_texture_payload_terrain_succeeds() {
        let args = serde_json::json!({"generator": "terrain", "resolution": 64});
        assert!(compile_unclassed(&args, None).is_ok());
    }

    #[test]
    fn compile_texture_payload_unknown_generator_errors() {
        let args = serde_json::json!({"generator": "nonexistent"});
        assert!(compile_unclassed(&args, None).is_err());
    }

    #[test]
    fn validate_texture_generator_known_generators_ok() {
        for name in &[
            "checker", "brick", "concrete", "grass", "sky", "wood", "tile", "metal", "terrain",
            "stone", "plaster", "puff", "",
        ] {
            let args = serde_json::json!({"generator": name});
            assert!(
                validate_texture_generator(&args).is_ok(),
                "expected ok for generator '{name}'"
            );
        }
    }

    #[test]
    fn validate_texture_generator_unknown_errors() {
        let args = serde_json::json!({"generator": "unknown_generator"});
        let err = validate_texture_generator(&args).unwrap_err();
        assert!(
            err.contains("unknown_generator"),
            "expected error mentioning 'unknown_generator', got: {err}"
        );
    }

    #[test]
    fn validate_texture_generator_missing_field_treated_as_file_backed() {
        let args = serde_json::json!({"source": "tex.png"});
        assert!(validate_texture_generator(&args).is_ok());
    }

    #[test]
    fn generate_wood_output_dimensions_match_resolution() {
        let (w, h, px) = generate_wood(128);
        assert_eq!(w, 128);
        assert_eq!(h, 128);
        assert_eq!(px.len(), (128 * 128 * 4) as usize);
    }

    #[test]
    fn generate_tile_grout_pixels_are_darker() {
        // The top-left pixel of a tile grid is always grout.
        let (_, _, px) = generate_tile(64);
        let grout_r = u32::from(px[0]);
        // Tile base is 210; grout is 100, grout should be notably darker.
        assert!(grout_r < 150, "expected grout pixel, got r={grout_r}");
    }

    #[test]
    fn generate_metal_pixel_values_in_valid_range() {
        let (_, _, px) = generate_metal(64);
        for chunk in px.chunks(4) {
            // All channels should be plausible gray values, not black or white.
            assert!(chunk[0] > 50 && chunk[0] < 250);
        }
    }

    #[test]
    fn compile_texture_payload_stone_succeeds() {
        let args = serde_json::json!({"generator": "stone", "resolution": 64});
        assert!(compile_unclassed(&args, None).is_ok());
    }

    #[test]
    fn compile_texture_payload_plaster_succeeds() {
        let args = serde_json::json!({"generator": "plaster", "resolution": 64});
        assert!(compile_unclassed(&args, None).is_ok());
    }

    #[test]
    fn generate_stone_is_dark_gray() {
        let (_, _, px) = generate_stone(64);
        let avg_r = px.chunks(4).map(|c| u32::from(c[0])).sum::<u32>() / (64 * 64);
        // stone should be noticeably darker than white (avg R in 60-130 range)
        assert!(
            avg_r > 55 && avg_r < 135,
            "expected dark gray, avg_r={avg_r}"
        );
    }

    // A puff is white throughout, solid at its middle and clear at its rim.
    #[test]
    fn generate_puff_fades_to_its_rim() {
        let (w, h, px) = generate_puff(32);
        assert_eq!((w, h), (32, 32));
        let alpha = |x: u32, y: u32| px[((y * 32 + x) * 4 + 3) as usize];
        assert!(alpha(16, 16) > 245);
        assert_eq!(alpha(0, 0), 0);
        assert!(alpha(16, 4) < alpha(16, 10));
        assert!(px.chunks(4).all(|c| c[..3] == [255, 255, 255]));
    }

    #[test]
    fn generate_plaster_is_near_white() {
        let (_, _, px) = generate_plaster(64);
        let avg_r = px.chunks(4).map(|c| u32::from(c[0])).sum::<u32>() / (64 * 64);
        // plaster should be light (avg R > 210)
        assert!(avg_r > 200, "expected near-white, avg_r={avg_r}");
    }

    // grass/brick/concrete had no compile-path coverage; each fills a square
    // RGBA payload at the requested resolution behind the 8-byte header.
    #[test]
    fn compile_texture_payload_covers_remaining_procedural_generators() {
        let res = 64u32;
        for generator in ["grass", "brick", "concrete"] {
            let args = serde_json::json!({"generator": generator, "resolution": res});
            let payload = compile_unclassed(&args, None)
                .unwrap_or_else(|e| panic!("{generator} should compile: {e}"));
            let image = deserialize(&payload);
            assert_eq!(
                (image.width(), image.height()),
                (res, res),
                "{generator} dims"
            );
            assert_eq!(
                image.mips[0].data.len(),
                (res * res * 4) as usize,
                "{generator} payload length"
            );
        }
    }

    // A block-compressed source is read under the root like every other
    // format: the read error names the file there.
    #[test]
    fn a_block_compressed_source_reads_under_the_root() {
        let root = Path::new("/cn-none/project");
        for name in ["tex/bark.ktx2", "tex/bark.dds"] {
            let err = compile_image_source(name, 0, 0, Some(&Root::at(root))).unwrap_err();
            let shown = root.join(name).display().to_string();
            assert!(err.to_string().contains(&shown), "{err}");
        }
    }
}
