//! Pictures a session draws, made small enough to send to the page or an agent.

use std::io::Cursor;

use concinnity_engine::bake::texture::downscale_rgba;

/// The PNG `bytes`, with no edge longer than `longest`: a window on a dense
/// display draws more pixels than it was asked for.
///
/// # Errors
///
/// When `bytes` is not a PNG that can be read, or the smaller one cannot be
/// written.
pub(in crate::api) fn shrink(bytes: &[u8], longest: u32) -> Result<Vec<u8>, String> {
    let bad = |e: &dyn std::fmt::Display| format!("the picture could not be read: {e}");
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::ALPHA | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| bad(&e))?;
    let size = reader.output_buffer_size().ok_or_else(|| bad(&"size"))?;
    let mut pixels = vec![0; size];
    let info = reader.next_frame(&mut pixels).map_err(|e| bad(&e))?;
    if info.width.max(info.height) <= longest || info.color_type != png::ColorType::Rgba {
        return Ok(bytes.to_vec());
    }
    let (width, height, pixels) = downscale_rgba(info.width, info.height, pixels, longest);
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .and_then(|mut writer| writer.write_image_data(&pixels))
        .map_err(|e| bad(&e))?;
    Ok(out)
}
