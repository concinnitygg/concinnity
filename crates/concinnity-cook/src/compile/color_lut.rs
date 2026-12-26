//! Compiles a `ColorLut` component's args into the binary payload the renderer
//! uploads as a 3D color-grading LUT. The runtime samples this LUT in the
//! composite (post-process) pass with the display-referred sRGB color as the
//! texture coordinate, blending the graded result by the `ColorLut`'s
//! `strength`.
//!
//! Two source formats are supported, picked by file extension:
//!
//! - `.cube`: Adobe Cube LUT (plain text): a `LUT_3D_SIZE n` line followed by
//!   n*n*n "r g b" float triplets with red varying fastest.
//! - `.png`: a horizontal slice strip: an (n*n)-by-n image of n square slices.
//!   Blue selects the slice, red is the column within a slice, green is the
//!   row.
//!
//! Payload format (little-endian):
//!
//! ```text
//! u32  magic     = b"LUT3" = 0x3354554c
//! u32  size      LUT edge length n; the runtime texture is n x n x n
//! u32  format_id = 0  (RGBA8)
//! f32  strength  the authored `strength`, clamped to [0, 1]
//! n*n*n*4 bytes  raw RGBA8, x(red) fastest, then y(green), then z(blue)
//! ```
//!
//! The texel order matches both the Metal 3D-texture upload layout and the
//! `.cube` data-line order, so the `.cube` path appends triplets verbatim.

// The no-dependency `.cube` parse, the classifier, the (de)serializers, and the
// size validator stay in concinnity-engine; the `.png` slice-strip decode below
// lives here in the build crate alongside the `png` crate.
use crate::compile::CompileError;
use concinnity_core::math::narrow_f32;
use concinnity_engine::bake::color_lut::{
    LutFormat, classify_source, parse_cube, serialize, validate_size,
};
use concinnity_host::store::source::Root;
use std::path::Path;

// The `source` path a `ColorLut`'s args declare.
fn color_lut_source(args: &serde_json::Value) -> Result<&str, String> {
    let source = args.get("source").and_then(|v| v.as_str()).unwrap_or("");
    if source.is_empty() {
        return Err("ColorLut requires a `source` path".into());
    }
    Ok(source)
}

// Validate that args specify a `ColorLut` source with a supported extension.
#[cfg(test)]
pub(crate) fn validate_color_lut_args(args: &serde_json::Value) -> Result<(), String> {
    classify_source(color_lut_source(args)?)?;
    Ok(())
}

// Compile a `ColorLut` component's JSON args into a packed binary payload.
pub(crate) fn compile_color_lut_payload(
    args: &serde_json::Value,
    root: Option<&Root>,
) -> Result<Vec<u8>, CompileError> {
    let source = color_lut_source(args)?;
    let (size, data) = decode(&CompileError::find(source, root)?)?;
    Ok(serialize(size, color_lut_strength(args), &data))
}

// The blend `strength` a `ColorLut`'s args declare, clamped into its range.
fn color_lut_strength(args: &serde_json::Value) -> f32 {
    let strength = args
        .get("strength")
        .and_then(serde_json::Value::as_f64)
        .map_or(1.0, narrow_f32);
    if !(0.0..=1.0).contains(&strength) {
        tracing::warn!("ColorLut.strength: {strength} is outside its range, clamped");
    }
    strength.clamp(0.0, 1.0)
}

/// Decode the `ColorLut` source at `path` the same way `compile_color_lut_payload`
/// does at build time. Dispatches between `.cube` text parse and PNG-strip parse
/// based on the file extension. Exposed for the runtime asset hot-reload path
/// (`cn run -f` only); production reads the compiled payload via
/// `concinnity_engine::bake::color_lut::deserialize` instead. `path` is read as
/// given -- the caller holds the path the load already resolved.
///
/// # Errors
///
/// Returns an error if the file cannot be read or does not decode as a `.cube`
/// or PNG-strip LUT.
pub fn decode_source(path: &Path) -> Result<(u32, Vec<u8>), CompileError> {
    decode(path)
}

// Read the LUT at `path` in the format its extension names. Resolution never
// renames a source, so this classifies the same way whether it is handed the
// authored string or the path that string resolved to.
fn decode(path: &Path) -> Result<(u32, Vec<u8>), CompileError> {
    match classify_source(&path.to_string_lossy())? {
        LutFormat::Cube => {
            let text = CompileError::read_text(path, "failed to read LUT source")?;
            parse_cube(&text).map_err(CompileError::from)
        }
        LutFormat::Png => parse_png_strip(path),
    }
}

// .png slice-strip parsing

// Parse a horizontal LUT slice strip PNG into `(size, RGBA8 data)`. The image
// is `(n*n)` wide by `n` tall: n square slices laid left-to-right where blue
// selects the slice, red is the column within a slice and green is the row.
pub(crate) fn parse_png_strip(path: &Path) -> Result<(u32, Vec<u8>), CompileError> {
    let (width, height, pixels) = load_png_rgba8(path)?;
    let size = height;
    validate_size(size)?;
    if width != size * size {
        return Err(CompileError::Invalid(format!(
            "ColorLut strip '{}' is {}x{}; a size-{} strip must be {}x{}",
            path.display(),
            width,
            height,
            size,
            size * size,
            size
        )));
    }
    let n = size as usize;
    let mut data = Vec::with_capacity(n * n * n * 4);
    // Emit in red-fastest, then green, then blue order to match the payload.
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let px = b * n + r;
                let src = (g * width as usize + px) * 4;
                data.extend_from_slice(&pixels[src..src + 4]);
            }
        }
    }
    Ok((size, data))
}

// Decode a PNG into (width, height, RGBA8 pixels). Only RGB / RGBA color
// types are accepted: a LUT strip is always full color.
fn load_png_rgba8(path: &Path) -> Result<(u32, u32, Vec<u8>), CompileError> {
    use png::ColorType;
    let shown = path.display();
    let file = std::fs::File::open(path)
        .map_err(|e| CompileError::source(path, "failed to open LUT source", e))?;
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder.read_info().map_err(|e| {
        CompileError::Invalid(format!("failed to read PNG info for '{shown}': {e}"))
    })?;
    let mut buf = vec![
        0u8;
        reader.output_buffer_size().ok_or_else(|| {
            CompileError::Invalid("failed to compute PNG output buffer size".to_string())
        })?
    ];
    let info = reader.next_frame(&mut buf).map_err(|e| {
        CompileError::Invalid(format!("failed to decode PNG frame for '{shown}': {e}"))
    })?;
    let raw = &buf[..info.buffer_size()];
    let pixels = match info.color_type {
        ColorType::Rgba => raw.to_vec(),
        ColorType::Rgb => {
            let mut out = Vec::with_capacity(info.width as usize * info.height as usize * 4);
            for chunk in raw.as_chunks::<3>().0 {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        other => {
            return Err(CompileError::Invalid(format!(
                "ColorLut strip '{shown}' has unsupported PNG color type {other:?} (need RGB/RGBA)"
            )));
        }
    };
    Ok((info.width, info.height, pixels))
}

// Tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_args_requires_supported_source() {
        assert!(validate_color_lut_args(&serde_json::json!({})).is_err());
        assert!(validate_color_lut_args(&serde_json::json!({"source": "g.tga"})).is_err());
        validate_color_lut_args(&serde_json::json!({"source": "g.cube"})).expect("ok");
    }

    #[test]
    fn validate_args_rejects_a_non_string_source() {
        let err = validate_color_lut_args(&serde_json::json!({"source": 5})).unwrap_err();
        assert!(err.contains("requires a `source` path"), "got: {err}");
    }

    // Encode an 8-bit PNG in memory and write it to `dir`.
    fn write_png(
        dir: &tempfile::TempDir,
        name: &str,
        width: u32,
        height: u32,
        color: png::ColorType,
        data: &[u8],
    ) -> String {
        let bytes = concinnity_testing::fixtures::png::encode(width, height, color, data);
        concinnity_testing::utf8(&concinnity_testing::write_into(dir.path(), name, bytes))
    }

    // A size-2 strip is 4x2: two 2x2 slices side by side. Each pixel encodes
    // its own (x, y) so the reorder into red-fastest texel order is checkable.
    fn strip2_pixels() -> Vec<u8> {
        let mut data = Vec::new();
        for y in 0..2u8 {
            for x in 0..4u8 {
                data.extend_from_slice(&[x * 10, y * 10, 42, 255]);
            }
        }
        data
    }

    #[test]
    fn parse_png_strip_reorders_slices_into_texel_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_png(&dir, "s.png", 4, 2, png::ColorType::Rgba, &strip2_pixels());
        let (size, data) = parse_png_strip(Path::new(&src)).expect("parse strip");
        assert_eq!(size, 2);
        assert_eq!(data.len(), 2 * 2 * 2 * 4);
        // Texel (r, g, b) comes from strip pixel (b*n + r, g).
        // (r=0, g=0, b=0) -> pixel (0, 0).
        assert_eq!(&data[0..4], &[0, 0, 42, 255]);
        // (r=0, g=0, b=1) is the 5th texel -> pixel (2, 0).
        assert_eq!(&data[4 * 4..4 * 4 + 4], &[20, 0, 42, 255]);
        // (r=1, g=1, b=1) is the last texel -> pixel (3, 1).
        assert_eq!(&data[28..32], &[30, 10, 42, 255]);
    }

    #[test]
    fn parse_png_strip_accepts_rgb_and_fills_alpha() {
        let dir = tempfile::tempdir().expect("tempdir");
        let rgb: Vec<u8> = strip2_pixels()
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[1], c[2]])
            .collect();
        let src = write_png(&dir, "s.png", 4, 2, png::ColorType::Rgb, &rgb);
        let (size, data) = parse_png_strip(Path::new(&src)).expect("parse strip");
        assert_eq!(size, 2);
        assert!(data.as_chunks::<4>().0.iter().all(|c| c[3] == 255));
    }

    #[test]
    fn parse_png_strip_rejects_a_wrong_width() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Height 2 demands width 4; give it 3.
        let src = write_png(&dir, "s.png", 3, 2, png::ColorType::Rgba, &[0u8; 3 * 2 * 4]);
        let err = parse_png_strip(Path::new(&src)).unwrap_err();
        assert!(err.to_string().contains("must be 4x2"), "got: {err}");
    }

    #[test]
    fn parse_png_strip_rejects_an_out_of_range_size() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Height 1 means LUT size 1, below the minimum of 2.
        let src = write_png(&dir, "s.png", 1, 1, png::ColorType::Rgba, &[0u8; 4]);
        let err = parse_png_strip(Path::new(&src)).unwrap_err();
        assert!(err.to_string().contains("out of range"), "got: {err}");
    }

    #[test]
    fn parse_png_strip_rejects_grayscale() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_png(&dir, "s.png", 4, 2, png::ColorType::Grayscale, &[0u8; 8]);
        let err = parse_png_strip(Path::new(&src)).unwrap_err();
        assert!(
            err.to_string().contains("unsupported PNG color type"),
            "got: {err}"
        );
    }

    #[test]
    fn parse_png_strip_reports_a_missing_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("missing.png");
        let err = parse_png_strip(&path).unwrap_err();
        assert!(
            err.to_string().contains("failed to open LUT source"),
            "got: {err}"
        );
    }

    // .cube compile

    const CUBE_2: &str = "\
# identity-ish test cube
TITLE \"test\"
LUT_3D_SIZE 2
0 0 0
1 0 0
0 1 0
1 1 0
0 0 1
1 0 1
0 1 1
1 1 1
";

    fn write_cube(dir: &tempfile::TempDir, text: &str) -> String {
        let path = dir.path().join("t.cube");
        std::fs::write(&path, text).expect("write cube");
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn compile_color_lut_payload_packs_a_cube_lut() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_cube(&dir, CUBE_2);
        let payload =
            compile_color_lut_payload(&serde_json::json!({"source": src}), None).expect("compile");
        // Header: magic "LUT3", size, format 0 (RGBA8), strength, then 2^3 texels.
        assert_eq!(&payload[0..4], &0x3354_554c_u32.to_le_bytes());
        assert_eq!(&payload[4..8], &2u32.to_le_bytes());
        assert_eq!(&payload[8..12], &0u32.to_le_bytes());
        assert_eq!(&payload[12..16], &1.0f32.to_le_bytes());
        assert_eq!(payload.len(), 16 + 8 * 4);
        assert_eq!(&payload[16..20], &[0, 0, 0, 255]);
        assert_eq!(&payload[44..48], &[255, 255, 255, 255]);
    }

    #[test]
    fn compile_color_lut_payload_carries_the_clamped_strength() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_cube(&dir, CUBE_2);
        let strength = |s: f64| {
            let args = serde_json::json!({"source": src, "strength": s});
            let payload = compile_color_lut_payload(&args, None).expect("compile");
            concinnity_engine::bake::color_lut::strength(&payload).expect("header")
        };
        assert_eq!(strength(0.4), 0.4);
        assert_eq!(strength(2.0), 1.0);
        assert_eq!(strength(-1.0), 0.0);
    }

    // The build's root is a parameter, so a relative `source` resolves under
    // whichever tree the caller passes and nowhere else.
    #[test]
    fn compile_color_lut_payload_reads_a_relative_source_under_the_root() {
        let root = tempfile::tempdir().expect("tempdir");
        let nested = root.path().join("grades");
        std::fs::create_dir_all(&nested).expect("assets tree");
        std::fs::write(nested.join("t.cube"), CUBE_2).expect("write cube");
        let args = serde_json::json!({"source": "grades/t.cube"});

        let payload = compile_color_lut_payload(&args, Some(&Root::at(root.path())))
            .expect("relative source resolves");
        assert_eq!(&payload[4..8], &2u32.to_le_bytes());

        // Another root, and no root at all, both leave the path unresolved.
        let elsewhere = tempfile::tempdir().expect("tempdir");
        assert!(compile_color_lut_payload(&args, Some(&Root::at(elsewhere.path()))).is_err());
        assert!(compile_color_lut_payload(&args, None).is_err());
    }

    #[test]
    fn compile_color_lut_payload_packs_a_png_strip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_png(&dir, "s.png", 4, 2, png::ColorType::Rgba, &strip2_pixels());
        let payload =
            compile_color_lut_payload(&serde_json::json!({"source": src}), None).expect("compile");
        assert_eq!(&payload[0..4], &0x3354_554c_u32.to_le_bytes());
        assert_eq!(&payload[4..8], &2u32.to_le_bytes());
        assert_eq!(payload.len(), 16 + 8 * 4);
        // Texel (r=0, g=0, b=0) is strip pixel (0, 0).
        assert_eq!(&payload[16..20], &[0, 0, 42, 255]);
        // The last texel (r=1, g=1, b=1) is strip pixel (3, 1).
        assert_eq!(&payload[44..48], &[30, 10, 42, 255]);
    }

    #[test]
    fn compile_color_lut_payload_reports_a_missing_cube_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("missing.cube");
        let args = serde_json::json!({"source": path.to_str().unwrap()});
        let err = compile_color_lut_payload(&args, None).unwrap_err();
        assert!(
            err.to_string().contains("failed to read LUT source"),
            "got: {err}"
        );
    }

    #[test]
    fn decode_source_dispatches_cube_and_png_by_extension() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cube = write_cube(&dir, CUBE_2);
        let (size, data) = decode_source(Path::new(&cube)).expect("cube decode");
        assert_eq!(size, 2);
        assert_eq!(data.len(), 32);

        let strip = write_png(&dir, "s.png", 4, 2, png::ColorType::Rgba, &strip2_pixels());
        let (size, data) = decode_source(Path::new(&strip)).expect("png decode");
        assert_eq!(size, 2);
        assert_eq!(data.len(), 32);
    }

    #[test]
    fn decode_source_rejects_an_unknown_extension() {
        let err = decode_source(Path::new("grade.tga")).unwrap_err();
        assert!(
            err.to_string().contains("must be a .cube or .png"),
            "got: {err}"
        );
    }

    #[test]
    fn compile_color_lut_payload_surfaces_a_malformed_cube() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Declares a size-2 LUT but supplies a single triplet.
        let src = write_cube(&dir, "LUT_3D_SIZE 2\n0 0 0\n");
        let err = compile_color_lut_payload(&serde_json::json!({"source": src}), None).unwrap_err();
        assert_eq!(
            err.to_string(),
            "ColorLut .cube has 1 entries, expected 8 for size 2"
        );
    }

    #[test]
    fn compile_color_lut_payload_surfaces_a_bad_png_strip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_png(&dir, "s.png", 3, 2, png::ColorType::Rgba, &[0u8; 3 * 2 * 4]);
        let err = compile_color_lut_payload(&serde_json::json!({"source": src}), None).unwrap_err();
        assert!(err.to_string().contains("must be 4x2"), "got: {err}");
    }

    #[test]
    fn decode_source_reports_a_missing_cube_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("missing.cube");
        let err = decode_source(&path).unwrap_err();
        assert!(
            err.to_string().contains("failed to read LUT source"),
            "got: {err}"
        );
    }

    #[test]
    fn parse_png_strip_rejects_a_file_that_is_not_a_png() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("s.png");
        std::fs::write(&path, b"definitely not a png").expect("write");
        let err = parse_png_strip(&path).unwrap_err();
        assert!(
            err.to_string().contains("failed to read PNG info"),
            "got: {err}"
        );
    }

    #[test]
    fn parse_png_strip_rejects_a_truncated_png() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write_png(&dir, "s.png", 4, 2, png::ColorType::Rgba, &strip2_pixels());
        let mut bytes = std::fs::read(&src).expect("read png");
        // Keep the header chunks but cut the compressed image data short.
        bytes.truncate(bytes.len() - 20);
        std::fs::write(&src, &bytes).expect("write truncated png");
        let err = parse_png_strip(Path::new(&src)).unwrap_err();
        assert!(
            err.to_string().contains("failed to decode PNG frame"),
            "got: {err}"
        );
    }
}
