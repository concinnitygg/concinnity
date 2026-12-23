//! A texture reshaped to a size class for a platform that takes textures in
//! classes (see `concinnity_engine::bake::texture_class`): decoded to RGBA8,
//! resampled to a square class edge, its mip chain rebuilt, and encoded as BC7
//! or left uncompressed as its `compression` asks.

use std::borrow::Cow;

use concinnity_core::math::{SaturatingFrom, narrow_f32};
use concinnity_engine::bake::block_decode;
use concinnity_engine::bake::texture::{TextureFormat, TextureImage, TextureMip};
use concinnity_engine::bake::texture_class::{CLASS_EDGES, class_edge};
use concinnity_engine::components::TextureCompression;
use texture_compressor::{Effort, Format, ImageView, Settings};

use crate::compile::CompileError;

// How hard the BC7 encoder searches.
const EFFORT: Effort = Effort::Balanced;

/// What a class texture's shape depends on beside its source, for its cache
/// key: the class edges and the encoder's effort.
pub(crate) fn shape_key() -> String {
    format!("texture-classes {CLASS_EDGES:?} {EFFORT:?}")
}

/// `image` as a class texture: square at its class edge, no larger than the
/// class at or below `max_size` where one is set, with its whole mip chain,
/// BC7 or RGBA8.
///
/// # Errors
///
/// Returns an error if the image has no texels, a level is shorter than its
/// size says, or the encoder refuses a level.
pub(crate) fn shape(
    image: &TextureImage,
    compression: TextureCompression,
    max_size: u32,
) -> Result<TextureImage, CompileError> {
    image
        .validate()
        .map_err(|e| CompileError::Invalid(format!("texture: {e}")))?;
    let base = &image.mips[0];
    if base.width == 0 || base.height == 0 {
        return Err(CompileError::Invalid(
            "texture: an image with no texels".into(),
        ));
    }
    let edge = class_edge(base.width.max(base.height), max_size);
    let level = source_level(image, edge);
    let mut pixels = block_decode::texels(image.format, level)
        .map_err(|e| CompileError::Invalid(format!("texture: {e}")))?;
    let (mut width, mut height) = (level.width, level.height);
    while width >= edge * 2 {
        pixels = Cow::Owned(halve(&pixels, (width, height), Axis::Across));
        width /= 2;
    }
    while height >= edge * 2 {
        pixels = Cow::Owned(halve(&pixels, (width, height), Axis::Down));
        height /= 2;
    }
    let square = resample(&pixels, (width, height), edge);
    let chain = TextureImage::rgba8(edge, edge, square)
        .with_srgb(image.srgb)
        .with_mip_chain();
    match compression {
        TextureCompression::Lossless => Ok(chain),
        TextureCompression::Compressed => encode_bc7(&chain),
    }
}

// The smallest level of `image` that still holds every texel an `edge` square
// can show along each axis, so a stored chain spares decoding its base.
fn source_level(image: &TextureImage, edge: u32) -> &TextureMip {
    let base = &image.mips[0];
    let (need_w, need_h) = (base.width.min(edge), base.height.min(edge));
    image
        .mips
        .iter()
        .rfind(|level| level.width >= need_w && level.height >= need_h)
        .unwrap_or(base)
}

// `pixels`, RGBA8 `width` x `height`, halved along `axis` by averaging each
// pair of texels, a tie rounding to even; an odd last texel is dropped.
fn halve(pixels: &[u8], (width, height): (u32, u32), axis: Axis) -> Vec<u8> {
    let (width, height) = (width as usize, height as usize);
    let (out_w, out_h, step) = match axis {
        Axis::Across => (width / 2, height, 1),
        Axis::Down => (width, height / 2, width),
    };
    let mut out = Vec::with_capacity(out_w * out_h * 4);
    for y in 0..out_h {
        for x in 0..out_w {
            let first = match axis {
                Axis::Across => y * width + x * 2,
                Axis::Down => y * 2 * width + x,
            };
            let (a, b) = (first * 4, (first + step) * 4);
            out.extend((0..4).map(|c| {
                let sum = u16::from(pixels[a + c]) + u16::from(pixels[b + c]);
                let half = sum / 2;
                u8::saturating_from(half + (sum & half & 1))
            }));
        }
    }
    out
}

// `pixels`, RGBA8 `size.0` x `size.1`, resampled to `edge` square: each axis filtered
// apart with a tent as wide as the scale, so a shrink averages what each texel
// covers and a stretch interpolates. The tent wraps around the edges, since a
// world texture tiles. The axis that shrinks most goes first, so the
// intermediate image is the smaller one.
fn resample(pixels: &[u8], size: (u32, u32), edge: u32) -> Vec<u8> {
    let (width, height) = (size.0 as usize, size.1 as usize);
    let edge = edge as usize;
    let both = if width >= height {
        let across = resample_axis(pixels, width, height, edge, Axis::Across);
        resample_axis(&across, edge, height, edge, Axis::Down)
    } else {
        let down = resample_axis(pixels, width, height, edge, Axis::Down);
        resample_axis(&down, width, edge, edge, Axis::Across)
    };
    both.iter()
        .map(|&v| u8::saturating_from(v.round()))
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Axis {
    Across,
    Down,
}

// Resample one axis of an RGBA image `width` x `height` to `to` texels along
// it, wrapping around its ends. The source may be bytes or a previous pass's
// floats.
fn resample_axis<T: Copy + Into<f32>>(
    src: &[T],
    width: usize,
    height: usize,
    to: usize,
    axis: Axis,
) -> Vec<f32> {
    let from = if axis == Axis::Across { width } else { height };
    let (out_w, out_h) = if axis == Axis::Across {
        (to, height)
    } else {
        (width, to)
    };
    let scale = from as f64 / to as f64;
    let radius = scale.max(1.0);
    let mut out = vec![0.0; out_w * out_h * 4];
    let mut weights: Vec<(usize, f32)> = Vec::new();
    for o in 0..to {
        let center = (o as f64 + 0.5) * scale;
        let first = i64::saturating_from((center - radius).floor());
        let last = i64::saturating_from((center + radius).ceil());
        weights.clear();
        for s in first..last {
            let w = 1.0 - ((s as f64 + 0.5 - center) / radius).abs();
            if w > 0.0 {
                let wrapped = usize::saturating_from(s.rem_euclid(i64::saturating_from(from)));
                weights.push((wrapped, narrow_f32(w)));
            }
        }
        let total: f32 = weights.iter().map(|(_, w)| w).sum();
        let lines = if axis == Axis::Across { height } else { width };
        for line in 0..lines {
            let mut acc = [0.0f32; 4];
            for &(s, w) in &weights {
                let at = if axis == Axis::Across {
                    line * width + s
                } else {
                    s * width + line
                };
                for (c, sum) in acc.iter_mut().enumerate() {
                    *sum += src[at * 4 + c].into() * w;
                }
            }
            let at = if axis == Axis::Across {
                line * out_w + o
            } else {
                o * out_w + line
            };
            for (c, sum) in acc.iter().enumerate() {
                out[at * 4 + c] = if total > 0.0 { sum / total } else { 0.0 };
            }
        }
    }
    out
}

// Every level of the RGBA8 `chain` as BC7.
fn encode_bc7(chain: &TextureImage) -> Result<TextureImage, CompileError> {
    let settings = Settings::new(Format::Bc7, EFFORT);
    let mips = chain
        .mips
        .iter()
        .map(|level| {
            let view = ImageView::rgba8(
                &level.data,
                level.width,
                level.height,
                level.width as usize * 4,
            )
            .map_err(|e| CompileError::Invalid(format!("texture: BC7: {e:?}")))?;
            let data = texture_compressor::encode_parallel(view, &settings)
                .map_err(|e| CompileError::Invalid(format!("texture: BC7: {e:?}")))?;
            Ok(TextureMip {
                width: level.width,
                height: level.height,
                data,
            })
        })
        .collect::<Result<Vec<_>, CompileError>>()?;
    Ok(TextureImage {
        format: TextureFormat::Bc7,
        srgb: chain.srgb,
        mips,
    })
}

#[cfg(test)]
mod tests;
