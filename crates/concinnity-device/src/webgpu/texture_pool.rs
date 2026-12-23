//! The scene's textures as WebGPU binds them: one 2D array per size class
//! (`bake::texture_class`), and `pool_layers`, which gives each texture slot
//! its class and layer as `class << 16 | layer`, with `SRGB_ENTRY` set where
//! its color is sRGB-encoded, the form `main_resources.hlsl` reads. The two
//! fallbacks follow the world's textures, flat normal then white, as on every
//! backend. A slot holding no class texture (a texture only flat images draw,
//! or a placeholder) reads a black layer, as a placeholder reads natively. A
//! device without BC compression gets the BC7 classes decoded to RGBA8.

use std::borrow::Cow;

use concinnity_engine::bake::block_decode;
use concinnity_engine::bake::texture::{TextureFormat, TextureImage, TextureMip};
use concinnity_engine::bake::texture_class::{CLASS_EDGES, POOL_CLASSES, class_of, class_shape};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use wgpu::util::DeviceExt;

// The texel each fallback repeats: a tangent-space normal facing out of the
// surface, then white.
const FALLBACK_TEXELS: [[u8; 4]; 2] = [[128, 128, 255, 255], [255; 4]];

// The texel of the layer a slot without a class texture reads.
const PLACEHOLDER_TEXEL: [u8; 4] = [0, 0, 0, 255];

// The bit of a `pool_layers` entry that has the shader decode sRGB color. A
// class array holds both encodings, so its format cannot say.
const SRGB_ENTRY: u32 = 1 << 31;

// The most layers a `pool_layers` entry can name.
const ENTRY_LAYERS: u32 = 1 << 16;

/// The class arrays and the table that places each slot in them.
pub(super) struct TexturePool {
    /// One array per class, in class order.
    pub(super) classes: Vec<wgpu::TextureView>,
    /// Each slot's entry (see `entry`), the fallbacks past the world's
    /// textures.
    pub(super) layers: wgpu::Buffer,
}

impl TexturePool {
    /// The pool for `textures`, one image per slot. BC7 classes stay
    /// compressed only where the device offers BC compression.
    ///
    /// # Errors
    ///
    /// Returns an error if a class holds more layers than the device's arrays
    /// take, or a texture is shorter than its size says.
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &[TextureImage],
    ) -> RenderResult<Self> {
        let compressed = device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        Self::build(device, queue, textures, compressed)
    }

    // The pool with BC7 classes compressed or decoded as `compressed` says.
    fn build(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &[TextureImage],
        compressed: bool,
    ) -> RenderResult<Self> {
        let fallbacks = FALLBACK_TEXELS.map(class_layer);
        let placeholder = class_layer(PLACEHOLDER_TEXEL);
        let images: Vec<&TextureImage> = textures.iter().chain(&fallbacks).collect();
        let placement = place(&images, &placeholder);
        let most = device.limits().max_texture_array_layers.min(ENTRY_LAYERS);
        check_layers(&placement.layers, most)?;
        let arrays: Vec<wgpu::Texture> = placement
            .layers
            .iter()
            .enumerate()
            .map(|(class, &layers)| class_array(device, class, layers, compressed))
            .collect();
        let decoded = if compressed {
            0
        } else {
            decoded_bytes(&images, &placement.owned)
        };
        if decoded > 0 {
            tracing::info!(
                "WebGPU: the device has no BC compression, so BC7 textures take {} MiB more \
                 decoded to RGBA8",
                decoded / (1 << 20)
            );
        }
        let owners = placement.owned.iter().zip(&placement.slots);
        for (slot, (image, (&owned, &(class, layer)))) in images.iter().zip(owners).enumerate() {
            if owned {
                write_layer(queue, &arrays[class], layer, image, compressed)
                    .map_err(|e| RenderError::Other(format!("texture[{slot}]: {e}")))?;
            }
        }
        if let Some((class, layer)) = placement.placeholder {
            write_layer(queue, &arrays[class], layer, &placeholder, compressed)
                .map_err(RenderError::Other)?;
        }
        let entries: Vec<u32> = placement
            .slots
            .iter()
            .zip(&images)
            .map(|(&(class, layer), image)| entry(class, layer, image.srgb))
            .collect();
        let layers = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pool layers"),
            contents: bytemuck::cast_slice(&entries),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let classes = arrays
            .iter()
            .map(|array| {
                array.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                })
            })
            .collect();
        Ok(Self { classes, layers })
    }
}

// Where each image lands, and how many layers each class holds.
#[derive(Debug, PartialEq)]
struct Placement {
    // Each image's class and layer.
    slots: Vec<(usize, u32)>,
    // Whether each image fills its layer, rather than reading the placeholder's.
    owned: Vec<bool>,
    // The placeholder's class and layer, where an image reads it.
    placeholder: Option<(usize, u32)>,
    layers: [u32; POOL_CLASSES],
}

// Each class texture in `images` takes the next layer of its class, then
// `placeholder` takes one where some other image reads it.
fn place(images: &[&TextureImage], placeholder: &TextureImage) -> Placement {
    let mut layers = [0u32; POOL_CLASSES];
    let mut next = |image: &TextureImage| {
        class_of(image).map(|class| {
            layers[class] += 1;
            (class, layers[class] - 1)
        })
    };
    let owned: Vec<Option<(usize, u32)>> = images.iter().map(|image| next(image)).collect();
    let placeholder = if owned.iter().any(Option::is_none) {
        next(placeholder)
    } else {
        None
    };
    Placement {
        slots: owned
            .iter()
            .map(|slot| slot.or(placeholder).unwrap_or_default())
            .collect(),
        owned: owned.iter().map(Option::is_some).collect(),
        placeholder,
        layers,
    }
}

// The bytes the BC7 class textures in `images` that fill their layers
// (`owned`) take decoded to RGBA8.
fn decoded_bytes(images: &[&TextureImage], owned: &[bool]) -> usize {
    images
        .iter()
        .zip(owned)
        .filter(|&(image, &owned)| owned && image.format == TextureFormat::Bc7)
        .flat_map(|(image, _)| &image.mips)
        .map(|mip| mip.width as usize * mip.height as usize * 4)
        .sum()
}

// A slot's `pool_layers` entry.
fn entry(class: usize, layer: u32, srgb: bool) -> u32 {
    let encoding = if srgb { SRGB_ENTRY } else { 0 };
    encoding | u32::try_from(class).unwrap_or(u32::MAX) << 16 | layer
}

fn check_layers(layers: &[u32; POOL_CLASSES], most: u32) -> RenderResult<()> {
    match layers.iter().position(|&n| n > most) {
        Some(class) => Err(RenderError::Other(format!(
            "{} textures share the {}-texel class, past the {most} a texture array holds here",
            layers[class],
            class_shape(class).map_or(0, |(_, edge)| edge),
        ))),
        None => Ok(()),
    }
}

// A class texture of `texel` repeated, with its whole mip chain.
fn class_layer(texel: [u8; 4]) -> TextureImage {
    let edge = CLASS_EDGES[0];
    TextureImage::rgba8(edge, edge, texel.repeat((edge * edge) as usize)).with_mip_chain()
}

// The GPU format `format` is stored in.
fn stored_format(format: TextureFormat, compressed: bool) -> wgpu::TextureFormat {
    match format {
        TextureFormat::Bc7 if compressed => wgpu::TextureFormat::Bc7RgbaUnorm,
        _ => wgpu::TextureFormat::Rgba8Unorm,
    }
}

// The array for `class`, `layers` deep. An empty class still binds, as one
// layer of a single block.
fn class_array(
    device: &wgpu::Device,
    class: usize,
    layers: u32,
    compressed: bool,
) -> wgpu::Texture {
    let (format, edge) = class_shape(class).unwrap_or((TextureFormat::Rgba8, CLASS_EDGES[0]));
    let (edge, layers) = if layers == 0 { (4, 1) } else { (edge, layers) };
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pool class"),
        size: wgpu::Extent3d {
            width: edge,
            height: edge,
            depth_or_array_layers: layers,
        },
        mip_level_count: edge.ilog2() + 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: stored_format(format, compressed),
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
    })
}

// Write every level of `image` into `layer` of `array`.
fn write_layer(
    queue: &wgpu::Queue,
    array: &wgpu::Texture,
    layer: u32,
    image: &TextureImage,
    compressed: bool,
) -> Result<(), String> {
    image.validate()?;
    for (level, mip) in (0u32..).zip(&image.mips) {
        let (texels, layout, extent) = level_copy(image.format, mip, compressed)?;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: array,
                mip_level: level,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &texels,
            layout,
            extent,
        );
    }
    Ok(())
}

// A level's texels as its array stores them, how they lie in memory, and the
// extent they cover: whole blocks for a compressed level.
fn level_copy(
    format: TextureFormat,
    mip: &TextureMip,
    compressed: bool,
) -> Result<(Cow<'_, [u8]>, wgpu::TexelCopyBufferLayout, wgpu::Extent3d), String> {
    let extent = |width, height| wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let layout = |bytes_per_row, rows| wgpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(bytes_per_row),
        rows_per_image: Some(rows),
    };
    if format == TextureFormat::Bc7 && compressed {
        let (blocks_x, blocks_y) = (mip.width.div_ceil(4), mip.height.div_ceil(4));
        return Ok((
            Cow::Borrowed(&mip.data),
            layout(blocks_x * 16, blocks_y),
            extent(blocks_x * 4, blocks_y * 4),
        ));
    }
    Ok((
        block_decode::texels(format, mip)?,
        layout(mip.width * 4, mip.height),
        extent(mip.width, mip.height),
    ))
}

#[cfg(test)]
mod tests;
