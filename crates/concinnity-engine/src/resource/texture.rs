//! The `Texture` component, and what the renderer reads of a texture beside
//! its compiled image.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use super::TextureTable;
use super::ground_look::{DirtLook, SandLook};
use super::surface_look::{SurfaceLook, SurfaceMap};
use crate::codec::{FrameError, decode_exact};
use crate::components::Vocabulary;
use crate::ecs::PayloadLocator;
use alloc::string::String;

/// The runtime fields a texture's resource record carries beside its compiled
/// image, which the cook decides from how the world uses the texture.
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    crate::blob::BlobForm,
)]
pub struct TextureRecord {
    /// How the world uses the texture.
    pub role: TextureRole,
    /// The mean of the image's RGB channels in [0, 1], where the cook could
    /// read its texels: what the texture looks like from far enough away that
    /// it covers a fraction of a pixel.
    pub mean: Option<[f32; 3]>,
}

/// How a world uses a texture, as the cook finds from what names it.
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    crate::blob::BlobForm,
)]
pub enum TextureRole {
    /// Sampled by the scene, or named somewhere the cook cannot place.
    #[default]
    Scene,
    /// Read only at cook time, decoded into another asset's payload (a
    /// terrain's heightmap or a grass layer's density mask), so nothing samples
    /// it on the GPU and the renderer keeps it out of its texture pool.
    CookOnly,
    /// Drawn only as a flat image (a Sprite or a Story stage image), so it
    /// keeps its own size and format wherever the scene's textures take a
    /// fixed few.
    Flat,
}

impl TextureRecord {
    /// The record's bytes, as a resource record's `data_bytes` carries them.
    pub fn to_bytes(&self) -> Vec<u8> {
        postcard::to_allocvec(self).unwrap_or_default()
    }

    /// Decode a resource record's `data_bytes`. A record with no runtime
    /// fields holds the defaults.
    ///
    /// # Errors
    ///
    /// Returns an error if `bytes` do not decode exactly.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FrameError> {
        match bytes {
            [] => Ok(Self::default()),
            _ => decode_exact(bytes),
        }
    }
}

impl TextureTable {
    /// The mean RGB of the texture at handle `slot`, where its record holds
    /// one.
    pub fn mean(&self, slot: usize) -> Option<[f32; 3]> {
        let entry = self.0.get(slot)?;
        TextureRecord::from_bytes(&entry.data_bytes).ok()?.mean
    }

    /// The handles of every texture only the cook reads.
    pub(crate) fn cook_only_slots(&self) -> Result<BTreeSet<usize>, FrameError> {
        let mut slots = BTreeSet::new();
        for (slot, entry) in self.0.iter().enumerate() {
            if TextureRecord::from_bytes(&entry.data_bytes)?.role == TextureRole::CookOnly {
                slots.insert(slot);
            }
        }
        Ok(slots)
    }
}

/// A 2D texture image.
///
/// Use the `generator` field for built-in patterns or supply a `source` file path.
///
/// **Built-in generators:**
///
/// - `checker`: a two-tone check.
/// - `brick`: red-orange bricks in mortar.
/// - `concrete`: mottled light gray.
/// - `plaster`: cream-white wall plaster.
/// - `stone`: dark blue-gray rock with faint layers.
/// - `tile`: square tiles with grout lines.
/// - `wood`: brown grain running along u.
/// - `metal`: brushed gray metal.
/// - `grass`: green blades over soil.
/// - `terrain`: patches of sand, soil and rock.
/// - `sky`: a gradient from blue overhead to pale at the horizon.
/// - `puff`: a soft white disc fading to clear at its rim, for particle
///   sprites.
///
/// They hold color only. A [Surface](#surface) asset also brings bumps and
/// shine.
///
/// **Choosing a room texture**: a [Room](#room) takes these generators by
/// name. For neutral indoor spaces prefer `plaster` (cream-white) or
/// `concrete` (gray). `brick` is reddish-orange, only use it when you
/// explicitly want that look. `stone` (dark gray-blue) suits dungeons or
/// medieval rooms. Wherever a [Material](#material) is named instead, such as
/// on a [Prop](#prop), prefer a [Surface](#surface) of the same material.
///
/// ```rust
/// # use concinnity_engine::components::Texture;
/// Texture {
///     generator: "brick".into(),
///     resolution: 512,
///     ..Default::default()
/// };
/// ```
#[derive(
    Debug,
    Clone,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
)]
#[serde(default)]
pub struct Texture {
    /// Procedural generator name. Empty or omitted means use `source` instead.
    pub generator: String,
    /// Path to the source image, relative to the root of the file holding the
    /// line. Used only when `generator` is empty. A `.glb` path is allowed,
    /// use `image_index` to pick which embedded image to use.
    #[asset(file)]
    pub source: String,
    /// When `source` points to a `.glb` file, which embedded image to import.
    /// Ignored for regular image files.
    pub image_index: u32,
    /// Resolution hint for procedural generators (width = height). Defaults to
    /// 512. Ignored for file-backed textures.
    #[asset(default = 512)]
    pub resolution: u32,
    /// Optional ceiling on the longest edge of the image, in pixels. `0` (the
    /// default) sets none. A file-backed image larger than this is box-filtered
    /// down so its longest edge is at most this value, which keeps very large
    /// source maps (4K+) from bloating the compiled scene. Where textures come
    /// in a few fixed sizes (`compression`), the texture takes the largest size
    /// no larger than this, or the smallest size where none is.
    pub max_size: u32,
    /// Whether the image's RGB is sRGB-encoded, as painted and photographed
    /// color is. The renderer then decodes it to linear light as a material
    /// samples it. Leave it off for data (a normal, roughness or metalness
    /// map), for a texture already in linear light, and for one a Sprite draws.
    /// A [`SceneImport`](#sceneimport) sets it on a file's color textures.
    pub srgb: bool,
    /// A sand surface the cook draws `surface_map` of, in place of `generator`
    /// and `source`. A [Sand](#sand) asset writes these for its material.
    pub sand: Option<SandLook>,
    /// A dirt surface the cook draws `surface_map` of, in place of `generator`
    /// and `source`. A [Dirt](#dirt) asset writes these for its material.
    pub dirt: Option<DirtLook>,
    /// A ready-made surface the cook draws `surface_map` of, in place of
    /// `generator` and `source`. A [Surface](#surface) asset writes these for
    /// its material.
    pub surface: Option<SurfaceLook>,
    /// Which map of `sand`, `dirt` or `surface` the texture holds. Ignored
    /// otherwise.
    pub surface_map: SurfaceMap,
    /// How the texture is stored for a platform that keeps the scene's
    /// textures in a few arrays of one size and format each (WebGPU), which
    /// takes every scene texture at one of those sizes. A texture only Sprites
    /// and Story stages draw keeps its own size and format, and other platforms
    /// ignore it.
    pub compression: TextureCompression,
    /// Injected at load time from the compiled blob payload.
    #[serde(skip)]
    pub locator: Option<PayloadLocator>,
}

/// How a [Texture](#texture) is stored where the platform takes it in a fixed
/// set of sizes and formats.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize, Vocabulary,
)]
#[serde(rename_all = "lowercase")]
pub enum TextureCompression {
    /// Block-compressed (BC7) at a quarter of the memory, with a loss of
    /// detail most textures do not show.
    #[default]
    #[vocab("compressed")]
    Compressed,
    /// Uncompressed, four bytes a texel, for a texture whose every texel has to
    /// survive as authored.
    #[vocab("lossless")]
    Lossless,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::ResourceEntry;
    use alloc::vec;

    fn entry(data_bytes: Vec<u8>) -> ResourceEntry {
        ResourceEntry {
            data_bytes,
            ..Default::default()
        }
    }

    #[test]
    fn a_record_round_trips_through_its_bytes() {
        for role in [TextureRole::Scene, TextureRole::CookOnly, TextureRole::Flat] {
            let record = TextureRecord {
                role,
                mean: Some([0.25, 0.5, 1.0]),
            };
            assert_eq!(TextureRecord::from_bytes(&record.to_bytes()), Ok(record));
        }
    }

    // A texture the cook found a scene use for carries no bytes and stays in
    // the pool.
    #[test]
    fn an_empty_record_is_a_scene_texture() {
        assert_eq!(TextureRecord::from_bytes(&[]), Ok(TextureRecord::default()));
        assert_eq!(TextureRecord::default().role, TextureRole::Scene);
    }

    #[test]
    fn the_table_lists_its_cook_only_slots() {
        let cook_only = TextureRecord {
            role: TextureRole::CookOnly,
            mean: None,
        }
        .to_bytes();
        let flat = TextureRecord {
            role: TextureRole::Flat,
            mean: None,
        }
        .to_bytes();
        let table = TextureTable(vec![
            entry(Vec::new()),
            entry(cook_only.clone()),
            entry(flat),
            entry(cook_only),
        ]);
        assert_eq!(table.cook_only_slots(), Ok(BTreeSet::from([1, 3])));
    }

    #[test]
    fn the_table_reads_a_textures_mean() {
        let record = TextureRecord {
            role: TextureRole::Scene,
            mean: Some([0.1, 0.2, 0.3]),
        };
        let table = TextureTable(vec![entry(Vec::new()), entry(record.to_bytes())]);
        assert_eq!(table.mean(0), None);
        assert_eq!(table.mean(1), Some([0.1, 0.2, 0.3]));
        assert_eq!(table.mean(2), None);
    }

    #[test]
    fn a_malformed_record_is_an_error() {
        let table = TextureTable(vec![entry(vec![7, 7, 7])]);
        assert!(table.cook_only_slots().is_err());
    }
}
