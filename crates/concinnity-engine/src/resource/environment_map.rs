//! The `EnvironmentMap` component, and its table's lookup of the record
//! the renderer reads beside its baked lighting.

use super::EnvironmentMapTable;
use crate::bake::environment_map::EnvironmentMapRecord;
use crate::codec::FrameError;
use crate::ecs::PayloadLocator;
use alloc::string::String;

impl EnvironmentMapTable {
    /// The runtime fields of the map at `handle`; the defaults when there is
    /// no such map.
    ///
    /// # Errors
    ///
    /// Returns an error if the record's bytes do not decode.
    pub fn record(&self, handle: usize) -> Result<EnvironmentMapRecord, FrameError> {
        self.0.get(handle).map_or_else(
            || Ok(EnvironmentMapRecord::default()),
            |e| EnvironmentMapRecord::from_bytes(&e.data_bytes),
        )
    }
}

/// A baked lighting environment built from an equirectangular source or a
/// built-in generator. It provides the scene's image-based lighting and, unless
/// `background` is `false`, the sky behind it.
///
/// Sources are a Radiance `.hdr`, or a panorama-sphere `.glb` / `.gltf`. A
/// `.glb` panorama has no real dynamic range, so it lights softly; raise
/// [`IndirectLighting`](#indirectlighting)'s `ambient_intensity` to lift it.
///
/// The `sky` generator makes a procedural blue sky and `stars` a night sky,
/// which wants a `prefilter_face_size` of 1024.
///
/// `prefilter_face_size` sets both reflection detail and sky sharpness.
///
/// A world uses one map; extra declarations are ignored.
///
/// ```rust
/// # use concinnity_engine::components::EnvironmentMap;
/// EnvironmentMap {
///     source: "assets/hdri/studio.hdr".into(),
///     ..Default::default()
/// };
/// // Light with the map but keep the clear color behind the scene.
/// EnvironmentMap {
///     generator: "sky".into(),
///     background: false,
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
pub struct EnvironmentMap {
    /// Path to the source equirectangular panorama -- a Radiance `.hdr`, or a
    /// panorama-sphere `.glb` / `.gltf` -- relative to the root of the file
    /// holding the line. Mutually exclusive with `generator`.
    #[asset(file)]
    pub source: String,
    /// Built-in source name, `sky` or `stars`. Mutually exclusive with
    /// `source`.
    pub generator: String,
    /// Face size of the reflection/sky cubemap, in pixels. Higher is sharper
    /// but larger.
    #[asset(default = 512)]
    pub prefilter_face_size: u32,
    /// Face size of the diffuse ambient cubemap, in pixels.
    #[asset(default = 8)]
    pub irradiance_face_size: u32,
    /// Number of samples used to filter each reflection texel. Higher reduces
    /// noise at the cost of build time.
    #[asset(default = 1024)]
    pub prefilter_samples: u32,
    /// Upper bound on how bright a single source texel may count while building
    /// the glossy reflection mips. A clear-sky HDR holds a few sun or sky
    /// texels thousands of times brighter than their surroundings; left
    /// unbounded they survive into the small (coarse) reflection mips as lone
    /// hot texels and smear across glossy floors as hard bright squares. This
    /// caps each sampled texel so that energy spreads smoothly across the
    /// reflection instead. It affects reflections only, never the on-screen
    /// sky. Set to `0` to disable (no cap); lower values clamp harder.
    #[asset(default = 12.0)]
    pub prefilter_clamp: f32,
    /// Draw the map as the background behind all geometry. `false` lights
    /// the world with the map but leaves the background to `clear_color`.
    #[asset(default = true)]
    pub background: bool,
    /// Injected at load time from the compiled blob payload.
    #[serde(skip)]
    pub locator: Option<PayloadLocator>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::ResourceEntry;
    use alloc::vec;
    use alloc::vec::Vec;

    fn table(data_bytes: Vec<u8>) -> EnvironmentMapTable {
        EnvironmentMapTable(vec![ResourceEntry {
            data_bytes,
            ..Default::default()
        }])
    }

    #[test]
    fn a_record_round_trips_through_its_bytes() {
        for background in [true, false] {
            let record = EnvironmentMapRecord { background };
            assert_eq!(
                EnvironmentMapRecord::from_bytes(&record.to_bytes()),
                Ok(record)
            );
        }
    }

    #[test]
    fn the_default_record_draws_the_background_as_the_asset_does() {
        assert!(EnvironmentMapRecord::default().background);
        assert!(EnvironmentMap::default().background);
    }

    #[test]
    fn a_record_without_runtime_fields_holds_the_defaults() {
        assert_eq!(
            table(Vec::new()).record(0),
            Ok(EnvironmentMapRecord::default())
        );
        assert_eq!(
            EnvironmentMapTable::default().record(0),
            Ok(EnvironmentMapRecord::default())
        );
    }

    // Bytes that are not a record are a broken build, not a default.
    #[test]
    fn undecodable_bytes_are_an_error() {
        assert!(table(vec![7]).record(0).is_err());
        let mut long = EnvironmentMapRecord::default().to_bytes();
        long.push(0);
        assert_eq!(table(long).record(0), Err(FrameError::Trailing(1)));
    }
}
