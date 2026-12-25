//! Surfaces drawn by the cook.

use concinnity_engine::components::{DirtLook, SandLook, SurfaceLook};

/// A ready-made surface with bumps, stains and varied shine, drawn by the cook
/// into seamless one-meter textures.
///
/// Only `look` is required. Expands into a [Material](#material) of the same
/// name, so anything with a `material` names it directly, and the three
/// [Texture](#texture)s that material samples: `<name>_albedo` (base color),
/// `<name>_normal` and `<name>_orm` (roughness and metalness).
///
/// The textures repeat every UV unit, which generated shapes map to a meter
/// before a [Prop](#prop)'s own scale: size the shape rather than scaling the
/// prop to keep the detail true.
///
/// ```rust
/// # use concinnity_cook::authoring::registry::build_only::Surface;
/// # use concinnity_engine::components::{SurfaceKind, SurfaceLook};
/// Surface {
///     look: SurfaceLook {
///         look: SurfaceKind::Wood,
///         color: Some([0.24, 0.15, 0.08]),
///         wear: 0.6,
///         ..Default::default()
///     },
///     ..Default::default()
/// };
/// ```
#[derive(
    Debug,
    Clone,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
    concinnity_engine::ecs::AssetDefault,
)]
#[serde(default)]
pub struct Surface {
    /// What the surface looks like.
    #[serde(flatten)]
    pub look: SurfaceLook,
    /// Texels across each one-meter tile of its textures. The three take about
    /// 16 MB uncompressed at 1024 and 4 MB at 512.
    #[asset(default = 1024)]
    pub resolution: u32,
}

/// A sand surface, drawn by the cook into seamless one-meter textures.
///
/// Expands into a [Material](#material) of the same name, so a
/// [Planet](#planet)'s `material` or a cover's `material` names it directly,
/// and the two [Texture](#texture)s that material samples:
/// `<name>_albedo` (base color, with the relief's height in alpha) and
/// `<name>_normal`. The textures repeat every UV unit; a planet's ground maps
/// one unit to a meter.
///
/// ```rust
/// # use concinnity_cook::authoring::registry::build_only::Sand;
/// # use concinnity_engine::components::SandLook;
/// Sand {
///     look: SandLook {
///         ripple_direction_deg: 30.0,
///         shells: 0.2,
///         ..Default::default()
///     },
///     ..Default::default()
/// };
/// ```
#[derive(
    Debug,
    Clone,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
    concinnity_engine::ecs::AssetDefault,
)]
#[serde(default)]
pub struct Sand {
    /// What the sand looks like.
    #[serde(flatten)]
    pub look: SandLook,
    /// Texels across each one-meter tile of its textures.
    #[asset(default = 1024)]
    pub resolution: u32,
}

/// A dirt surface, drawn by the cook into seamless one-meter textures.
///
/// Expands into a [Material](#material) of the same name, so a
/// [Planet](#planet)'s `material` or a cover's `material` names it directly,
/// and the two [Texture](#texture)s that material samples:
/// `<name>_albedo` (base color, with the relief's height in alpha) and
/// `<name>_normal`. The textures repeat every UV unit; a planet's ground maps
/// one unit to a meter.
///
/// ```rust
/// # use concinnity_cook::authoring::registry::build_only::Dirt;
/// # use concinnity_engine::components::DirtLook;
/// Dirt {
///     look: DirtLook {
///         stones: 0.4,
///         cracks: 0.3,
///         ..Default::default()
///     },
///     ..Default::default()
/// };
/// ```
#[derive(
    Debug,
    Clone,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
    concinnity_engine::ecs::AssetDefault,
)]
#[serde(default)]
pub struct Dirt {
    /// What the dirt looks like.
    #[serde(flatten)]
    pub look: DirtLook,
    /// Texels across each one-meter tile of its textures.
    #[asset(default = 1024)]
    pub resolution: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sands_look_sits_at_its_top_level() {
        let sand: Sand = serde_json::from_str(r#"{"shells":0.3,"resolution":256}"#).unwrap();
        assert_eq!(sand.look.shells, 0.3);
        assert_eq!(sand.resolution, 256);
        assert_eq!(sand.look.ripple_spacing, SandLook::default().ripple_spacing);
    }

    #[test]
    fn a_blank_dirt_takes_the_default_look() {
        let dirt: Dirt = serde_json::from_str("{}").unwrap();
        assert_eq!(dirt.look, DirtLook::default());
        assert_eq!(dirt.resolution, 1024);
    }
}
