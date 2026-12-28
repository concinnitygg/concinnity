//! The ready-made surface looks a [`Texture`](super::texture::Texture) can
//! draw, and which map of a drawn surface it holds.

use crate::components::Vocabulary;

/// Which of a drawn surface's maps a [Texture](#texture) holds.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize, Vocabulary,
)]
#[serde(rename_all = "lowercase")]
pub enum SurfaceMap {
    /// Base color, with the surface's relief height in alpha (0 lowest, 1
    /// highest), which height-blended ground covers read.
    #[default]
    #[vocab("albedo")]
    Albedo,
    /// Tangent-space normal.
    #[vocab("normal")]
    Normal,
    /// Roughness in green and metalness in blue, as a
    /// [Material](#material)'s `orm_map` reads them. Sand and dirt are even
    /// all over, so theirs leaves both to the material.
    #[vocab("orm")]
    Orm,
}

/// What a [Surface](#surface) is made of.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize, Vocabulary,
)]
#[serde(rename_all = "lowercase")]
pub enum SurfaceKind {
    /// Planks with their grain and end joints, running along the texture's v
    /// axis: up a wall, a crate or a barrel. Wear grays and splits them.
    #[default]
    #[vocab("wood")]
    Wood,
    /// Rough rock, cracked into blocks and pitted. Wear stains it and grows
    /// lichen on it.
    #[vocab("stone")]
    Stone,
    /// Painted steel. Wear chips the paint down to bare metal and rust, and
    /// streaks it with grime.
    #[vocab("metal")]
    Metal,
    /// Woven cloth. Wear fades and soils it.
    #[vocab("fabric")]
    Fabric,
    /// Troweled plaster. Wear cracks and stains it.
    #[vocab("plaster")]
    Plaster,
    /// Clay bricks in mortar, their courses running along the texture's u
    /// axis: level on a wall. Wear chips and spalls the bricks, soots them and
    /// erodes the mortar.
    #[vocab("brick")]
    Brick,
    /// Cast concrete, speckled and pitted, with faint lines from its
    /// formwork along the texture's u axis. Wear cracks and stains it and
    /// bares its aggregate.
    #[vocab("concrete")]
    Concrete,
    /// Square glazed ceramic tiles in grout. Wear dirties the grout, dulls
    /// and crazes the glaze, and cracks and chips some tiles.
    #[vocab("tile")]
    Tile,
}

/// The look of a patch of one material, one meter across and repeating
/// seamlessly.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
)]
#[serde(default)]
pub struct SurfaceLook {
    /// What the surface is made of. Required: it has no default.
    pub look: SurfaceKind,
    /// Linear albedo of the clean surface, on average. Omitted takes the
    /// look's own.
    pub color: Option<[f32; 3]>,
    /// How worn and dirty the surface is, in [0, 1]. 0 is new.
    #[asset(default = 0.4)]
    pub wear: f32,
    /// How large the pattern is drawn, from 0.25 to 4 times its usual size.
    /// Whole planks, bricks and threads fit the tile, so it is approximate.
    #[asset(default = 1.0)]
    pub size: f32,
    /// Seed of the pattern; two surfaces with different seeds never repeat
    /// each other.
    pub seed: u32,
}
