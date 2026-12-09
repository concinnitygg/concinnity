//! A cooked world's own shader programs, as an export reads them from its blobs.

use concinnity_engine::components::ShaderPrograms;
use concinnity_engine::render::sdf::programs::SdfPrograms;

/// Every compiled shader payload a cooked world carries. An export hands these
/// over so what a player would still compile from them ships compiled.
#[derive(Debug, Default)]
pub struct WorldPrograms {
    /// Each `Shader`'s payload.
    pub shaders: Vec<ShaderPrograms>,
    /// Each `SdfVolume`'s payload.
    pub fields: Vec<WorldField>,
}

/// An `SdfVolume`'s payload, which does not carry the volume's name itself.
#[derive(Debug, PartialEq, Eq)]
pub struct WorldField {
    /// The volume's asset name, for diagnostics.
    pub name: String,
    /// The compiled field.
    pub programs: SdfPrograms,
}
