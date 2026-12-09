//! The shipped-shader compile of a build with no native backend, which has no
//! shader compiler to call.

use concinnity_core::platform::Platform;

use super::world_programs::WorldPrograms;

/// Compile every engine program for `platforms`, and what `world` leaves a
/// player to compile, into the file an export ships.
///
/// # Errors
///
/// Always: a build with no native backend compiles no programs.
pub fn precompile_shipped_shaders(
    _platforms: &[Platform],
    _world: &WorldPrograms,
) -> Result<(Vec<u8>, usize), String> {
    Err("this build has no native graphics backend".to_string())
}
