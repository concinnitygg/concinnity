//! The shipped-shader entry points of a build with no backend, which has no
//! engine programs to load or compile.

use concinnity_core::platform::Platform;
use std::path::Path;

/// Load the engine shader artifacts an export shipped at `path`. A build with
/// no backend has no programs to load them for, so this does nothing.
pub fn use_shipped_shaders(_path: &Path) {}

/// Compile every engine program for `platforms` into the file an export ships.
///
/// # Errors
///
/// Always: a build with no backend compiles no programs.
pub fn precompile_shipped_shaders(_platforms: &[Platform]) -> Result<(Vec<u8>, usize), String> {
    Err("this build has no graphics backend".to_string())
}
