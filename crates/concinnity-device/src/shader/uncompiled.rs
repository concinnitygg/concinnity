//! The shipped-shader compile of a build with no native backend, which has no
//! shader compiler to call.

use concinnity_core::platform::Platform;

/// Compile every engine program for `platforms` into the file an export ships.
///
/// # Errors
///
/// Always: a build with no native backend compiles no programs.
pub fn precompile_shipped_shaders(_platforms: &[Platform]) -> Result<(Vec<u8>, usize), String> {
    Err("this build has no native graphics backend".to_string())
}
