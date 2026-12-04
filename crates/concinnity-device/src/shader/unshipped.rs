//! The shipped-shader loading of a build with no backend, which has no engine
//! programs to load.

use std::path::Path;

/// Load the engine shader artifacts an export shipped at `path`. A build with
/// no backend has no programs to load them for, so this does nothing.
pub fn use_shipped_shaders(_path: &Path) {}

/// Load the engine shader artifacts an export shipped, handed over as bytes. A
/// build with no backend has no programs to load them for, so this does
/// nothing.
pub fn use_shipped_shader_bytes(_bytes: &[u8]) {}
