//! The shaders an export ships, compiled ahead of time for the player's
//! graphics APIs so the exported app runs with no shader compiler.

use std::fs;
use std::io;
use std::path::Path;

use concinnity_cook::paths::StateTree;
use concinnity_cook::platform::{Platform, PlatformSet};
use concinnity_runtime::WorldPrograms;

/// Compile every engine program for `platforms`, and what `world`'s own programs
/// leave a player to compile, reporting how many artifacts the file holds.
pub(super) fn compile_shipped_shaders(
    platforms: PlatformSet,
    world: &WorldPrograms,
) -> io::Result<Vec<u8>> {
    let platforms: Vec<Platform> = platforms.iter().collect();
    println!(
        "Compiling shaders for {}...",
        platforms
            .iter()
            .map(|p| p.key())
            .collect::<Vec<_>>()
            .join(", ")
    );
    let (bytes, count) = concinnity_runtime::precompile_shipped_shaders(&platforms, world)
        .map_err(|e| io::Error::other(format!("could not compile the shaders: {e}")))?;
    println!("Compiled {count} shader artifacts");
    Ok(bytes)
}

/// Write the compiled shaders, if the export compiled any, into the bundle
/// whose state tree is rooted at `root`.
pub(super) fn write_shipped_shaders(shaders: Option<&[u8]>, root: &Path) -> io::Result<()> {
    let Some(shaders) = shaders else {
        return Ok(());
    };
    let path = StateTree::at(root).shipped_shaders_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, shaders)
}
