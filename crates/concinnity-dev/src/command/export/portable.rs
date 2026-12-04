//! The folder bundle every host but macOS exports: the renamed player and the
//! runtime libraries it loads beside the application's `data/`, zipped.

use concinnity_cook::paths::StateTree;
use concinnity_cook::platform::{Platform, PlatformSet};
use std::path::Path;
use std::{fs, io};

use super::files::{copy_blobs, copy_tree, make_executable, reset_dir, zip_tree};
use super::meta::{artifact_stem, platform_tag, slug};
use super::runtime::exe_file_name;
use super::shaders::write_shipped_shaders;
use super::{Built, report_export};

// A folder bundle (Windows / Linux): the renamed player beside `data/`, then a
// zip of that folder. `runtime_platforms` are the player's stamped shader
// platforms (None when unstamped), used to decide which native sidecars belong
// beside it.
pub(super) fn export_folder(
    built: &Built,
    runtime: &Path,
    runtime_platforms: Option<PlatformSet>,
    out_dir: &Path,
    make_zip: bool,
) -> io::Result<()> {
    let meta = &built.meta;
    let slug = slug(&meta.display_name);
    let bundle_dir = out_dir.join(&slug);
    reset_dir(&bundle_dir)?;

    let exe_name = exe_file_name(&slug);
    let exe_dst = bundle_dir.join(&exe_name);
    fs::copy(runtime, &exe_dst)?;
    make_executable(&exe_dst)?;
    let runtime_libraries = crate::vendor::staged_runtime();
    if runtime_libraries.is_none() && cfg!(windows) {
        let searched = crate::vendor::vendor_root().map_or_else(
            || "no vendor directory".to_string(),
            |dir| dir.display().to_string(),
        );
        println!(
            "note: no runtime SDKs are staged in {searched}, so the export runs without \
             DLSS, FSR or XeSS; `concinnity vendor` fetches them"
        );
    }
    copy_runtime_sidecars(runtime_libraries.as_deref(), runtime_platforms, &bundle_dir)?;

    let blobs = copy_blobs(&built.data_dir, &StateTree::at(&bundle_dir).data_dir())?;
    write_shipped_shaders(&built.shaders, &bundle_dir)?;
    report_export(&meta.display_name, &bundle_dir, blobs);

    if make_zip {
        let stem = artifact_stem(meta, platform_tag(std::env::consts::OS));
        let zip_path = out_dir.join(format!("{stem}.zip"));
        zip_tree(&bundle_dir, &slug, Some(&exe_name), &zip_path)?;
        println!("Wrote {}", zip_path.display());
    }
    Ok(())
}

// Copy the vendored runtime libraries into the bundle beside the exe, so the
// bundle carries the upscalers and the Agility runtime the player loads, and
// their license notices under `licenses/`. They come from `runtime_libraries`,
// the runtime directory `concinnity vendor` staged (`None` when nothing is
// staged, as on macOS and Linux, which load none).
// The Agility SDK's `D3D12/` goes in only for a player that renders with
// DirectX (or is unstamped, so unknown): a Vulkan or Metal player never opens it.
pub(super) fn copy_runtime_sidecars(
    runtime_libraries: Option<&Path>,
    runtime_platforms: Option<PlatformSet>,
    dest_dir: &Path,
) -> io::Result<()> {
    let Some(src_dir) = runtime_libraries else {
        return Ok(());
    };
    for entry in fs::read_dir(src_dir)? {
        let path = entry?.path();
        if path.is_file()
            && let Some(name) = path.file_name()
        {
            fs::copy(&path, dest_dir.join(name))?;
        }
    }
    let licenses = src_dir.join("licenses");
    if licenses.is_dir() {
        copy_tree(&licenses, &dest_dir.join("licenses"))?;
    }
    if runtime_wants_d3d12(runtime_platforms) {
        let d3d12 = src_dir.join("D3D12");
        if d3d12.is_dir() {
            copy_tree(&d3d12, &dest_dir.join("D3D12"))?;
        }
    }
    Ok(())
}

// Whether a player with the given stamped platforms references the `D3D12/`
// Agility runtime: one carrying DirectX does, a Vulkan or Metal player never
// does, and an unstamped (unknown) runtime is treated as maybe-DX so nothing it
// needs is dropped.
pub(super) fn runtime_wants_d3d12(runtime_platforms: Option<PlatformSet>) -> bool {
    runtime_platforms.is_none_or(|set| set.contains(Platform::DirectX))
}
