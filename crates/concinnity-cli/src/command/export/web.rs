//! A web export: the prebuilt browser player (the page, its loader script and
//! the wasm-bindgen module) beside the application's `data/`, its blobs and
//! its engine shaders compiled to WGSL. Any static web server can host the
//! folder; `cn run --platform web` serves one locally.
//!
//! The player ships as a `web-player` folder beside the `cn`
//! executable, the way the `concinnity` player does for a native export.

use std::path::{Path, PathBuf};
use std::{fs, io};

use concinnity_cook::paths::StateTree;
use concinnity_cook::platform::{Platform, PlatformSet};

use super::files::{copy_blobs, reset_dir, zip_tree};
use super::meta::{artifact_stem, slug};
use super::runtime::verify_runtime_shader_stamp;
use super::shaders::write_shipped_shaders;
use super::{AppChoice, Built, build_app, report_export};

// The folder beside the `cn` executable that holds the browser player.
const PLAYER_DIR: &str = "web-player";

// The wasm-bindgen module, which carries the player's shader stamp.
const MODULE: &str = "concinnity_web_bg.wasm";

// How to rebuild the browser player to match this `cn`.
const REBUILD_WEB_PLAYER: &str = "Build the web player from the same source as `cn`, as \
                       crates/concinnity-web/README.md describes.";

// Every file of the browser player: the page, its loader, and the module with
// its JavaScript bindings.
const PLAYER_FILES: [&str; 4] = ["index.html", "player.js", "concinnity_web.js", MODULE];

/// A finished web export.
pub(super) struct WebExport {
    /// The folder the page is in.
    pub(super) folder: PathBuf,
    /// The name its archive carries.
    pub(super) stem: String,
}

/// Export `app` for the web into `out_dir`, zipped too when `make_zip`.
pub(super) fn export(app: &AppChoice<'_>, out_dir: &Path, make_zip: bool) -> io::Result<WebExport> {
    let player = player_dir()?;
    let module = player.join(MODULE);
    verify_runtime_shader_stamp(
        &fs::read(&module)?,
        &module,
        concinnity_runtime::SHIPPED_SHADER_STAMP,
        REBUILD_WEB_PLAYER,
    )?;

    let built = build_app(app, PlatformSet::single(Platform::WebGpu))?;
    app.status.running("Packaging", None);
    let folder = write_bundle(&built, &player, out_dir, make_zip)?;
    let stem = artifact_stem(&built.meta, "web");
    Ok(WebExport { folder, stem })
}

// The page for `built` in a folder under `out_dir`: the player's files in
// `player`, then the application's data, zipped beside it when `make_zip`.
fn write_bundle(
    built: &Built,
    player: &Path,
    out_dir: &Path,
    make_zip: bool,
) -> io::Result<PathBuf> {
    fs::create_dir_all(out_dir)?;
    let name = slug(&built.meta.display_name);
    let top = format!("{name}-web");
    let bundle = out_dir.join(&top);
    reset_dir(&bundle)?;
    for file in PLAYER_FILES {
        fs::copy(player.join(file), bundle.join(file))?;
    }
    let blobs = copy_blobs(&built.data_dir, &StateTree::at(&bundle).data_dir())?;
    write_shipped_shaders(built.shaders.as_deref(), &bundle)?;
    report_export(&built.meta.display_name, &bundle, blobs);

    if make_zip {
        let zip_path = out_dir.join(format!("{}.zip", artifact_stem(&built.meta, "web")));
        zip_tree(&bundle, &top, None, &zip_path)?;
        println!("Wrote {}", zip_path.display());
    }
    Ok(bundle)
}

// The browser player that ships with this `cn`, refused when any file is missing.
fn player_dir() -> io::Result<PathBuf> {
    let dir = crate::release_files::find(PLAYER_DIR)?;
    let missing = missing_files(&dir);
    if missing.is_empty() {
        return Ok(dir);
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "the browser player is incomplete at {}: no {} -- it must sit beside the \
             `cn` executable, and an installed `cn` does not bring one yet \
             (in a checkout, build it as crates/concinnity-web/README.md describes)",
            dir.display(),
            missing.join(", ")
        ),
    ))
}

// The player files `dir` lacks.
fn missing_files(dir: &Path) -> Vec<&'static str> {
    PLAYER_FILES
        .into_iter()
        .filter(|file| !dir.join(file).is_file())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_player_folder_lacking_files_names_them() {
        let tree = concinnity_testing::TempTree::new();
        assert_eq!(missing_files(tree.path()), PLAYER_FILES);
        tree.write("index.html", b"");
        tree.write(MODULE, b"");
        assert_eq!(
            missing_files(tree.path()),
            ["player.js", "concinnity_web.js"]
        );
        tree.write("player.js", b"");
        tree.write("concinnity_web.js", b"");
        assert!(missing_files(tree.path()).is_empty());
    }

    // The bundle is the player's files and the application's data, the blobs
    // and shaders where the page fetches them, with a zip beside it.
    #[test]
    fn the_bundle_holds_the_page_and_its_data() {
        let tree = concinnity_testing::TempTree::new();
        for file in PLAYER_FILES {
            tree.write(&format!("player/{file}"), file.as_bytes());
        }
        tree.write("data/0", b"blob0");
        let mut built = super::super::tests::built_my_game(tree.join("data"));
        built.shaders = Some(b"wgsl".to_vec());
        let bundle = write_bundle(&built, &tree.join("player"), &tree.join("out"), true).unwrap();

        assert_eq!(bundle, tree.join("out/My-Game-web"));
        for file in PLAYER_FILES {
            assert_eq!(fs::read(bundle.join(file)).unwrap(), file.as_bytes());
        }
        assert_eq!(fs::read(bundle.join("data/0")).unwrap(), b"blob0");
        assert_eq!(fs::read(bundle.join("data/shaders")).unwrap(), b"wgsl");
        assert!(tree.join("out/My-Game-1.0.0-web.zip").exists());
    }
}
