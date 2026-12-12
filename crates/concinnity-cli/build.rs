//! Resolve the rendering backends and expose one cfg per backend the crate
//! gates on (`backend_metal` / `backend_dx` / `backend_vk` / `backend_webgpu`),
//! via the shared `concinnity-toolchain` helper's `setup_graphics_backends`.
//!
//! Also stamps the version this build reports: `cn version` and `cn --version`
//! read the commit and date baked in here.
//!
//! And gathers the UI's files for the server to serve, gzipped: the built UI in
//! `ui/dist` (written there by the app in `apps/web`), or the placeholder page
//! when the checkout has none.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use concinnity_toolchain::{emit_version_stamp, setup_graphics_backends};
use flate2::Compression;
use flate2::write::GzEncoder;

fn main() {
    setup_graphics_backends();
    emit_version_stamp();
    embed_ui();
}

#[expect(
    clippy::disallowed_methods,
    reason = "cargo hands a build script its output folder in the environment"
)]
fn embed_ui() {
    let ui = Path::new("ui");
    let dist = ui.join("dist");
    // A missing path would rerun this script on every build, so a checkout
    // without the built UI watches the folder it appears in.
    let root = if dist.is_dir() {
        println!("cargo:rerun-if-changed={}", dist.display());
        dist
    } else {
        println!("cargo:rerun-if-changed={}", ui.display());
        ui.join("placeholder")
    };
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let zipped = out.join("ui");
    std::fs::create_dir_all(&zipped).expect("make the folder for the gzipped UI");

    let mut files = Vec::new();
    gather(&root, &root, &mut files);
    files.sort();
    let mut table = String::from("&[\n");
    for (index, (served, source)) in files.iter().enumerate() {
        let bytes = std::fs::read(source).expect("read a UI file");
        let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
        encoder.write_all(&bytes).expect("gzip a UI file");
        let gzipped = zipped.join(format!("{index}.gz"));
        std::fs::write(&gzipped, encoder.finish().expect("gzip a UI file"))
            .expect("write a gzipped UI file");
        writeln!(
            table,
            "    ({served:?}, include_bytes!({:?})),",
            gzipped.display().to_string()
        )
        .expect("write to a string");
    }
    table.push(']');
    std::fs::write(out.join("ui_files.rs"), table).expect("write the UI's file table");
}

// Every file under `dir`, as the path the server serves it at under `root`.
fn gather(root: &Path, dir: &Path, files: &mut Vec<(String, PathBuf)>) {
    for entry in std::fs::read_dir(dir).expect("read a UI folder") {
        let path = entry.expect("read a UI folder").path();
        if path.is_dir() {
            gather(root, &path, files);
        } else {
            let relative = path.strip_prefix(root).expect("under the UI's root");
            let served = relative
                .components()
                .map(|part| part.as_os_str().to_string_lossy())
                .fold(String::new(), |served, part| served + "/" + &part);
            files.push((served, path));
        }
    }
}
