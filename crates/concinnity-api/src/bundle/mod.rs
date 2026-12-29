//! `cn export`: package one application for distribution. Builds it (reusing
//! the normal build cache), then assembles a self-contained bundle: the
//! runtime player executable beside the application's `data/`, which holds its
//! compiled blobs and the shaders compiled ahead of time, in a flat
//! layout the shipped runtime resolves relative to its own executable. On macOS
//! the bundle is a proper `.app` (optionally wrapped in a `.dmg`); elsewhere it
//! is a folder. The result is archived to a `.zip` by default.
//!
//! The player is the prebuilt `concinnity` binary that ships beside the
//! exporting executable; export copies it rather than compiling, so a user
//! needs no build toolchain and no engine source. Because the runtime is a
//! single compiled binary, a bundle targets exactly the platform this `cn` was
//! built for (host-only for now; see the --platform check).

mod files;
#[cfg(target_os = "macos")]
mod macos;
mod meta;
#[cfg(any(test, not(target_os = "macos")))]
mod portable;
mod runtime;
mod shaders;
#[cfg(test)]
mod tests;
mod web;
mod world_programs;

use concinnity_cook::authoring::world::WorldSource;
use concinnity_cook::platform::PlatformSet;
use std::path::{Path, PathBuf};
use std::{fs, io};

use crate::project::Target;
use crate::status::Reporter;

pub(crate) use meta::slug;
use meta::{artifact_stem, platform_tag, world_app_meta};
use runtime::{
    Destination, REBUILD_NATIVE_PLAYER, export_destination, read_runtime_platforms,
    runtime_binary_path, verify_runtime_backend, verify_runtime_shader_stamp,
};
use shaders::compile_shipped_shaders;
use world_programs::read_world_programs;

// Resolved naming/metadata for the exported app.
struct AppMeta {
    // Display name (window title, macOS bundle display name); may contain spaces.
    display_name: String,
    // Reverse-DNS bundle identifier (macOS CFBundleIdentifier).
    #[cfg_attr(
        not(any(test, target_os = "macos")),
        expect(dead_code, reason = "only the macOS bundle carries an identifier")
    )]
    identifier: String,
    // Version string (macOS CFBundle[Short]Version).
    version: String,
    // Source icon path, resolved under its file's root, if the AppConfig asset
    // set one.
    icon: Option<PathBuf>,
}

/// How an exported bundle is written to the output directory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BundleFormat {
    /// The bundle archived to a `.zip`.
    #[default]
    Zip,
    /// The bundle left as a plain directory.
    Dir,
}

impl BundleFormat {
    pub(crate) const ALL: [Self; 2] = [Self::Zip, Self::Dir];

    /// The format's name, as `--format` takes it.
    pub(crate) fn key(self) -> &'static str {
        match self {
            Self::Zip => "zip",
            Self::Dir => "dir",
        }
    }
}

/// What [`export`] packages and where it writes the result.
#[derive(Clone, Debug, Default)]
pub struct ExportOptions<'a> {
    /// The file to build: the one `-f` names, else the application.
    pub target: Target<'a>,
    /// Overrides the application name the `AppConfig` declares.
    pub name: Option<String>,
    /// Overrides the application version the `AppConfig` declares.
    pub version: Option<String>,
    /// The target platform; must name this host when set.
    pub platform: Option<String>,
    /// The output directory.
    pub out: String,
    /// Whether the bundle is zipped or left as a directory.
    pub format: BundleFormat,
    /// Also wrap the `.app` in a `.dmg` (macOS only).
    pub dmg: bool,
    /// Ship no precompiled shaders, leaving a native player to compile them.
    /// The browser player has no compiler, so a web export refuses this.
    pub no_shaders: bool,
    /// Told what the export is doing as it goes.
    pub status: Reporter,
}

/// Package a built application into a distributable bundle: the player and the
/// application's data, written to `options.out` as a zip or a directory. Returns
/// the name its archives carry: the app's name, its version and the platform.
///
/// # Errors
///
/// When there is no such application, it does not cook, or the bundle cannot be
/// written.
pub fn export(options: &ExportOptions<'_>) -> io::Result<String> {
    let ExportOptions {
        target,
        name,
        version,
        platform,
        out,
        format,
        dmg,
        no_shaders,
        status,
    } = options;
    let app = AppChoice {
        target,
        name: name.as_deref(),
        version: version.as_deref(),
        shaders: !*no_shaders,
        status,
    };
    let out_dir = Path::new(out);
    let make_zip = *format == BundleFormat::Zip;
    let dmg = *dmg;
    let destination = export_destination(platform.as_deref())?;
    if dmg && destination == Destination::Web {
        return Err(dmg_unsupported());
    }
    if *no_shaders && destination == Destination::Web {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "--no-shaders cannot export for the web: the browser player has no shader compiler",
        ));
    }
    match destination {
        Destination::Web => web::export(&app, out_dir, make_zip).map(|web| web.stem),
        Destination::Host => export_native(&app, out_dir, make_zip, dmg),
    }
}

/// Export `target` for the web into a folder under `out_dir`, unzipped, and
/// return that folder.
///
/// # Errors
///
/// When there is no such application, it does not cook, or the folder cannot be
/// written.
pub fn export_web_folder(target: &Target<'_>, out_dir: &Path) -> io::Result<PathBuf> {
    let app = AppChoice {
        target,
        name: None,
        version: None,
        shaders: true,
        status: &Reporter::none(),
    };
    web::export(&app, out_dir, false).map(|web| web.folder)
}

// The application an export builds, the name and version overrides, and
// whether its shaders are precompiled, and where its progress is reported.
struct AppChoice<'a> {
    target: &'a Target<'a>,
    name: Option<&'a str>,
    version: Option<&'a str>,
    shaders: bool,
    status: &'a Reporter,
}

// What building an application for an export produced.
struct Built {
    meta: AppMeta,
    // The project's data directory, holding the built blobs.
    data_dir: PathBuf,
    // The shaders compiled for the player's platforms, unless the export skipped them.
    shaders: Option<Vec<u8>>,
}

// Build `app` like `cn cook` (validating, compiling, writing the blobs and
// cook-lock.json, reusing the build cache) for `targets`, compile the shaders a
// player needs for them, and read the application's metadata.
fn build_app(app: &AppChoice<'_>, targets: PlatformSet) -> io::Result<Built> {
    let world_path = app.target.resolve()?;
    crate::authoring::build_world_file_for(&world_path, targets, app.status)?;
    let data_dir = crate::project::data_dir().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "no project state directory to read the built blobs from",
        )
    })?;
    let shaders = if app.shaders {
        app.status.running("Compiling shaders", None);
        Some(compile_shipped_shaders(
            targets,
            &read_world_programs(&data_dir)?,
        )?)
    } else {
        None
    };

    let content = fs::read_to_string(&world_path)?;
    let root = crate::project::root();
    let meta = world_app_meta(
        WorldSource::file(&content, &world_path, root.as_ref()),
        app.name,
        app.version,
    )?;
    Ok(Built {
        meta,
        data_dir,
        shaders,
    })
}

// Export for this machine: the native player beside the application's data.
fn export_native(
    app: &AppChoice<'_>,
    out_dir: &Path,
    make_zip: bool,
    dmg: bool,
) -> io::Result<String> {
    #[cfg(not(target_os = "macos"))]
    if dmg {
        return Err(dmg_unsupported());
    }
    // Fail fast, before building, on the things export cannot recover from: a
    // missing runtime player, a runtime rendering with a backend this `cn`
    // cannot cook blobs for, and one that would refuse the shaders this `cn`
    // compiles.
    let runtime = runtime_binary_path()?;
    let runtime_bytes = fs::read(&runtime)?;
    let runtime_platforms = read_runtime_platforms(&runtime_bytes, &runtime)?;
    verify_runtime_shader_stamp(
        &runtime_bytes,
        &runtime,
        concinnity_runtime::SHIPPED_SHADER_STAMP,
        REBUILD_NATIVE_PLAYER,
    )?;
    drop(runtime_bytes);
    let targets = verify_runtime_backend(runtime_platforms, crate::cook_targets())?;

    let built = build_app(app, targets)?;
    app.status.running("Packaging", None);
    fs::create_dir_all(out_dir)?;
    #[cfg(target_os = "macos")]
    macos::export_app(&built, &runtime, out_dir, make_zip, dmg)?;
    #[cfg(not(target_os = "macos"))]
    portable::export_folder(&built, &runtime, runtime_platforms, out_dir, make_zip)?;
    Ok(artifact_stem(
        &built.meta,
        platform_tag(std::env::consts::OS),
    ))
}

fn dmg_unsupported() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "--dmg is only available when exporting for macOS on macOS",
    )
}

// Announce the finished bundle. `copy_blobs` has already refused a build that
// produced none, so the count here is always at least one.
fn report_export(display_name: &str, bundle: &Path, blobs: usize) {
    println!(
        "Exported \"{}\" -> {} ({} blob{})",
        display_name,
        bundle.display(),
        blobs,
        if blobs == 1 { "" } else { "s" },
    );
}
