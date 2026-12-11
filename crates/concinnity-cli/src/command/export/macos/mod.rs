//! The macOS `.app` export: the bundle, its Info.plist, its icon set and the
//! optional `.dmg`.

use concinnity_cook::paths::StateTree;
use concinnity_host::scratch;
use std::path::Path;
use std::{fs, io};

use super::files::{copy_blobs, copy_tree, make_executable, reset_dir, zip_tree};
use super::meta::{artifact_stem, platform_tag, slug};
use super::shaders::write_shipped_shaders;
use super::{AppMeta, Built, report_export};

// A macOS `.app` bundle: Contents/MacOS/<exe>, Contents/Info.plist, and
// Contents/Resources/{<icon>.icns, data/}. The runtime resolves its state root
// to Contents/Resources (see `concinnity_host::store::paths::tree_for_exe`).
// Optionally zipped and/or wrapped in a `.dmg`.
pub(super) fn export_app(
    built: &Built,
    runtime: &Path,
    out_dir: &Path,
    make_zip: bool,
    make_dmg: bool,
) -> io::Result<()> {
    let meta = &built.meta;
    let slug = slug(&meta.display_name);
    let app_dir = out_dir.join(format!("{slug}.app"));
    reset_dir(&app_dir)?;

    let contents = app_dir.join("Contents");
    let macos_dir = contents.join("MacOS");
    let resources = contents.join("Resources");
    fs::create_dir_all(&macos_dir)?;
    fs::create_dir_all(&resources)?;

    let exe_dst = macos_dir.join(&slug);
    fs::copy(runtime, &exe_dst)?;
    make_executable(&exe_dst)?;

    let blobs = copy_blobs(&built.data_dir, &StateTree::at(&resources).data_dir())?;
    write_shipped_shaders(built.shaders.as_deref(), &resources)?;

    // Build the .icns from the AppConfig's icon, falling back to the bundled
    // engine default so every macOS bundle carries an icon.
    let icon_file = Some(match &meta.icon {
        Some(src) => build_icns(src, &resources, &slug)?,
        None => build_default_icns(&resources, &slug)?,
    });

    fs::write(
        contents.join("Info.plist"),
        info_plist(meta, &slug, icon_file.as_deref()),
    )?;

    report_export(&meta.display_name, &app_dir, blobs);

    let stem = artifact_stem(meta, platform_tag(std::env::consts::OS));
    if make_zip {
        let zip_path = out_dir.join(format!("{stem}.zip"));
        let exe_rel = format!("Contents/MacOS/{slug}");
        zip_tree(&app_dir, &format!("{slug}.app"), Some(&exe_rel), &zip_path)?;
        println!("Wrote {}", zip_path.display());
    }
    if make_dmg {
        let dmg_path = out_dir.join(format!("{stem}.dmg"));
        build_dmg(&app_dir, &slug, &meta.display_name, &dmg_path)?;
        println!("Wrote {}", dmg_path.display());
    }
    Ok(())
}

// Synthesize the macOS Info.plist. The bundle display name comes from
// CFBundleDisplayName, so the `.app` file name can stay a plain slug while
// Finder still shows the real name.
fn info_plist(meta: &AppMeta, exe_name: &str, icon_file: Option<&str>) -> String {
    let icon_entry = match icon_file {
        Some(icon) => format!(
            "\t<key>CFBundleIconFile</key>\n\t<string>{}</string>\n",
            xml_escape(icon)
        ),
        None => String::new(),
    };
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \
         \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n\
         <dict>\n\
         \t<key>CFBundleName</key>\n\t<string>{name}</string>\n\
         \t<key>CFBundleDisplayName</key>\n\t<string>{name}</string>\n\
         \t<key>CFBundleExecutable</key>\n\t<string>{exe}</string>\n\
         \t<key>CFBundleIdentifier</key>\n\t<string>{id}</string>\n\
         \t<key>CFBundleVersion</key>\n\t<string>{ver}</string>\n\
         \t<key>CFBundleShortVersionString</key>\n\t<string>{ver}</string>\n\
         \t<key>CFBundlePackageType</key>\n\t<string>APPL</string>\n\
         \t<key>CFBundleInfoDictionaryVersion</key>\n\t<string>6.0</string>\n\
         {icon}\
         \t<key>LSMinimumSystemVersion</key>\n\t<string>11.0</string>\n\
         \t<key>NSHighResolutionCapable</key>\n\t<true/>\n\
         \t<key>NSPrincipalClass</key>\n\t<string>NSApplication</string>\n\
         </dict>\n\
         </plist>\n",
        name = xml_escape(&meta.display_name),
        exe = xml_escape(exe_name),
        id = xml_escape(&meta.identifier),
        ver = xml_escape(&meta.version),
        icon = icon_entry,
    )
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

// Build `<resources>/<slug>.icns` from a source PNG using the stock macOS tools
// `sips` (resize) and `iconutil` (assemble). Returns the icns file name for the
// Info.plist. Errors if the source is missing or a tool fails.
fn build_icns(src: &Path, resources: &Path, slug: &str) -> io::Result<String> {
    if !src.exists() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("AppConfig icon not found: {}", src.display()),
        ));
    }
    // `iconutil` reads the ladder back out of a directory, and takes the whole
    // tree with it when this returns however it returns.
    let iconset = scratch::Scratch::dir(&format!("{slug}.iconset"))?;
    // The standard iconset ladder: each size at 1x and 2x.
    for size in [16u32, 32, 128, 256, 512] {
        for scale in [1u32, 2] {
            let px = size * scale;
            let suffix = if scale == 2 { "@2x" } else { "" };
            let dst = iconset
                .path()
                .join(format!("icon_{size}x{size}{suffix}.png"));
            run_tool(
                "sips",
                &[
                    "-z",
                    &px.to_string(),
                    &px.to_string(),
                    &src.to_string_lossy(),
                    "--out",
                    &dst.to_string_lossy(),
                ],
            )?;
        }
    }

    let icns_name = format!("{slug}.icns");
    let icns_path = resources.join(&icns_name);
    run_tool(
        "iconutil",
        &[
            "-c",
            "icns",
            &iconset.path().to_string_lossy(),
            "-o",
            &icns_path.to_string_lossy(),
        ],
    )?;
    Ok(icns_name)
}

// The engine's built-in fallback icon (the Concinnity mark on a dark gradient),
// used when the AppConfig asset sets no icon. Baked into the `cn` binary so a
// shipped toolchain, which has no engine source tree, still carries it.
const DEFAULT_ICON_PNG: &[u8] = include_bytes!("default-icon.png");

// Build `<resources>/<slug>.icns` from the bundled default icon. Writes the
// embedded PNG to a scratch file so it flows through the same sips/iconutil
// pipeline as a user-supplied icon.
fn build_default_icns(resources: &Path, slug: &str) -> io::Result<String> {
    let src = scratch::Scratch::file(&format!("{slug}-default-icon.png"));
    fs::write(src.path(), DEFAULT_ICON_PNG)?;
    build_icns(src.path(), resources, slug)
}

// Wrap a `.app` in a compressed `.dmg` via `hdiutil`. The `.app` is staged into
// its own folder first so it lands at the disk image's root (hdiutil's
// -srcfolder makes the folder the volume root).
fn build_dmg(app_dir: &Path, slug: &str, volume_name: &str, dmg_path: &Path) -> io::Result<()> {
    let staging = scratch::Scratch::dir(&format!("{slug}-dmg"))?;
    copy_tree(app_dir, &staging.path().join(format!("{slug}.app")))?;

    if dmg_path.exists() {
        fs::remove_file(dmg_path)?;
    }
    run_tool(
        "hdiutil",
        &[
            "create",
            "-volname",
            volume_name,
            "-srcfolder",
            &staging.path().to_string_lossy(),
            "-ov",
            "-format",
            "UDZO",
            &dmg_path.to_string_lossy(),
        ],
    )?;
    Ok(())
}

// Run an external tool, turning a non-zero exit into an io::Error carrying its
// stderr.
fn run_tool(program: &str, args: &[&str]) -> io::Result<()> {
    let output = std::process::Command::new(program)
        .args(args)
        .output()
        .map_err(|e| io::Error::new(e.kind(), format!("failed to run `{program}`: {e}")))?;
    if output.status.success() {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "`{program}` failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )))
    }
}

#[cfg(test)]
mod tests;
