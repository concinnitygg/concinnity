use std::fs;
use std::io;

use super::super::AppMeta;
use super::super::meta::{artifact_stem, platform_tag};
use super::super::tests::built_my_game;
use super::*;

#[test]
fn info_plist_has_required_keys_and_escapes() {
    let meta = AppMeta {
        display_name: "Tom & Jerry".to_string(),
        identifier: "gg.studio.tj".to_string(),
        version: "1.0".to_string(),
        icon: None,
    };
    let plist = info_plist(&meta, "tj", Some("tj.icns"));
    assert!(plist.contains("<key>CFBundleExecutable</key>\n\t<string>tj</string>"));
    assert!(plist.contains("<key>CFBundleIdentifier</key>\n\t<string>gg.studio.tj</string>"));
    assert!(plist.contains("<key>CFBundleShortVersionString</key>\n\t<string>1.0</string>"));
    assert!(plist.contains("<key>CFBundleIconFile</key>\n\t<string>tj.icns</string>"));
    // The `&` in the display name is XML-escaped.
    assert!(plist.contains("Tom &amp; Jerry"));
    assert!(!plist.contains("Tom & Jerry"));

    // Without an icon there is no CFBundleIconFile key.
    let plist = info_plist(&meta, "tj", None);
    assert!(!plist.contains("CFBundleIconFile"));
}

#[test]
fn default_icon_is_a_nonempty_png() {
    // The bundled fallback must be a real PNG so sips can rasterize it into
    // the iconset ladder; a missing/corrupt file would fail every export
    // without an AppConfig icon.
    assert!(DEFAULT_ICON_PNG.len() > 1024);
    assert_eq!(&DEFAULT_ICON_PNG[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn xml_escape_escapes_every_entity() {
    assert_eq!(
        xml_escape(r#"<a href="x">Tom & Jerry's</a>"#),
        "&lt;a href=&quot;x&quot;&gt;Tom &amp; Jerry&apos;s&lt;/a&gt;"
    );
    assert_eq!(xml_escape("plain"), "plain");
}

#[test]
fn build_icns_rejects_a_missing_source_before_running_tools() {
    let tmp = tempfile::tempdir().unwrap();
    let err = build_icns(&tmp.path().join("missing.png"), tmp.path(), "slug").unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::NotFound);
}

#[test]
fn run_tool_reports_success_failure_and_missing() {
    // A tool that exits 0 succeeds; a non-zero exit is surfaced as an error
    // naming the tool. `true`/`false` are not reliably on PATH on Windows
    // (they exist only under a Unix shell), so drive the exit code through
    // the platform shell, which always resolves.
    #[cfg(windows)]
    {
        run_tool("cmd", &["/C", "exit 0"]).unwrap();
        let err = run_tool("cmd", &["/C", "exit 1"]).unwrap_err();
        assert!(err.to_string().contains("cmd"), "got: {err}");
    }
    #[cfg(not(windows))]
    {
        run_tool("true", &[]).unwrap();
        let err = run_tool("false", &[]).unwrap_err();
        assert!(err.to_string().contains("false"), "got: {err}");
    }
    // A missing program is surfaced as an error rather than a panic. How
    // it is reported is platform-dependent: some spawn paths fail to spawn
    // (ErrorKind::NotFound -> "failed to run"), others run and exit non-zero
    // (127 -> "`prog` failed"). Both name the tool, so assert on that.
    let err = run_tool("cn-nonexistent-tool-xyz", &[]).unwrap_err();
    assert!(
        err.to_string().contains("cn-nonexistent-tool-xyz"),
        "got: {err}"
    );
}

// The full `.app` assembly, including the bundled default `.icns` icon
// ladder (sips + iconutil).
#[test]
fn export_builds_an_app_bundle_with_the_default_icon() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    fs::create_dir_all(&data).unwrap();
    fs::write(data.join("0"), b"blob0").unwrap();

    let runtime = tmp.path().join("concinnity-player");
    fs::write(&runtime, b"runtime-bin").unwrap();

    let out = tmp.path().join("out");
    fs::create_dir_all(&out).unwrap();

    // No AppConfig icon -> the bundled default flows through the icon
    // pipeline. make_zip on, make_dmg off (dmg needs a slow hdiutil).
    let built = built_my_game(data);
    export_app(&built, &runtime, &out, true, false).unwrap();

    let app = out.join("My-Game.app");
    assert!(app.join("Contents/MacOS/My-Game").exists(), "exe missing");
    // The blobs and the shaders share `data/` under the bundle's resources.
    let data_dir = app.join("Contents/Resources/data");
    assert_eq!(fs::read(data_dir.join("0")).unwrap(), b"blob0");
    assert_eq!(fs::read(data_dir.join("shaders")).unwrap(), b"shaders");
    assert!(
        app.join("Contents/Resources/My-Game.icns").exists(),
        "icns missing"
    );

    let plist = fs::read_to_string(app.join("Contents/Info.plist")).unwrap();
    assert!(plist.contains("<string>My-Game.icns</string>"));
    assert!(plist.contains("gg.studio.mg"));

    let stem = artifact_stem(&built.meta, platform_tag(std::env::consts::OS));
    assert!(out.join(format!("{stem}.zip")).exists(), "zip missing");
}

// The icon ladder rasterizes a real PNG into an `.icns` via sips + iconutil.
#[test]
fn build_icns_produces_an_icns_from_a_valid_png() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("icon.png");
    fs::write(&src, DEFAULT_ICON_PNG).unwrap();
    let resources = tmp.path().join("Resources");
    fs::create_dir_all(&resources).unwrap();

    let name = build_icns(&src, &resources, "app").unwrap();
    assert_eq!(name, "app.icns");
    assert!(resources.join("app.icns").exists());
}
