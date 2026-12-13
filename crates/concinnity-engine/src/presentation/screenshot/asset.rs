// The authored screenshot: when in the run, what file, and whether the HUD
// shows in it.

use alloc::string::{String, ToString};

/// Saves the frame drawn at a moment of the run as a PNG image, in a run
/// that takes screenshots.
///
/// The moment is counted on the fixed simulation clock from when the world
/// starts, a benchmark's warm-up included. A camera track, a benchmark's
/// route and anything else driven by that clock is in the same pose at the
/// same moment on every machine, so a screenshot shows the same thing however
/// fast the machine draws. The frame saved is the first one drawn at or after
/// the moment. A moment the run never reaches is reported when the run ends.
///
/// `file` is a relative path under the run's screenshot directory, ending in
/// `.png`. It cannot leave that directory or name a directory: an absolute
/// path, one with a `..` part or a `:`, or one ending in `/` is refused, and
/// so are two screenshots naming the same file.
///
/// ```json
/// ["Screenshot", { "seconds": 25.0, "file": "beach.png", "hud": false }]
/// ```
#[derive(
    Debug,
    Clone,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct Screenshot {
    /// Seconds from the start of the run, on the simulation clock.
    pub seconds: f32,
    /// The image's path under the screenshot directory.
    pub file: String,
    /// Whether the HUD and other UI show in the image.
    #[asset(default = true)]
    pub hud: bool,
}

/// Whether `file` names a file inside the screenshot directory: not empty,
/// not absolute, with no `..` part and no `:` anywhere, and ending in a file
/// name rather than a directory.
pub fn is_contained_file(file: &str) -> bool {
    let mut parts = file.split(['/', '\\']);
    let named = parts
        .next_back()
        .is_some_and(|last| !matches!(last, "" | "." | ".."));
    named
        && !file.starts_with(['/', '\\'])
        && !file.contains(':')
        && !file.split(['/', '\\']).any(|part| part == "..")
}

/// Whether `file` is named as the PNG image a screenshot is saved as: its
/// file name has a stem and ends in `.png`, in either case.
pub fn is_png_file(file: &str) -> bool {
    let name = file.rsplit(['/', '\\']).next().unwrap_or(file);
    name.rsplit_once('.')
        .is_some_and(|(stem, extension)| !stem.is_empty() && extension.eq_ignore_ascii_case("png"))
}

/// `file` as one spelling of the path it names, so two spellings of one file
/// compare equal: `/` between parts, no empty or `.` parts, and lowercase,
/// since the file systems screenshots land on mostly ignore case.
pub fn normal_file(file: &str) -> String {
    let mut normal = String::with_capacity(file.len());
    for part in file
        .split(['/', '\\'])
        .filter(|part| !matches!(*part, "" | "."))
    {
        if !normal.is_empty() {
            normal.push('/');
        }
        normal.extend(part.chars().map(|c| c.to_ascii_lowercase()));
    }
    normal
}

/// The file a capture at `path` is written to for a run whose screenshots go
/// under `dir`: `path` itself when it is absolute, else `path` under `dir`.
pub fn screenshot_path(dir: &str, path: &str) -> String {
    if is_absolute(path) {
        return path.to_string();
    }
    let dir = dir.trim_end_matches(['/', '\\']);
    if dir.is_empty() {
        return path.to_string();
    }
    alloc::format!("{dir}/{path}")
}

// Whether `path` is absolute on any host a run writes on: rooted (`/`, `\\`)
// or led by a drive letter (`C:`).
fn is_absolute(path: &str) -> bool {
    let bytes = path.as_bytes();
    matches!(bytes.first(), Some(b'/' | b'\\'))
        || (bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':')
}

#[cfg(test)]
mod tests {
    use super::*;

    // A relative capture lands under the directory; an absolute one, on any
    // host's form, stays where it says.
    #[test]
    fn a_capture_path_resolves_under_the_screenshot_directory() {
        assert_eq!(
            screenshot_path("screenshots", "benchmark/orbit.png"),
            "screenshots/benchmark/orbit.png"
        );
        assert_eq!(screenshot_path("shots/vk/", "a.png"), "shots/vk/a.png");
        assert_eq!(screenshot_path("", "a.png"), "a.png");
        for absolute in [
            "/tmp/a.png",
            "C:\\out\\a.png",
            "d:/a.png",
            "\\\\host\\a.png",
        ] {
            assert_eq!(screenshot_path("screenshots", absolute), absolute);
        }
    }

    #[test]
    fn a_file_stays_inside_the_screenshot_directory() {
        assert!(is_contained_file("beach.png"));
        assert!(is_contained_file("benchmark/beach.png"));
        assert!(is_contained_file("a..b.png"));
        assert!(is_contained_file("./a/b.png"));
        for escaping in [
            "",
            ".",
            "shots/",
            "shots/.",
            "/tmp/a.png",
            "\\\\host\\a.png",
            "C:/a.png",
            "a.png:stream",
            "../a.png",
            "a/../../b.png",
            "a\\..\\b.png",
        ] {
            assert!(!is_contained_file(escaping), "{escaping}");
        }
    }

    #[test]
    fn a_screenshot_is_named_as_a_png() {
        for png in ["beach.png", "shots/Beach.PNG", "a.b.png"] {
            assert!(is_png_file(png), "{png}");
        }
        for other in [
            "beach",
            "beach.jpg",
            "beach.png.sh",
            "shots.png/beach",
            "png",
            ".png",
            "shots/.png",
            "shots\\.PNG",
        ] {
            assert!(!is_png_file(other), "{other}");
        }
    }

    #[test]
    fn spellings_of_one_file_normalize_alike() {
        assert_eq!(normal_file("./Shots\\a.png"), "shots/a.png");
        assert_eq!(normal_file("shots//./A.PNG"), "shots/a.png");
        assert_ne!(normal_file("shots/a.png"), normal_file("a.png"));
    }

    #[test]
    fn a_bare_screenshot_shows_the_hud() {
        let shot: Screenshot =
            crate::test_support::from_json(r#"{"seconds": 3.0, "file": "a.png"}"#);
        assert!(shot.hud);
        assert_eq!(shot.seconds, 3.0);
    }
}
