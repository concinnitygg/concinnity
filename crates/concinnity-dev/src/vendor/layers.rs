//! The graphics debug layer a development run loads: the Khronos Vulkan
//! validation layer, which a debug build turns on, so every checkout and CI
//! validates against the same release rather than whatever a machine installed.

use std::path::{Path, PathBuf};

use super::component::{Component, License, Source};
use super::host::Host;

// The SDK unpacks under a directory named for its release; these paths are
// below it.
const LIBRARY: &str = "x86_64/lib/libVkLayer_khronos_validation.so";
const MANIFEST_DIR: &str = "x86_64/share/vulkan/explicit_layer.d";
const MANIFEST: &str = "x86_64/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json";

/// The Khronos Vulkan validation layer, cut from LunarG's Vulkan SDK.
///
/// LunarG publishes the layer only inside its SDK, so the Linux tarball is cut
/// to the layer, the manifest that names it, and the SDK's license. The
/// manifest finds the library by a path relative to itself, so the two keep the
/// SDK's layout. Windows and macOS ship their SDKs as installers, and their
/// native backends validate with the layers their OS provides.
pub(crate) const VULKAN_VALIDATION: Component = Component {
    name: "vulkan-validation",
    release: "1.4.363.1",
    summary: "the Khronos Vulkan validation layer a debug build loads",
    hosts: &[Host::LinuxX64],
    source: |_| {
        let release = VULKAN_VALIDATION.release;
        Source::Download {
            url: format!(
                "https://sdk.lunarg.com/sdk/download/{release}/linux/vulkansdk-linux-x86_64-{release}.tar.xz"
            ),
            keep: Some(&[LIBRARY, MANIFEST, "LICENSE.txt"]),
        }
    },
    payload: |_| MANIFEST,
    sha256: Some(&[(
        Host::LinuxX64,
        "b7867d8ca658563813af666f34b93db87f1b1c7d9d69d97e924c210c7ba33eb8",
    )]),
    tool: false,
    // The release ships the library unstripped, over 400 MB of it.
    strip: &[LIBRARY],
    runtime: &[],
    notices: &[],
    licenses: &[License {
        name: "Apache-2.0",
        url: "https://github.com/KhronosGroup/Vulkan-ValidationLayers/blob/main/LICENSE.txt",
        agreement: false,
    }],
};

/// The directory holding the validation layer's manifest, when the pinned
/// release for `host` is vendored under `vendor` with its library.
pub(crate) fn manifest_dir(vendor: &Path, host: Host) -> Option<PathBuf> {
    let installed = VULKAN_VALIDATION.install_dir(vendor, host);
    (VULKAN_VALIDATION.installed(vendor, host) && installed.join(LIBRARY).is_file())
        .then(|| installed.join(MANIFEST_DIR))
}

/// `VK_ADD_LAYER_PATH` with `dir` searched first, ahead of what `existing`
/// already named.
pub(crate) fn layer_path(dir: &Path, existing: Option<&std::ffi::OsStr>) -> std::ffi::OsString {
    let others = existing.into_iter().flat_map(std::env::split_paths);
    std::env::join_paths(std::iter::once(dir.to_path_buf()).chain(others))
        .unwrap_or_else(|_| dir.as_os_str().to_os_string())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::vendor::unpack::wanted;

    #[test]
    fn the_sdk_is_cut_to_the_layer_its_manifest_and_license() {
        let Source::Download { keep, .. } = (VULKAN_VALIDATION.source)(Host::LinuxX64) else {
            panic!("the layer is downloaded");
        };
        let release = VULKAN_VALIDATION.release;
        let members = [
            (format!("{release}/{LIBRARY}"), true),
            (format!("{release}/{MANIFEST}"), true),
            (format!("{release}/LICENSE.txt"), true),
            (format!("{release}/x86_64/bin/vkcube"), false),
            (format!("{release}/x86_64/lib/libvulkan.so.1"), false),
        ];
        for (name, want) in members {
            assert_eq!(wanted(keep, &name), want, "{name}");
        }
    }

    #[test]
    fn every_download_is_pinned() {
        for &host in VULKAN_VALIDATION.hosts {
            assert!(
                VULKAN_VALIDATION.pinned_digest(host).is_some(),
                "{}",
                host.slug()
            );
        }
    }

    #[test]
    fn the_layer_is_found_only_with_its_manifest_and_library() {
        let vendor = tempfile::tempdir().unwrap();
        let host = Host::LinuxX64;
        let installed = VULKAN_VALIDATION.install_dir(vendor.path(), host);
        assert_eq!(manifest_dir(vendor.path(), host), None);
        fs::create_dir_all(installed.join(MANIFEST_DIR)).unwrap();
        fs::write(installed.join(MANIFEST), b"{}").unwrap();
        assert_eq!(manifest_dir(vendor.path(), host), None);
        fs::create_dir_all(installed.join("x86_64/lib")).unwrap();
        fs::write(installed.join(LIBRARY), b"").unwrap();
        assert_eq!(
            manifest_dir(vendor.path(), host),
            Some(installed.join(MANIFEST_DIR))
        );
    }

    #[test]
    fn the_vendored_layer_is_searched_before_any_already_named() {
        let dir = Path::new("/vendor/layers");
        assert_eq!(layer_path(dir, None), dir.as_os_str());
        let existing = std::env::join_paths(["/a", "/b"]).unwrap();
        let joined = layer_path(dir, Some(&existing));
        let order: Vec<PathBuf> = std::env::split_paths(&joined).collect();
        assert_eq!(
            order,
            [dir.to_path_buf(), PathBuf::from("/a"), PathBuf::from("/b")]
        );
    }
}
