//! `cn vendor`: the pinned third-party binaries a development run
//! compiles shaders with and loads, and an export ships.
//!
//! A [`Component`] is pinned to one release. Fetching downloads it, checks the
//! archive against its pinned sha256, and unpacks it into
//! `<vendor>/<name>-<version>-<os>-<arch>/`. What no upstream publishes for a
//! host comes from a build the concinnitygg/deps repository released, pinned
//! the same way. Nothing here runs during a Cargo build: a build that reached the network could not build offline, and
//! would pull a dependency past Cargo.lock and cargo-deny.
//!
//! The shader tools in [`tools`] compile the engine's shaders on first use and
//! for an export, and the debug layer in [`layers`] validates a development
//! run's graphics calls. The runtime SDKs in [`sdks`] an app loads when it runs
//! rather than links, and their libraries are staged into one [`runtime`]
//! directory that development runs load from and exports bundle.

mod catalog;
mod command;
mod component;
mod fetch;
mod files;
mod host;
mod install;
mod layers;
mod process;
mod root;
mod runtime;
mod sdks;
mod tools;
mod unpack;

use std::fmt::{self, Display};

pub(crate) use command::{
    VendorRequest, use_staged_runtime, use_vendored_layers, use_vendored_tools, vendor,
};
#[cfg(any(test, not(target_os = "macos")))]
pub(crate) use command::{staged_runtime, vendor_root};
pub(crate) use component::Component;
pub(crate) use host::Host;
pub(crate) use install::{Installed, MissingTool, Vendoring};
// `cn update` unpacks and moves a release into place the same way, and the
// demo is fetched under the same lock.
pub(crate) use files::{lock, staging_dir};
pub(crate) use unpack::{rename, unpack};

/// Every component's name, for the command line to offer.
pub(crate) const NAMES: [&str; 7] = [
    tools::DXC.name,
    tools::TINT.name,
    layers::VULKAN_VALIDATION.name,
    sdks::AGILITY.name,
    sdks::FIDELITYFX.name,
    sdks::XESS.name,
    sdks::STREAMLINE.name,
];

/// Every component, in the order a bare request visits them.
pub(crate) const COMPONENTS: [&Component; 7] = [
    &tools::DXC,
    &tools::TINT,
    &layers::VULKAN_VALIDATION,
    &sdks::AGILITY,
    &sdks::FIDELITYFX,
    &sdks::XESS,
    &sdks::STREAMLINE,
];

/// The component called `name`.
pub(crate) fn find(name: &str) -> Option<&'static Component> {
    COMPONENTS
        .into_iter()
        .find(|component| component.name == name)
}

/// Why a vendoring step stopped, as the message it prints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Failure(pub(crate) String);

impl Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Failure {}

/// A vendoring step's outcome.
pub(crate) type Result<T = ()> = std::result::Result<T, Failure>;

/// A [`Failure`] carrying `message`.
pub(crate) fn fail<T>(message: impl Into<String>) -> Result<T> {
    Err(Failure(message.into()))
}

/// Names what was being done when an error surfaced.
pub(crate) trait Context<T> {
    /// The error, prefixed with `what`.
    fn context(self, what: impl Display) -> Result<T>;
}

impl<T, E: Display> Context<T> for std::result::Result<T, E> {
    fn context(self, what: impl Display) -> Result<T> {
        self.map_err(|e| Failure(format!("{what}: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A pin is a real sha256: 64 lowercase hex digits, and not a placeholder.
    #[test]
    fn every_pinned_digest_is_a_real_sha256() {
        for component in COMPONENTS {
            for (host, digest) in component.sha256.unwrap_or_default() {
                let what = format!("{} {}", component.name, host.slug());
                assert_eq!(digest.len(), 64, "{what}");
                assert!(
                    digest
                        .bytes()
                        .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                    "{what}: {digest}"
                );
                assert!(digest.bytes().any(|b| b != b'0'), "{what} is a placeholder");
            }
        }
    }

    #[test]
    fn names_follow_the_table() {
        let names: Vec<&str> = COMPONENTS.iter().map(|c| c.name).collect();
        assert_eq!(names, NAMES);
        assert!(find("dxc").is_some());
        assert!(find("tint").is_some());
        assert!(find("xess").is_some());
        assert!(find("slang").is_none());
    }
}
