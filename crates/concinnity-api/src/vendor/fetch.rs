//! Downloading a pinned release and unpacking it.
//!
//! A downloaded archive is checked against its pinned sha256 before it is
//! unpacked, so a release re-tagged in place fails the fetch rather than
//! reaching a build or an app.

use std::path::{Path, PathBuf};

use super::component::{Component, Source};
use super::files::lock;
use super::host::Host;
use super::{Context, Failure, Result, fail, process, unpack};
use crate::download::{Received, get_reporting, sha256_hex};

/// What a fetch reports as it goes.
#[derive(Debug)]
pub(crate) enum Note<'a> {
    /// The pinned release was installed already.
    Present {
        dir: &'a Path,
    },
    Downloading {
        url: &'a str,
    },
    Received(Received),
    /// The archive matched its pin, and is being unpacked.
    Unpacking {
        bytes: u64,
        digest: &'a str,
        pinned: bool,
    },
    /// A library keeps its debug information, since it could not be stripped.
    Unstripped {
        library: &'a str,
        why: &'a Failure,
    },
    Installed {
        dir: &'a Path,
    },
}

/// Download `component`'s release for `host` and install it under `vendor`,
/// unless it is installed already and `force` is off, telling `note` how it
/// goes. Returns its directory. A fetch of the same release by another thread
/// or process is waited for.
///
/// # Errors
///
/// When the download fails, the archive does not match its pinned sha256, or
/// it does not hold the payload.
pub(crate) fn fetch(
    component: &Component,
    host: Host,
    vendor: &Path,
    force: bool,
    note: &mut dyn FnMut(Note<'_>),
) -> Result<PathBuf> {
    let Source { url, keep } = (component.source)(host);
    let target = component.install_dir(vendor, host);
    let lock_file = vendor.join(format!(".{}-{}.lock", component.name, host.slug()));
    let _held = lock(&lock_file).context("lock")?;
    if component.installed(vendor, host) && !force {
        note(Note::Present { dir: &target });
        return Ok(target);
    }

    note(Note::Downloading { url: &url });
    let archive = get_reporting(&url, &mut |received| note(Note::Received(received)))
        .map_err(|e| Failure(e.to_string()))?;
    let digest = sha256_hex(&archive);
    if let Some(reason) = digest_error(component.sha256, host, &digest) {
        return fail(format!("{url}: {reason}"));
    }
    note(Note::Unpacking {
        bytes: archive.len() as u64,
        digest: &digest,
        pinned: component.sha256.is_some(),
    });

    unpack(&archive, &url, (component.payload)(host), &target, keep)?;
    for library in component.strip {
        if let Err(why) = process::strip_debug(&target.join(library)) {
            note(Note::Unstripped { library, why: &why });
        }
    }
    note(Note::Installed { dir: &target });
    Ok(target)
}

/// Why `digest` is not the archive `host` was pinned to, or `None` if it is.
fn digest_error(pins: Option<&[(Host, &str)]>, host: Host, digest: &str) -> Option<String> {
    let pins = pins?;
    match pins.iter().find(|(pinned, _)| *pinned == host) {
        None => Some(format!(
            "no pinned sha256 for {}; add one before fetching it",
            host.slug()
        )),
        Some((_, expected)) if *expected != digest => Some(format!(
            "sha256 {digest} does not match the pinned {expected}"
        )),
        Some(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_digest_gate_refuses_what_the_pin_does_not_name() {
        let a = "a".repeat(64);
        let b = "b".repeat(64);
        let pins: &[(Host, &str)] = &[(Host::LinuxX64, &a)];
        assert_eq!(digest_error(None, Host::LinuxX64, &b), None);
        assert_eq!(digest_error(Some(pins), Host::LinuxX64, &a), None);
        assert!(
            digest_error(Some(pins), Host::LinuxX64, &b)
                .is_some_and(|reason| reason.contains("does not match the pinned"))
        );
        assert!(
            digest_error(Some(pins), Host::MacosArm64, &a)
                .is_some_and(|reason| reason.contains("no pinned sha256"))
        );
    }
}
