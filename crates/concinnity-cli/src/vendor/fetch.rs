//! Downloading a pinned release and unpacking it.
//!
//! A downloaded archive is checked against its pinned sha256 before it is
//! unpacked, so a release re-tagged in place fails the fetch rather than
//! reaching a build or an app.

use std::path::{Path, PathBuf};

use super::component::{Component, Source};
use super::files::file_name;
use super::host::Host;
use super::{Failure, Result, fail, process, unpack};
use crate::download::{get, sha256_hex};

/// Download `component`'s release for `host` and install it under `vendor`,
/// unless it is installed already and `force` is off. Returns its directory.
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
) -> Result<PathBuf> {
    let name = component.name;
    let Source { url, keep } = (component.source)(host);
    let target = component.install_dir(vendor, host);
    let payload = (component.payload)(host);
    if component.installed(vendor, host) && !force {
        println!(
            "{name}: already vendored, {} ({})",
            file_name(&target),
            component.release
        );
        return Ok(target);
    }

    println!("{name}: downloading {url}");
    let archive = get(&url).map_err(|e| Failure(e.to_string()))?;
    let digest = sha256_hex(&archive);
    if let Some(reason) = digest_error(component.sha256, host, &digest) {
        return fail(format!("{url}: {reason}"));
    }
    let state = if component.sha256.is_some() {
        "pinned"
    } else {
        "unpinned"
    };
    #[expect(clippy::cast_precision_loss, reason = "a size to one decimal")]
    let megabytes = archive.len() as f64 / 1e6;
    println!("  {megabytes:.1} MB, sha256 {digest} ({state})");

    unpack(&archive, &url, payload, &target, keep)?;
    for library in component.strip {
        if let Err(kept) = process::strip_debug(&target.join(library)) {
            println!("  {library} keeps its debug information: {kept}");
        }
    }
    println!(
        "{name}: vendored {} ({})",
        target.display(),
        component.release
    );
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
