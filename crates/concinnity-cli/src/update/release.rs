//! Where a release is published, and how its tag, asset and checksum are named.

use std::cmp::Ordering;

use concinnity_api::vendor::Host;

/// The repository releases are published from.
const REPOSITORY: &str = env!("CARGO_PKG_REPOSITORY");

/// The page that redirects to the latest stable release. Pre-releases are
/// never the latest.
pub(super) fn latest_url() -> String {
    format!("{REPOSITORY}/releases/latest")
}

/// The tag a redirect from [`latest_url`] landed on, or `None` when it did not
/// reach a release, as when there is no stable release yet.
pub(super) fn tag_of(landed: &str) -> Option<&str> {
    let (_, tag) = landed.rsplit_once("/releases/tag/")?;
    (!tag.is_empty() && !tag.contains('/')).then_some(tag)
}

/// Where the files of the release tagged `tag` download from.
pub(super) fn download_base(tag: &str) -> String {
    format!("{REPOSITORY}/releases/download/{tag}")
}

/// The name of the release zip for `host`, without its extension, matching
/// what `.github/release/package.py` writes.
pub(super) fn asset_name(version: &Version, host: Host) -> String {
    format!("concinnity-{version}-{}", host.slug())
}

/// The file every release lists its assets' checksums in.
pub(super) const CHECKSUMS: &str = "SHA256SUMS.txt";

/// The checksum `sums`, in `sha256sum` format, lists for `file`.
pub(super) fn checksum_for<'a>(sums: &'a str, file: &str) -> Option<&'a str> {
    sums.lines().find_map(|line| {
        let (digest, name) = line.split_once(char::is_whitespace)?;
        let name = name.trim_start();
        (name.strip_prefix('*').unwrap_or(name) == file).then_some(digest)
    })
}

/// A release version: `major.minor.patch`, then an optional pre-release.
/// Build metadata is dropped, since it plays no part in ordering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Version {
    core: [u64; 3],
    pre: Option<String>,
}

impl Version {
    /// `text`, with or without a leading `v`.
    pub(super) fn parse(text: &str) -> Option<Self> {
        let text = text.strip_prefix('v').unwrap_or(text);
        let text = text.split_once('+').map_or(text, |(version, _)| version);
        let (core, pre) = match text.split_once('-') {
            Some((core, pre)) if !pre.is_empty() => (core, Some(pre.to_string())),
            Some(_) => return None,
            None => (text, None),
        };
        let mut parts = core.split('.').map(|part| part.parse::<u64>().ok());
        let core = [parts.next()??, parts.next()??, parts.next()??];
        parts.next().is_none().then_some(Self { core, pre })
    }
}

impl std::fmt::Display for Version {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [major, minor, patch] = self.core;
        write!(f, "{major}.{minor}.{patch}")?;
        match &self.pre {
            Some(pre) => write!(f, "-{pre}"),
            None => Ok(()),
        }
    }
}

// Semantic versioning's precedence: a pre-release sorts before its release,
// and pre-releases compare identifier by identifier.
impl Ord for Version {
    fn cmp(&self, other: &Self) -> Ordering {
        self.core
            .cmp(&other.core)
            .then_with(|| match (&self.pre, &other.pre) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Greater,
                (Some(_), None) => Ordering::Less,
                (Some(a), Some(b)) => compare_pre(a, b),
            })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// Numeric identifiers compare as numbers and sort before alphanumeric ones;
// a shorter list sorts first when every shared identifier is equal.
fn compare_pre(a: &str, b: &str) -> Ordering {
    let mut a = a.split('.');
    let mut b = b.split('.');
    loop {
        let order = match (a.next(), b.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(x), Some(y)) => match (x.parse::<u64>(), y.parse::<u64>()) {
                (Ok(x), Ok(y)) => x.cmp(&y),
                (Ok(_), Err(_)) => Ordering::Less,
                (Err(_), Ok(_)) => Ordering::Greater,
                (Err(_), Err(_)) => x.cmp(y),
            },
        };
        if order.is_ne() {
            return order;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(text: &str) -> Version {
        Version::parse(text).unwrap()
    }

    #[test]
    fn the_latest_redirect_names_the_tag() {
        assert_eq!(
            tag_of("https://github.com/concinnitygg/concinnity/releases/tag/v0.20.3"),
            Some("v0.20.3")
        );
        assert_eq!(
            tag_of("https://github.com/concinnitygg/concinnity/releases"),
            None
        );
        assert_eq!(
            tag_of("https://github.com/concinnitygg/concinnity/releases/tag/"),
            None
        );
    }

    #[test]
    fn releases_download_from_their_tag() {
        assert!(latest_url().ends_with("/concinnity/releases/latest"));
        assert!(download_base("v0.20.3").ends_with("/concinnity/releases/download/v0.20.3"));
    }

    #[test]
    fn assets_are_named_like_the_packaged_zips() {
        assert_eq!(
            asset_name(&v("0.20.3"), Host::MacosArm64),
            "concinnity-0.20.3-macos-aarch64"
        );
        assert_eq!(
            asset_name(&v("0.21.0-rc.1"), Host::WindowsX64),
            "concinnity-0.21.0-rc.1-windows-x86_64"
        );
    }

    #[test]
    fn checksums_are_found_by_file_name() {
        let sums = "aaa  concinnity-0.20.3-linux-x86_64.zip\n\
                    bbb *concinnity-0.20.3-macos-aarch64.zip\n";
        assert_eq!(
            checksum_for(sums, "concinnity-0.20.3-linux-x86_64.zip"),
            Some("aaa")
        );
        assert_eq!(
            checksum_for(sums, "concinnity-0.20.3-macos-aarch64.zip"),
            Some("bbb")
        );
        assert_eq!(checksum_for(sums, "concinnity-0.20.3-linux-x86_64"), None);
    }

    #[test]
    fn versions_parse_with_or_without_a_v() {
        assert_eq!(v("v0.20.3"), v("0.20.3"));
        assert_eq!(v("0.20.3+abc").to_string(), "0.20.3");
        assert_eq!(v("0.21.0-rc.1").to_string(), "0.21.0-rc.1");
        for bad in ["", "0.20", "0.20.3.1", "0.20.x", "0.20.3-", "v"] {
            assert_eq!(Version::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn versions_order_by_semantic_versioning_precedence() {
        let ordered = [
            "0.9.9",
            "0.20.0",
            "0.20.3",
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
        ];
        for pair in ordered.windows(2) {
            assert!(v(pair[0]) < v(pair[1]), "{} < {}", pair[0], pair[1]);
        }
        assert_eq!(v("1.0.0").cmp(&v("v1.0.0+build")), Ordering::Equal);
    }
}
