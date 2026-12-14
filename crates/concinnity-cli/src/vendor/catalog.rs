//! The components as a list for people to pick from: each one this machine
//! has a release for, with its pinned release and what is installed of it.

use std::path::Path;

use super::component::{Component, License};
use super::host::Host;
use super::runtime;

/// What is installed of a component.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub(crate) enum State {
    Missing,
    Installed,
    /// An SDK whose pinned release is installed but whose libraries are not
    /// staged where a run loads them.
    Unstaged,
    /// Another release than the pinned one, older or newer.
    Other {
        release: String,
    },
}

/// One component, as a list shows it.
#[derive(Debug, serde::Serialize)]
pub(crate) struct Listed {
    pub(crate) name: &'static str,
    pub(crate) summary: &'static str,
    /// The pinned release.
    pub(crate) release: &'static str,
    pub(crate) installed: State,
    pub(crate) licenses: &'static [License],
    /// Whether its terms are an agreement to accept before it is fetched.
    pub(crate) accept: bool,
}

/// Each of `components` that has a release for `host`, and what of it is
/// installed under `vendor`.
pub(crate) fn list(components: &[&'static Component], vendor: &Path, host: Host) -> Vec<Listed> {
    components
        .iter()
        .filter(|component| component.hosts.contains(&host))
        .map(|component| Listed {
            name: component.name,
            summary: component.summary,
            release: component.release,
            installed: installed(component, vendor, host),
            licenses: component.licenses,
            accept: component.needs_acceptance(),
        })
        .collect()
}

fn installed(component: &Component, vendor: &Path, host: Host) -> State {
    if component.installed(vendor, host) {
        let staged = component.runtime.is_empty() || runtime::holds(component, vendor, host);
        return if staged {
            State::Installed
        } else {
            State::Unstaged
        };
    }
    other_release(component, vendor, host)
        .map_or(State::Missing, |release| State::Other { release })
}

// The latest release other than the pinned one installed for `host` under
// `vendor`.
fn other_release(component: &Component, vendor: &Path, host: Host) -> Option<String> {
    let payload = (component.payload)(host);
    std::fs::read_dir(vendor)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let release = name
                .to_str()?
                .strip_prefix(component.name)?
                .strip_prefix('-')?
                .strip_suffix(host.slug())?
                .strip_suffix('-')?
                .to_string();
            let other = release != component.release && !release.contains('-');
            (other && entry.path().join(payload).is_file()).then_some(release)
        })
        .max_by(|a, b| release_order(a).cmp(&release_order(b)))
}

// A release's dotted parts, compared as numbers where they are, so 1.10 comes
// after 1.9.
fn release_order(release: &str) -> Vec<Result<u64, &str>> {
    release
        .split('.')
        .map(|part| part.parse().map_err(|_| part))
        .collect()
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;
    use crate::vendor::sdks::XESS;
    use crate::vendor::tools::{DXC, TINT};

    fn release(tree: &TempTree, component: &Component, release: &str, host: Host) {
        let dir = format!("{}-{release}-{}", component.name, host.slug());
        tree.write(&format!("{dir}/{}", (component.payload)(host)), b"");
    }

    #[test]
    fn each_component_says_what_of_it_is_installed() {
        let tree = TempTree::new();
        let host = Host::LinuxX64;
        release(&tree, &DXC, DXC.release, host);
        release(&tree, &TINT, "2025.1.1", host);
        let listed = list(&[&DXC, &TINT, &XESS], tree.path(), host);
        let states: Vec<(&str, &State)> = listed.iter().map(|l| (l.name, &l.installed)).collect();
        assert_eq!(
            states,
            [
                ("dxc", &State::Installed),
                (
                    "tint",
                    &State::Other {
                        release: "2025.1.1".to_string()
                    }
                ),
            ],
            "xess has no release for Linux"
        );
        assert_eq!(listed[0].release, DXC.release);
        assert!(!listed[0].accept);
    }

    // A directory without the payload, another host's, or another
    // component's that shares a prefix is not an installed release.
    #[test]
    fn only_another_release_with_its_payload_counts() {
        let tree = TempTree::new();
        let host = Host::LinuxX64;
        tree.dir("dxc-1.8.0-linux-x86_64");
        release(&tree, &DXC, "1.8.0", Host::MacosArm64);
        tree.write("dxcx-1.8.0-linux-x86_64/bin/dxc", b"");
        assert_eq!(installed(&DXC, tree.path(), host), State::Missing);
        assert_eq!(installed(&DXC, &tree.join("absent"), host), State::Missing);
    }

    #[test]
    fn the_latest_other_release_is_named_by_its_numbers() {
        let tree = TempTree::new();
        let host = Host::LinuxX64;
        for other in ["1.9.1", "1.10.0", "1.8.99"] {
            release(&tree, &DXC, other, host);
        }
        assert_eq!(
            installed(&DXC, tree.path(), host),
            State::Other {
                release: "1.10.0".to_string()
            }
        );
        assert!(release_order("2.0") > release_order("1.99.9"));
        assert!(release_order("1.9") < release_order("1.9.1"));
    }

    // A staging that failed leaves an installed SDK listed as unstaged, so
    // there is still something to retry.
    #[test]
    fn an_sdk_is_installed_once_its_libraries_are_staged() {
        let tree = TempTree::new();
        let host = Host::WindowsX64;
        let release = format!("xess-{}-{}", XESS.release, host.slug());
        let files = std::iter::once((XESS.payload)(host)).chain(XESS.shipped().map(|f| f.from));
        for file in files {
            tree.write(&format!("{release}/{file}"), file);
        }
        assert_eq!(installed(&XESS, tree.path(), host), State::Unstaged);
        runtime::stage(&[&XESS], tree.path(), host).unwrap();
        assert_eq!(installed(&XESS, tree.path(), host), State::Installed);
    }

    #[test]
    fn an_entry_carries_its_terms() {
        let listed = list(&[&XESS], Path::new("/absent"), Host::WindowsX64);
        let entry = serde_json::to_value(&listed[0]).unwrap();
        assert_eq!(entry["installed"]["state"], "missing");
        assert_eq!(entry["accept"], XESS.needs_acceptance());
        assert_eq!(entry["licenses"][0]["url"], XESS.licenses[0].url);
    }
}
