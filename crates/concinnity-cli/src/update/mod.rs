//! `cn update`: replace the installed `cn` and `concinnity` with the latest
//! stable release, found and checked the way the install scripts do.

mod install;
mod release;

use std::cmp::Ordering;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::download;
use crate::release_files::program_file;
use crate::vendor::Host;
use install::{Aside, Layout};
use release::Version;

/// `cn update`.
pub(crate) fn update() -> io::Result<()> {
    let current = Version::parse(env!("CARGO_PKG_VERSION"))
        .ok_or_else(|| io::Error::other("this build's version is not a release version"))?;
    let landed = download::redirect_target(&release::latest_url())
        .map_err(|e| io::Error::other(format!("could not find the latest release: {e}")))?;
    let tag = release::tag_of(&landed)
        .ok_or_else(|| io::Error::other("there is no stable Concinnity release yet"))?;
    let latest = Version::parse(tag).ok_or_else(|| {
        io::Error::other(format!("the latest release's tag, {tag}, is not a version"))
    })?;
    if let Some(current_state) = up_to_date(&current, &latest) {
        println!("{current_state}");
        return Ok(());
    }

    let host = Host::current()
        .ok_or_else(|| io::Error::other("no Concinnity release is built for this machine"))?;
    let beside = crate::release_files::exe_dir()?;
    let installed = Installed {
        bin: crate::release_files::installed_bin_dir(),
        release: crate::release_files::installed_dir(),
    };
    let rest = release_dir(&beside, &installed)?;
    if let Some(root) = install::cargo_root(rest) {
        return Err(io::Error::other(format!(
            "{} was installed by cargo; update cn with \
             `cargo install --locked --root {} concinnity`",
            rest.display(),
            root.display()
        )));
    }
    if let Some(entry) = install::foreign_entry(rest)? {
        return Err(io::Error::other(format!(
            "{} is not a release install (it holds {}); update cn the way it was installed, \
             such as with `cargo install --locked concinnity`",
            rest.display(),
            entry.to_string_lossy()
        )));
    }
    let layout = Layout { cn: &beside, rest };
    let aside = Aside::of(rest);
    let _lock = install::lock(&aside.lock)?;
    install::clear(&aside.old)?;
    install::clear(&aside.new)?;
    install::clear_scratch(&aside.incoming)?;

    println!("Downloading Concinnity {latest} for {}...", host.slug());
    let zip = format!("{}.zip", release::asset_name(&latest, host));
    let base = release::download_base(tag);
    let sums = download::get(&format!("{base}/{}", release::CHECKSUMS))?;
    let url = format!("{base}/{zip}");
    let archive = download::get(&url)?;
    verify(&sums, &zip, &archive)?;

    let staged = stage(&archive, &url, &aside.new)
        .and_then(|()| install::replace(layout, &aside.new, &aside.old, crate::vendor::rename));
    let _removed = fs::remove_dir_all(&aside.new);
    staged?;
    // On Windows the running `cn` cannot be deleted, so it stays until the
    // next update clears it.
    let _removed = fs::remove_dir_all(&aside.old);
    println!("Updated cn from {current} to {latest}");
    Ok(())
}

/// What to print instead of updating, when `current` is not behind `latest`.
fn up_to_date(current: &Version, latest: &Version) -> Option<String> {
    match current.cmp(latest) {
        Ordering::Less => None,
        Ordering::Equal => Some(format!("cn {current} is the latest release.")),
        Ordering::Greater => Some(format!(
            "cn {current} is newer than the latest release, {latest}."
        )),
    }
}

/// Fail unless `archive` has the checksum `sums` lists for `zip`.
fn verify(sums: &[u8], zip: &str, archive: &[u8]) -> io::Result<()> {
    let sums = String::from_utf8_lossy(sums);
    let expected = release::checksum_for(&sums, zip).ok_or_else(|| {
        io::Error::other(format!("{} has no checksum for {zip}", release::CHECKSUMS))
    })?;
    let actual = download::sha256_hex(archive);
    if !expected.eq_ignore_ascii_case(&actual) {
        return Err(io::Error::other(format!(
            "checksum mismatch for {zip} (expected {expected}, got {actual})"
        )));
    }
    Ok(())
}

// Unpack the release into `into`, refusing one without both programs.
fn stage(archive: &[u8], url: &str, into: &Path) -> io::Result<()> {
    crate::vendor::unpack(archive, url, &program_file("cn"), into, None)
        .map_err(io::Error::other)?;
    let player = program_file("concinnity");
    if into.join(&player).is_file() {
        Ok(())
    } else {
        Err(io::Error::other(format!("{url}: contains no {player}")))
    }
}

// Where the install script puts `cn` and the rest of the release.
struct Installed {
    bin: Option<PathBuf>,
    release: Option<PathBuf>,
}

// The directory holding the release's files other than `cn`: the one `cn`
// runs from when the player sits beside it, as in a release zip, else the
// release the install script put in the tool's folder, but only for the `cn`
// it put in its bin directory.
fn release_dir<'a>(beside: &'a Path, installed: &'a Installed) -> io::Result<&'a Path> {
    let player = program_file("concinnity");
    if beside.join(&player).is_file() {
        return Ok(beside);
    }
    let from_script = installed
        .bin
        .as_deref()
        .is_some_and(|bin| same_dir(bin, beside));
    installed
        .release
        .as_deref()
        .filter(|dir| from_script && dir.join(&player).is_file())
        .ok_or_else(|| {
            io::Error::other(format!(
                "{} holds no {player} and is not where the install script puts cn; \
                 update cn the way it was installed",
                beside.display()
            ))
        })
}

// Whether `a` and `b` name one directory, through any link.
fn same_dir(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(text: &str) -> Version {
        Version::parse(text).unwrap()
    }

    #[test]
    fn only_an_older_build_updates() {
        assert_eq!(up_to_date(&v("0.20.3"), &v("0.21.0")), None);
        assert_eq!(up_to_date(&v("0.21.0-rc.1"), &v("0.21.0")), None);
        assert_eq!(
            up_to_date(&v("0.21.0"), &v("0.21.0")).as_deref(),
            Some("cn 0.21.0 is the latest release.")
        );
        assert_eq!(
            up_to_date(&v("0.22.0-rc.1"), &v("0.21.0")).as_deref(),
            Some("cn 0.22.0-rc.1 is newer than the latest release, 0.21.0.")
        );
    }

    #[test]
    fn an_archive_must_match_its_listed_checksum() {
        let archive = b"zip";
        let digest = download::sha256_hex(archive);
        let sums = format!("{digest}  concinnity-0.21.0-linux-x86_64.zip\n");
        let zip = "concinnity-0.21.0-linux-x86_64.zip";
        verify(sums.as_bytes(), zip, archive).unwrap();

        let mismatch = verify(sums.as_bytes(), zip, b"other").unwrap_err();
        assert!(
            mismatch.to_string().contains("checksum mismatch"),
            "{mismatch}"
        );
        let missing = verify(
            sums.as_bytes(),
            "concinnity-0.21.0-macos-aarch64.zip",
            archive,
        )
        .unwrap_err();
        assert!(missing.to_string().contains("has no checksum"), "{missing}");
    }

    fn zip_of(members: &[(&str, &[u8])]) -> Vec<u8> {
        use std::io::Write as _;
        let mut writer = zip::ZipWriter::new(io::Cursor::new(Vec::new()));
        for (name, body) in members {
            writer
                .start_file(*name, zip::write::SimpleFileOptions::default())
                .unwrap();
            writer.write_all(body).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    #[test]
    fn the_player_beside_cn_wins_over_the_installed_release() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("bin");
        let release = dir.path().join("release");
        fs::create_dir_all(&bin).unwrap();
        fs::create_dir_all(&release).unwrap();
        let installed = Installed {
            bin: Some(bin.clone()),
            release: Some(release.clone()),
        };
        assert!(release_dir(&bin, &installed).is_err());
        fs::write(release.join(program_file("concinnity")), "").unwrap();
        assert_eq!(release_dir(&bin, &installed).unwrap(), release);
        fs::write(bin.join(program_file("concinnity")), "").unwrap();
        assert_eq!(release_dir(&bin, &installed).unwrap(), bin);
    }

    #[test]
    fn a_cn_the_install_script_did_not_place_keeps_the_installed_release() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("bin");
        let checkout = dir.path().join("target").join("debug");
        let release = dir.path().join("release");
        fs::create_dir_all(&bin).unwrap();
        fs::create_dir_all(&checkout).unwrap();
        fs::create_dir_all(&release).unwrap();
        fs::write(release.join(program_file("concinnity")), "").unwrap();
        let installed = Installed {
            bin: Some(bin),
            release: Some(release),
        };
        let refused = release_dir(&checkout, &installed).unwrap_err();
        assert!(
            refused
                .to_string()
                .contains("not where the install script puts cn"),
            "{refused}"
        );
    }

    #[test]
    fn a_release_unpacks_from_its_named_directory() {
        let dir = tempfile::tempdir().unwrap();
        let into = dir.path().join("bin.new");
        let root = "concinnity-0.21.0-linux-x86_64";
        let cn = format!("{root}/{}", program_file("cn"));
        let player = format!("{root}/{}", program_file("concinnity"));
        let license = format!("{root}/LICENSE");
        let archive = zip_of(&[
            (&cn, b"cn".as_slice()),
            (&player, b"player"),
            (&license, b"license"),
        ]);
        stage(&archive, "release.zip", &into).unwrap();
        assert_eq!(fs::read(into.join(program_file("cn"))).unwrap(), b"cn");
        assert_eq!(fs::read(into.join("LICENSE")).unwrap(), b"license");
    }

    #[test]
    fn a_release_without_the_player_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let into = dir.path().join("bin.new");
        let cn = format!("release/{}", program_file("cn"));
        let archive = zip_of(&[(&cn, b"cn".as_slice())]);
        let refused = stage(&archive, "release.zip", &into).unwrap_err();
        assert!(refused.to_string().contains("contains no"), "{refused}");
    }
}
