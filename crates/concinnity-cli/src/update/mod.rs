//! `cn update`: replace the installed `cn` and `concinnity` with the latest
//! stable release, found and checked the way the install scripts do.

mod install;
mod release;
mod versions;

use std::cmp::Ordering;
use std::fs;
use std::io;
use std::path::Path;

use concinnity_api::download;
use concinnity_api::installed::{self, Places};
use concinnity_api::release_files::program_file;
use concinnity_api::vendor::Host;
use install::Aside;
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
    let next = Next {
        version: latest,
        tag,
        host,
    };
    let places = installed::release().and_then(|_release| Places::here());
    let in_use = if let Some(places) = places {
        update_installed(&places, &next)?
    } else {
        update_folder(&concinnity_api::release_files::exe_dir()?, &next)?;
        false
    };
    println!("Updated cn from {current} to {}", next.version);
    if in_use {
        println!("Restart any cn that is still running, such as cn serve, to use it.");
    }
    Ok(())
}

// The release to update to, on this machine.
struct Next<'a> {
    version: Version,
    tag: &'a str,
    host: Host,
}

impl Next<'_> {
    // Download the release, check it and unpack it into `into`.
    fn fetch(&self, into: &Path) -> io::Result<()> {
        let Self { version, tag, host } = self;
        println!("Downloading Concinnity {version} for {}...", host.slug());
        let zip = format!("{}.zip", release::asset_name(version, *host));
        let base = release::download_base(tag);
        let sums = download::get(&format!("{base}/{}", release::CHECKSUMS))?;
        let url = format!("{base}/{zip}");
        let archive = download::get(&url)?;
        verify(&sums, &zip, &archive)?;
        stage(&archive, &url, into)
    }
}

// Install the release beside the ones the install script and earlier updates
// put in `places`, and switch the command to it. Returns whether a `cn` of an
// earlier release is still running.
fn update_installed(places: &Places, next: &Next<'_>) -> io::Result<bool> {
    let aside = Aside::of(&places.versions.join(".update"));
    let _lock = install::lock(&aside.lock)?;
    // Under the lock, since an install script switches the command under it too.
    versions::check_command(places)?;
    versions::clear_leftovers(places);
    install::clear(&aside.new)?;
    install::clear_scratch(&aside.incoming)?;

    let version = next.version.to_string();
    let rename = &mut concinnity_api::vendor::rename;
    let done = next
        .fetch(&aside.new)
        .and_then(|()| versions::install(places, &aside.new, &version, rename));
    let _removed = fs::remove_dir_all(&aside.new);
    done?;
    versions::prune(places, &[&version, installed::VERSION], rename);
    Ok(versions::others_in_use(places, &version))
}

// Replace the release in `dir`, where a zip was unpacked.
fn update_folder(dir: &Path, next: &Next<'_>) -> io::Result<()> {
    if !dir.join(program_file("concinnity")).is_file() {
        return Err(if installed::is_command_dir(dir) {
            installed::incomplete()
        } else {
            io::Error::other(format!(
                "{} holds no {}; update cn the way it was installed",
                dir.display(),
                program_file("concinnity")
            ))
        });
    }
    if let Some(root) = install::cargo_root(dir) {
        return Err(io::Error::other(format!(
            "{} was installed by cargo; update cn with \
             `cargo install --locked --root {} concinnity`",
            dir.display(),
            root.display()
        )));
    }
    if let Some(entry) = install::foreign_entry(dir)? {
        return Err(io::Error::other(format!(
            "{} is not a release install (it holds {}); update cn the way it was installed, \
             such as with `cargo install --locked concinnity`",
            dir.display(),
            entry.to_string_lossy()
        )));
    }
    let aside = Aside::of(dir);
    let _lock = install::lock(&aside.lock)?;
    install::clear(&aside.old)?;
    install::clear(&aside.new)?;
    install::clear_scratch(&aside.incoming)?;

    let done = next.fetch(&aside.new).and_then(|()| {
        install::replace(
            dir,
            &aside.new,
            &aside.old,
            &mut concinnity_api::vendor::rename,
        )
    });
    let _removed = fs::remove_dir_all(&aside.new);
    done?;
    // On Windows the running `cn` cannot be deleted, so it stays until the
    // next update clears it.
    let _removed = fs::remove_dir_all(&aside.old);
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
    concinnity_api::vendor::unpack(archive, url, &program_file("cn"), into, None)
        .map_err(io::Error::other)?;
    let player = program_file("concinnity");
    if into.join(&player).is_file() {
        Ok(())
    } else {
        Err(io::Error::other(format!("{url}: contains no {player}")))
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
