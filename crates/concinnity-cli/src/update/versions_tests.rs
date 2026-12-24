use std::panic::{AssertUnwindSafe, catch_unwind};

use concinnity_testing::TempTree;

use super::*;

fn places(dir: &TempTree) -> Places {
    Places {
        versions: dir.join("versions"),
        bin: dir.join("bin"),
    }
}

fn write_release(dir: &TempTree, folder: &str, version: &str) {
    for name in ["cn", "concinnity"] {
        let file = format!("{folder}/{}", program_file(name));
        dir.write(&file, format!("{name} {version}").as_bytes());
    }
    dir.write(&format!("{folder}/dxc/bin/dxc"), b"dxc");
}

fn rename(from: &Path, to: &Path) -> io::Result<()> {
    fs::rename(from, to)
}

fn command(places: &Places) -> Option<String> {
    fs::read_to_string(places.command()).ok()
}

// `places` with 1.0.0 installed and 2.0.0 staged.
fn ready(dir: &TempTree) -> (Places, PathBuf) {
    let places = places(dir);
    write_release(dir, "versions/1.0.0", "1.0.0");
    switch(&places, "1.0.0", &mut rename).unwrap();
    write_release(dir, "versions/.update.new", "2.0.0");
    (places, dir.join("versions/.update.new"))
}

// Runs `update` for each move it makes, killed just before that move, and
// hands what is left to `check`. A panic stops it as a kill would: nothing it
// calls cleans up on the way out.
fn killed_at_each_move(
    update: impl Fn(&Places, &Path, Rename<'_>) -> io::Result<()>,
    check: impl Fn(usize, &TempTree, &Places),
) -> usize {
    for kill in 0.. {
        let dir = TempTree::new();
        let (places, staged) = ready(&dir);
        let mut moves = 0;
        let ended = catch_unwind(AssertUnwindSafe(|| {
            update(&places, &staged, &mut |from, to| {
                assert_ne!(moves, kill, "killed");
                moves += 1;
                fs::rename(from, to)
            })
        }));
        if let Ok(done) = ended {
            done.unwrap();
            return kill;
        }
        check(kill, &dir, &places);
    }
    unreachable!()
}

#[test]
fn an_update_killed_at_any_move_leaves_a_command_that_runs() {
    let update = |places: &Places, staged: &Path, rename: Rename<'_>| {
        install(places, staged, "2.0.0", rename)?;
        prune(places, &["2.0.0"], rename);
        Ok(())
    };
    let gap = if cfg!(windows) { Some(2) } else { None };
    let moves = killed_at_each_move(update, |kill, dir, places| {
        if Some(kill) == gap {
            assert_eq!(command(places), None, "the gap Windows leaves");
        } else {
            let runs = command(places).unwrap_or_else(|| panic!("no cn, killed at {kill}"));
            let version = runs.strip_prefix("cn ").unwrap();
            let player = places.release(version).join(program_file("concinnity"));
            assert!(player.is_file(), "{version} is whole, killed at {kill}");
        }
        // The next update finishes the job.
        clear_leftovers(places);
        let _staged = fs::remove_dir_all(dir.join("versions/.update.new"));
        write_release(dir, "versions/.update.new", "2.0.0");
        check_command(places).unwrap();
        let staged = dir.join("versions/.update.new");
        install(places, &staged, "2.0.0", &mut rename).unwrap();
        assert_eq!(command(places).as_deref(), Some("cn 2.0.0"));
    });
    assert_eq!(moves, if cfg!(windows) { 4 } else { 3 });
}

#[test]
fn a_command_that_cannot_be_switched_stays_on_its_release() {
    let dir = TempTree::new();
    let (places, staged) = ready(&dir);
    let command_path = places.command();
    let refused = install(&places, &staged, "2.0.0", &mut |from, to| {
        if to == command_path && !from.to_string_lossy().contains(".cn.old") {
            return Err(io::Error::from(io::ErrorKind::PermissionDenied));
        }
        fs::rename(from, to)
    });
    assert!(refused.is_err());
    assert_eq!(command(&places).as_deref(), Some("cn 1.0.0"));
}

#[test]
fn a_copied_command_is_switched_around_one_that_still_runs() {
    let dir = TempTree::new();
    let places = places(&dir);
    for version in ["1.0.0", "2.0.0"] {
        write_release(&dir, &format!("versions/{version}"), version);
        switch_copy(&places, version, &mut rename).unwrap();
        assert_eq!(command(&places), Some(format!("cn {version}")));
    }
    // A folder cannot be removed as a file, as a running program cannot.
    fs::remove_file(places.bin.join(program_file(".cn.old-0"))).unwrap();
    fs::create_dir(places.bin.join(program_file(".cn.old-0"))).unwrap();
    switch_copy(&places, "1.0.0", &mut rename).unwrap();
    assert_eq!(command(&places).as_deref(), Some("cn 1.0.0"));
    assert!(places.bin.join(program_file(".cn.old-1")).is_file());
}

#[test]
fn installing_a_version_again_repairs_only_a_damaged_one() {
    let dir = TempTree::new();
    let (places, _) = ready(&dir);
    let staged = dir.join("versions/.update.new");
    write_release(&dir, "versions/.update.new", "1.0.0");
    dir.write("versions/1.0.0/.DS_Store", b"finder");
    let mut moved = Vec::new();
    install(&places, &staged, "1.0.0", &mut |from, to| {
        moved.push(to.to_path_buf());
        fs::rename(from, to)
    })
    .unwrap();
    let release = places.release("1.0.0");
    assert!(
        !moved.contains(&release),
        "the same release stays: {moved:?}"
    );

    let player = release.join(program_file("concinnity"));
    fs::remove_file(&player).unwrap();
    install(&places, &staged, "1.0.0", &mut rename).unwrap();
    assert!(player.is_file());
    assert!(!dir.join("versions/.old-1.0.0").exists());

    dir.write("versions/1.0.0/notes.txt", b"mine");
    write_release(&dir, "versions/.update.new", "1.0.0");
    let refused = install(&places, &staged, "1.0.0", &mut rename).unwrap_err();
    assert!(refused.to_string().contains("is in the way"), "{refused}");
    assert!(release.join("notes.txt").is_file());
}

#[test]
fn pruning_keeps_what_is_named_in_use_or_not_a_release() {
    let dir = TempTree::new();
    let (places, staged) = ready(&dir);
    install(&places, &staged, "2.0.0", &mut rename).unwrap();
    for version in ["0.1.0", "0.2.0", "0.3.0"] {
        write_release(&dir, &format!("versions/{version}"), version);
    }
    dir.write("versions/0.3.0/notes.txt", b"mine");
    write_release(&dir, "versions/backup", "0.1.0");
    let held = fs::File::create(places.lock("0.2.0")).unwrap();
    held.try_lock_shared().unwrap();
    assert!(others_in_use(&places, "2.0.0"));
    assert!(!others_in_use(&places, "0.2.0"));

    let left = || {
        let mut left = names(&places.versions).unwrap();
        left.retain(|name| !name.to_string_lossy().starts_with('.'));
        left
    };
    prune(&places, &["2.0.0", "1.0.0"], &mut rename);
    assert_eq!(left(), ["0.2.0", "0.3.0", "1.0.0", "2.0.0", "backup"]);
    drop(held);
    prune(&places, &["2.0.0"], &mut rename);
    assert_eq!(left(), ["0.3.0", "2.0.0", "backup"]);
}

#[test]
fn only_a_command_the_install_script_made_is_switched() {
    let dir = TempTree::new();
    let (places, _) = ready(&dir);
    check_command(&places).unwrap();
    fs::remove_file(places.command()).unwrap();
    check_command(&places).unwrap();
    fs::write(places.command(), "#!/bin/sh").unwrap();
    assert!(check_command(&places).is_err());
}

#[test]
fn only_an_abandoned_install_s_folder_is_cleared() {
    let dir = TempTree::new();
    let (places, _) = ready(&dir);
    write_release(&dir, "versions/.old-0.9.0", "0.9.0");
    dir.write("versions/.staging-new/release.zip", b"zip");
    dir.write("versions/.staging-old/release.zip", b"zip");
    let long_ago = SystemTime::now() - ABANDONED * 2;
    let old = dir.join("versions/.staging-old");
    #[cfg(unix)]
    let folder = fs::File::open(&old).unwrap();
    // A folder's times are written only through a handle asked for as one.
    #[cfg(windows)]
    let folder = {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        fs::File::options()
            .write(true)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(&old)
            .unwrap()
    };
    folder.set_modified(long_ago).unwrap();
    drop(folder);
    clear_leftovers(&places);
    assert!(!old.exists() && !dir.join("versions/.old-0.9.0").exists());
    assert!(dir.join("versions/.staging-new").exists());
}
