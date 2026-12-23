// `cargo xtask diff`: how far apart two images are, or two folders of them.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::{fs, io};

use crate::image::Score;

pub(crate) fn run(before: &Path, after: &Path) -> io::Result<()> {
    if !before.is_dir() && !after.is_dir() {
        let score = Score::of_files(before, after)?;
        println!("{}\n{}", Score::HEADER, score.row());
        return Ok(());
    }
    let (names, mut failed) = (images(before)?, 0);
    let names: BTreeSet<PathBuf> = names.into_iter().chain(images(after)?).collect();
    if names.is_empty() {
        return Err(io::Error::other("neither folder holds a .png file"));
    }
    println!("{}", Score::HEADER);
    for name in &names {
        match score(before, after, name) {
            Ok(score) => println!("{}  {}", score.row(), name.display()),
            Err(e) => {
                failed += 1;
                println!(
                    "{:>w$}  {}: {e}",
                    "-",
                    name.display(),
                    w = Score::HEADER.len()
                );
            }
        }
    }
    if failed > 0 {
        return Err(io::Error::other(format!(
            "{failed} of {} images could not be scored",
            names.len()
        )));
    }
    Ok(())
}

fn score(before: &Path, after: &Path, name: &Path) -> io::Result<Score> {
    for folder in [before, after] {
        if !folder.join(name).is_file() {
            return Err(io::Error::other(format!("not in {}", folder.display())));
        }
    }
    Score::of_files(&before.join(name), &after.join(name))
}

// The PNG files under `folder`, named from it.
fn images(folder: &Path) -> io::Result<Vec<PathBuf>> {
    let (mut found, mut folders) = (Vec::new(), vec![folder.to_path_buf()]);
    while let Some(dir) = folders.pop() {
        let entries = fs::read_dir(&dir).map_err(|e| {
            io::Error::new(e.kind(), format!("could not read {}: {e}", dir.display()))
        })?;
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            // Links are not followed, so a loop of them ends.
            if entry.file_type()?.is_dir() {
                folders.push(path);
            } else if path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
                && let Ok(name) = path.strip_prefix(folder)
            {
                found.push(name.to_path_buf());
            }
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_testing::TempTree;
    use concinnity_testing::fixtures::png;

    #[test]
    fn folders_pair_images_by_name_and_fail_on_one_without_a_pair() {
        let dir = TempTree::new();
        for name in ["a/shore.png", "a/orbit/night.png", "b/shore.png"] {
            dir.write(name, png::one_pixel());
        }
        dir.write("a/notes.txt", "");
        let (a, b) = (dir.join("a"), dir.join("b"));
        let mut found = images(&a).unwrap();
        found.sort();
        assert_eq!(
            found,
            [Path::new("orbit").join("night.png"), "shore.png".into()]
        );
        assert!(run(&a, &a).is_ok());
        let failed = run(&a, &b).unwrap_err().to_string();
        assert_eq!(failed, "1 of 2 images could not be scored");
        assert!(run(&a.join("shore.png"), &b.join("shore.png")).is_ok());
    }
}
