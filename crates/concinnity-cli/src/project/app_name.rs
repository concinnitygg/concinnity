//! What a new application is called: its title, which its `AppConfig` declares,
//! and the file made from that title, `Island Hop!` in `island-hop.jsonl`. The
//! file is always one nobody has: whatever is there is never opened.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use super::app::{apps_under, stays_under};
use super::data_files::DATA_EXTENSION;

// The most characters of a file's name, before any number and its extension.
const STEM_CHARS: usize = 48;

// The most characters of a title.
const TITLE_CHARS: usize = 60;

// How many words of a request make a title.
const TITLE_WORDS: usize = 5;

// What an application is called whose title says nothing.
const UNTITLED: &str = "App";

// How many files are tried before none is said to be free.
const TRIES: usize = 1000;

/// A name no application of the project has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AppName {
    pub(crate) title: String,
    /// Its file, directly in the project's folder.
    pub(crate) file: String,
}

/// The names an application called `title` may take, the best first, in the
/// project in `folder`, whose archived applications are in `archive`. A file is
/// taken when anything at the top of either has its name, whatever its
/// extension and case, or when `held` names it. The title gets a number when
/// another application there has it.
pub(crate) fn free_names(
    title: &str,
    folder: &Path,
    archive: &Path,
    held: &[String],
) -> impl Iterator<Item = AppName> + use<> {
    let taken: BTreeSet<String> = stems(folder)
        .chain(stems(archive))
        .chain(held.iter().filter_map(|file| stem(OsStr::new(file))))
        .collect();
    let titles: BTreeSet<String> = apps_under(folder)
        .into_iter()
        .chain(apps_under(archive))
        .map(|app| app.name.to_lowercase())
        .collect();
    let title = shortened(title, usize::MAX);
    let base = stem_of(&title);
    // One more than there are titles, so one of them is free.
    let title = numbered(&title, ' ', titles.len() + 1)
        .find(|title| !titles.contains(&title.to_lowercase()))
        .unwrap_or_else(|| title.clone());
    numbered(&base, '-', TRIES)
        .filter(move |stem| !taken.contains(stem))
        .map(move |stem| AppName {
            title: title.clone(),
            file: format!("{stem}.{DATA_EXTENSION}"),
        })
        .collect::<Vec<_>>()
        .into_iter()
}

/// The name the first application of the project in `folder` takes, after that
/// folder, and its file there, which is not there yet.
///
/// # Errors
///
/// When a `.jsonl` file there is a link to nothing, which may be the
/// application, or no name is free.
pub(crate) fn first_app(folder: &Path) -> std::io::Result<(PathBuf, AppName)> {
    no_broken_link(folder)?;
    let archive = crate::project::archive_dir(folder);
    let name = free_names(&folder_name(folder), folder, &archive, &[])
        .next()
        .ok_or_else(|| std::io::Error::other("no file is free for a new application"))?;
    Ok((folder.join(&name.file), name))
}

/// The name of the folder `dir`, which an application started in it takes.
pub(crate) fn folder_name(dir: &Path) -> String {
    std::fs::canonicalize(dir)
        .ok()
        .and_then(|dir| dir.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default()
}

/// Check that no `.jsonl` file directly in the project's `folder` is a link to
/// nothing: that says more than that no application was found.
///
/// # Errors
///
/// Naming the first that is.
pub(crate) fn no_broken_link(folder: &Path) -> std::io::Result<()> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Ok(());
    };
    let mut broken: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|e| e == DATA_EXTENSION))
        .filter(|path| path.is_symlink() && !path.exists())
        .collect();
    broken.sort();
    broken.iter().try_for_each(|path| stays_under(folder, path))
}

/// The title a request that was given none gets: its first words.
pub(crate) fn title_from(request: &str) -> String {
    shortened(request, TITLE_WORDS)
}

// `text` on one line, its first `words` words at most, and no more of them than
// a title holds.
fn shortened(text: &str, words: usize) -> String {
    let printable: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let title = fitted(printable.split_whitespace().take(words), " ", TITLE_CHARS);
    let title = title.trim_end_matches([',', '.', ':', ';']).to_string();
    if title.is_empty() {
        UNTITLED.to_string()
    } else {
        title
    }
}

// `base`, then `base` with each number from 2 after `gap`, `count` in all.
fn numbered(base: &str, gap: char, count: usize) -> impl Iterator<Item = String> {
    (1..=count).map(move |n| match n {
        1 => base.to_string(),
        n => format!("{base}{gap}{n}"),
    })
}

// The name of the file an application called `title` is in, without its
// extension: its words in lower case, joined by dashes.
fn stem_of(title: &str) -> String {
    let mut words = vec![String::new()];
    for c in title.chars() {
        let last = words.last_mut();
        if c.is_alphanumeric() || (joins(c) && last.as_ref().is_some_and(|word| !word.is_empty())) {
            if let Some(word) = last {
                word.extend(c.to_lowercase());
            }
        } else if !matches!(c, '\'' | '\u{2019}') {
            words.push(String::new());
        }
    }
    let words = words.iter().map(String::as_str).filter(|w| !w.is_empty());
    let stem = fitted(words, "-", STEM_CHARS);
    if stem.is_empty() {
        UNTITLED.to_lowercase()
    } else if crate::settings::reserved(&stem) {
        format!("{stem}-app")
    } else {
        stem
    }
}

// Whether `c` belongs to the letter before it, such as an accent written on its
// own or a vowel sign, though it is no letter itself.
fn joins(c: char) -> bool {
    matches!(c, '\u{300}'..='\u{36f}' | '\u{591}'..='\u{5c7}' | '\u{610}'..='\u{61a}'
        | '\u{64b}'..='\u{65f}' | '\u{93c}'..='\u{94d}' | '\u{980}'..='\u{109f}')
}

// `words` joined by `gap`, as many as fit in `most` characters: the start of
// the first one when even that does not.
fn fitted<'a>(words: impl Iterator<Item = &'a str>, gap: &str, most: usize) -> String {
    let mut text = String::new();
    let mut count = 0;
    for word in words {
        let more = word.chars().count();
        if text.is_empty() {
            text.extend(word.chars().take(most));
            count = more;
        } else if count + gap.len() + more <= most {
            text.push_str(gap);
            text.push_str(word);
            count += gap.len() + more;
        } else {
            break;
        }
    }
    text
}

// The name of each thing directly in `dir`, as [`stem`] gives it.
fn stems(dir: &Path) -> impl Iterator<Item = String> {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    entries.filter_map(|entry| stem(&entry.file_name()))
}

// `file`'s name without its extension and in lower case.
fn stem(file: &OsStr) -> Option<String> {
    Some(
        Path::new(file)
            .file_stem()?
            .to_string_lossy()
            .to_lowercase(),
    )
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    const CONFIG: &str = "[\"AppConfig\",{\"name\":\"Pong\"}]\n";

    fn first(title: &str, tree: &TempTree, held: &[&str]) -> (String, String) {
        let held: Vec<String> = held.iter().map(|file| (*file).to_string()).collect();
        let name = free_names(title, &tree.join("arena"), &tree.join("kept"), &held)
            .next()
            .unwrap();
        (name.title, name.file)
    }

    #[test]
    fn a_title_names_its_file() {
        for (title, stem) in [
            ("Island Hop!", "island-hop"),
            ("  Neon -- Pong 2000 ", "neon-pong-2000"),
            ("Ada's Garden", "adas-garden"),
            (
                "\u{41f}\u{43e}\u{43d}\u{433}",
                "\u{43f}\u{43e}\u{43d}\u{433}",
            ),
            // An accent of its own, and a vowel sign and a joiner of Hindi.
            ("Cafe\u{301} Run", "cafe\u{301}-run"),
            (
                "\u{939}\u{93f}\u{928}\u{94d}\u{926}\u{940}",
                "\u{939}\u{93f}\u{928}\u{94d}\u{926}\u{940}",
            ),
            ("Con", "con-app"),
            ("com1", "com1-app"),
            ("../../etc/passwd", "etc-passwd"),
            ("a.b\\c:d", "a-b-c-d"),
            ("\u{1f3ae}", "app"),
            ("", "app"),
        ] {
            assert_eq!(stem_of(title), stem, "{title}");
        }
        assert_eq!(stem_of(&"x".repeat(80)), "x".repeat(48));
        let long = stem_of("The very long and winding tale of a lighthouse keeper");
        assert_eq!(long, "the-very-long-and-winding-tale-of-a-lighthouse");
    }

    #[test]
    fn a_request_gives_its_first_words() {
        assert_eq!(
            title_from("Make a\nneon pong game, with sound"),
            "Make a neon pong game"
        );
        assert_eq!(title_from("Pong."), "Pong");
        assert_eq!(title_from(" \n "), "App");
        assert_eq!(title_from(&"x".repeat(80)).chars().count(), TITLE_CHARS);
    }

    #[test]
    fn a_taken_file_or_title_gets_a_number() {
        let tree = TempTree::new();
        let named = |title: &str, file: &str| (title.to_string(), file.to_string());
        assert_eq!(first("Pong", &tree, &[]), named("Pong", "pong.jsonl"));
        // Whatever the extension and the case, and an Undo that still needs it.
        tree.write("arena/PONG.md", "");
        assert_eq!(first("Pong", &tree, &[]), named("Pong", "pong-2.jsonl"));
        assert_eq!(
            first("Pong", &tree, &["pong-2.jsonl"]),
            named("Pong", "pong-3.jsonl")
        );
        // An archived application holds both its file and its title.
        tree.write("kept/pong-2.jsonl", CONFIG);
        assert_eq!(first("Pong", &tree, &[]), named("Pong 2", "pong-3.jsonl"));
        tree.write(
            "arena/other.jsonl",
            "[\"AppConfig\",{\"name\":\"pong 2\"}]\n",
        );
        assert_eq!(first("Pong", &tree, &[]), named("Pong 3", "pong-3.jsonl"));
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_nothing_holds_its_name() {
        let tree = TempTree::new();
        tree.write("arena/x", "");
        std::os::unix::fs::symlink("gone", tree.join("arena/pong.jsonl")).unwrap();
        assert_eq!(first("Pong", &tree, &[]).1, "pong-2.jsonl");
        let refused = first_app(&tree.join("arena")).unwrap_err();
        assert!(refused.to_string().contains("pong.jsonl"), "{refused}");
    }

    #[test]
    fn the_first_application_is_named_after_the_folder() {
        let tree = TempTree::new();
        let folder = tree.join("My Game");
        std::fs::create_dir(&folder).unwrap();
        let (path, name) = first_app(&folder).unwrap();
        assert_eq!(path, folder.join("my-game.jsonl"));
        assert_eq!(name.title, "My Game");
    }
}
