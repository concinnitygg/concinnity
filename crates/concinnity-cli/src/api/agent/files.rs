//! The server's own file tools, for an agent program whose own shell and file
//! tools are off: read a file, find files by name, search them for text,
//! write one and edit one. Each stays within the project and passes its
//! hidden entries by, as Claude's own tools are kept to, and a find or a search
//! passes what the cook and a run write by too; a write is the
//! caller's to allow first, from its task's claim, as any write is.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};

use super::canonical;
use super::journal::authored;
use super::provider::{in_project, project_path};
use crate::authoring::{named, slashed};

// The most lines one read answers with, and the most characters of each.
const LINES: usize = 2000;
const LINE_CHARS: usize = 2000;

// The most files a find names, and the most lines a search answers with.
const FOUND: usize = 500;
const MATCHES: usize = 200;

// The largest file a read or a search looks into.
const LARGEST: u64 = 4 * 1024 * 1024;

// How much of a file is looked at first, to pass by one that is not text.
const SNIFFED: u64 = 8 * 1024;

// How deep a walk of the project goes.
const DEPTH: usize = 32;

/// The project's file `path` names, relative to the project at `folder` or
/// in full: its full path, and its path as the project names it, both where
/// it really is, through any link on the way.
///
/// # Errors
///
/// When it, or where a link on its way leads, is outside the project or a
/// hidden entry.
pub(super) fn resolve(folder: &Path, path: &str) -> Result<(PathBuf, String), String> {
    let given = Path::new(path);
    let rest = if given.is_absolute() {
        given
            .strip_prefix(folder)
            .map_err(|_| format!("{path} is outside the project"))?
    } else {
        given
    };
    if !in_project(rest) || rest.as_os_str().is_empty() {
        return Err(format!("{path} is not a file in the project"));
    }
    let named = slashed(rest);
    hidden(&named)?;
    // A link may lead out of the project, or into a hidden entry of it.
    let root = canonical(folder);
    let real = project_path(&root.join(rest).to_string_lossy(), &root);
    if !in_project(Path::new(&real)) {
        return Err(format!("{named} leads outside the project"));
    }
    hidden(&real)?;
    Ok((root.join(&real), real))
}

// Refused when the project's path `named` is a hidden entry or in one.
fn hidden(named: &str) -> Result<(), String> {
    if named.split('/').any(|part| part.starts_with('.')) {
        return Err(format!(
            "{named} is hidden; read and write the project's own files"
        ));
    }
    Ok(())
}

/// The file at `path` in the project at `folder`, each line numbered from 1:
/// `limit` lines from line `offset`, at most 2000.
///
/// # Errors
///
/// Why it cannot be read.
pub(super) fn read(
    folder: &Path,
    path: &str,
    offset: Option<usize>,
    limit: Option<usize>,
) -> Result<String, String> {
    let (full, named) = resolve(folder, path)?;
    let text = text_of(&full).map_err(|e| format!("{named}: {e}"))?;
    let first = offset.unwrap_or(1).max(1);
    let limit = limit.unwrap_or(LINES).clamp(1, LINES);
    let mut out = String::new();
    let lines = text.lines().enumerate().skip(first - 1).take(limit);
    for (at, line) in lines {
        let shown: String = line.chars().take(LINE_CHARS).collect();
        let _infallible = writeln!(out, "{}\t{shown}", at + 1);
    }
    let total = text.lines().count();
    let next = first.saturating_add(limit);
    if total >= next {
        let _infallible = writeln!(out, "({total} lines in all; read on from line {next})");
    }
    if out.is_empty() {
        out = format!("{named} is empty\n");
    }
    Ok(out)
}

/// The project's files whose path matches `pattern`: `*` and `?` within a
/// name, `**` across folders, and a pattern with no `/` matched against the
/// file's own name in any folder.
pub(super) fn find(folder: &Path, pattern: &str) -> Vec<String> {
    let mut found = Vec::new();
    walk(folder, folder, 0, &mut |named, _| {
        if matches(pattern, named) {
            found.push(named.to_string());
        }
        found.len() < FOUND
    });
    found.sort();
    found
}

/// Each line of the project's files that holds `text`, as `path:line: line`:
/// in the files `glob` matches, or in every file. Case is ignored unless
/// `text` has a capital.
pub(super) fn search(folder: &Path, text: &str, glob: Option<&str>) -> Vec<String> {
    let folds = !text.chars().any(char::is_uppercase);
    let wanted = if folds {
        text.to_lowercase()
    } else {
        text.to_string()
    };
    let mut found = Vec::new();
    walk(folder, folder, 0, &mut |named, full| {
        if glob.is_some_and(|glob| !matches(glob, named)) {
            return true;
        }
        let Ok(content) = text_of(full) else {
            return true;
        };
        let hay = if folds {
            Cow::Owned(content.to_lowercase())
        } else {
            Cow::Borrowed(content.as_str())
        };
        for (at, (line, hay)) in content.lines().zip(hay.lines()).enumerate() {
            if hay.contains(&wanted) {
                let shown: String = line.trim().chars().take(LINE_CHARS).collect();
                found.push(format!("{named}:{}: {shown}", at + 1));
                if found.len() >= MATCHES {
                    return false;
                }
            }
        }
        true
    });
    found
}

/// Write `content` to `full`, making the folders it needs.
///
/// # Errors
///
/// When it cannot be written.
pub(super) fn write(full: &Path, content: &str) -> io::Result<()> {
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(full, content)
}

/// Replace `old` with `new` in `full`: the one place it occurs, or each one
/// with `all`. Returns how many it replaced.
///
/// # Errors
///
/// When it is not there, is there more than once without `all`, or the file
/// cannot be read or written.
pub(super) fn edit(full: &Path, old: &str, new: &str, all: bool) -> Result<usize, String> {
    if old.is_empty() {
        return Err("`old` is empty; to write a whole file, use write".to_string());
    }
    let text = text_of(full).map_err(|e| e.to_string())?;
    let count = text.matches(old).count();
    match count {
        0 => return Err("`old` is not in the file; read it again and copy it exactly".into()),
        1 => {}
        _ if all => {}
        many => {
            return Err(format!(
                "`old` is in the file {many} times; give more of the lines around it, \
                 or set `all`"
            ));
        }
    }
    fs::write(full, text.replace(old, new)).map_err(|e| e.to_string())?;
    Ok(count)
}

// The text of the file at `full`, refused when it is too large or not text.
fn text_of(full: &Path) -> io::Result<String> {
    let meta = fs::metadata(full)?;
    if !meta.is_file() {
        return Err(io::Error::other("not a file"));
    }
    if meta.len() > LARGEST {
        return Err(io::Error::other("too large to read"));
    }
    let not_text = || io::Error::other("not a text file");
    let mut file = File::open(full)?;
    let mut bytes = Vec::new();
    // A model or a texture shows itself early, so the rest is not read.
    file.by_ref().take(SNIFFED).read_to_end(&mut bytes)?;
    if bytes.contains(&0) {
        return Err(not_text());
    }
    file.read_to_end(&mut bytes)?;
    if bytes.contains(&0) {
        return Err(not_text());
    }
    String::from_utf8(bytes).map_err(|_| not_text())
}

// Hand each file under `dir` to `each`, as the project at `root` names it and
// in full, passing hidden entries, what the tools write and links by, until it
// answers false.
fn walk(root: &Path, dir: &Path, depth: usize, each: &mut dyn FnMut(&str, &Path) -> bool) -> bool {
    if depth > DEPTH {
        return true;
    }
    let Ok(entries) = authored(dir) else {
        return true;
    };
    for entry in entries {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if kind.is_dir() {
            if !walk(root, &path, depth + 1, each) {
                return false;
            }
        } else if kind.is_file() && !each(&named(root, &path), &path) {
            return false;
        }
    }
    true
}

// Whether the project's path `named` matches `pattern`.
fn matches(pattern: &str, named: &str) -> bool {
    if !pattern.contains('/') {
        let name = named.rsplit('/').next().unwrap_or(named);
        return part_matches(pattern.as_bytes(), name.as_bytes());
    }
    let pattern: Vec<&str> = pattern.split('/').collect();
    let named: Vec<&str> = named.split('/').collect();
    parts_match(&pattern, &named)
}

// Whether the folders and name `named` match `pattern`'s, `**` standing for
// any number of folders. Each part of the pattern is tried against each of
// the path's once, from the ends back, so many `**` cost no more than one.
fn parts_match(pattern: &[&str], named: &[&str]) -> bool {
    // `rest[j]`: whether the pattern's parts after this one match the path's
    // parts from `j` on.
    let mut rest: Vec<bool> = (0..=named.len()).map(|j| j == named.len()).collect();
    for part in pattern.iter().rev() {
        let mut here = vec![false; named.len() + 1];
        for j in (0..=named.len()).rev() {
            here[j] = if *part == "**" {
                rest[j] || (j < named.len() && here[j + 1])
            } else {
                j < named.len() && part_matches(part.as_bytes(), named[j].as_bytes()) && rest[j + 1]
            };
        }
        rest = here;
    }
    rest[0]
}

// Whether one name matches one part of a pattern, with `*` for any run of
// characters and `?` for one.
fn part_matches(pattern: &[u8], name: &[u8]) -> bool {
    let (mut p, mut n) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while n < name.len() {
        if p < pattern.len() && (pattern[p] == b'?' || pattern[p] == name[n]) {
            p += 1;
            n += 1;
        } else if p < pattern.len() && pattern[p] == b'*' {
            star = Some((p, n));
            p += 1;
        } else if let Some((at, from)) = star {
            p = at + 1;
            n = from + 1;
            star = Some((at, from + 1));
        } else {
            return false;
        }
    }
    pattern[p..].iter().all(|&c| c == b'*')
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    fn tree() -> TempTree {
        let tree = TempTree::new();
        tree.write("app.jsonl", "[\"AppConfig\",{\"name\":\"arena\"}]\n");
        tree.write(
            "areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\"}]\n[\"PointLight\",{\"$id\":\"market.Lamp\"}]\n",
        );
        tree.write(".git/config", "PointLight\n");
        tree
    }

    #[test]
    fn a_path_stays_in_the_project_and_out_of_its_hidden_entries() {
        let tree = tree();
        let root = tree.path();
        assert_eq!(
            resolve(root, "areas/market/market.jsonl").unwrap().1,
            "areas/market/market.jsonl"
        );
        let full = root.join("app.jsonl");
        assert_eq!(
            resolve(root, full.to_str().unwrap()).unwrap().1,
            "app.jsonl"
        );
        for outside in ["../x.jsonl", "/etc/hosts", "", "areas/../../x"] {
            assert!(resolve(root, outside).is_err(), "{outside}");
        }
        assert!(resolve(root, ".git/config").unwrap_err().contains("hidden"));
    }

    // A program gives full paths from its working directory, which is the
    // real folder of an assets folder that is a link.
    #[cfg(unix)]
    #[test]
    fn a_full_path_is_taken_from_the_real_folder() {
        let tree = tree();
        let linked = TempTree::new();
        let link = linked.join("assets");
        std::os::unix::fs::symlink(tree.path(), &link).unwrap();
        let real = canonical(&link);
        let full = real.join("areas/market/market.jsonl");
        let (found, named) = resolve(&real, &full.to_string_lossy()).unwrap();
        assert_eq!((found, named.as_str()), (full, "areas/market/market.jsonl"));
        // The link's own spelling is not where the program works.
        let spelled = link.join("areas/market/market.jsonl");
        assert!(resolve(&real, &spelled.to_string_lossy()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_followed_only_while_it_stays_in_the_project() {
        let tree = tree();
        let outside = TempTree::new();
        outside.write("secret.txt", "no\n");
        let link = |target: &Path, at: &str| std::os::unix::fs::symlink(target, tree.join(at));
        link(outside.path(), "areas/away").unwrap();
        link(&tree.join(".git"), "areas/git").unwrap();
        link(&tree.join("areas/market"), "areas/here").unwrap();
        let refused = read(tree.path(), "areas/away/secret.txt", None, None).unwrap_err();
        assert!(refused.contains("leads outside the project"), "{refused}");
        let refused = resolve(tree.path(), "areas/away/new.jsonl").unwrap_err();
        assert!(refused.contains("leads outside the project"), "{refused}");
        let refused = resolve(tree.path(), "areas/git/config").unwrap_err();
        assert!(refused.contains("hidden"), "{refused}");
        let (full, named) = resolve(tree.path(), "areas/here/market.jsonl").unwrap();
        assert_eq!(named, "areas/market/market.jsonl");
        assert_eq!(full, tree.path().canonicalize().unwrap().join(&named));
    }

    #[test]
    fn a_read_from_far_on_says_nothing_of_reading_on() {
        let tree = tree();
        let read = read(tree.path(), "app.jsonl", Some(usize::MAX), Some(5)).unwrap();
        assert_eq!(read, "app.jsonl is empty\n");
    }

    #[test]
    fn a_read_numbers_its_lines_and_says_where_to_go_on() {
        let tree = tree();
        let all = read(tree.path(), "areas/market/market.jsonl", None, None).unwrap();
        assert!(all.starts_with("1\t[\"Prop\""), "{all}");
        assert!(all.contains("\n2\t[\"PointLight\""), "{all}");
        let one = read(tree.path(), "areas/market/market.jsonl", Some(1), Some(1)).unwrap();
        assert!(
            one.ends_with("(2 lines in all; read on from line 2)\n"),
            "{one}"
        );
        assert!(read(tree.path(), "missing.jsonl", None, None).is_err());
    }

    #[test]
    fn a_find_matches_names_and_folders_and_skips_hidden_ones() {
        let tree = tree();
        let root = tree.path();
        assert_eq!(
            find(root, "*.jsonl"),
            ["app.jsonl", "areas/market/market.jsonl"]
        );
        assert_eq!(
            find(root, "areas/**/*.jsonl"),
            ["areas/market/market.jsonl"]
        );
        assert_eq!(find(root, "**/m?rket.jsonl"), ["areas/market/market.jsonl"]);
        assert!(find(root, "config").is_empty(), "hidden");
        assert!(find(root, "areas/*.jsonl").is_empty());
        assert_eq!(find(root, "**/**/areas/**/**/*.jsonl").len(), 1);
        let many = format!("{}x", "**/".repeat(200));
        assert!(find(root, &many).is_empty());
    }

    #[test]
    fn a_search_names_each_line_and_minds_capitals_only_when_given() {
        let tree = tree();
        let root = tree.path();
        assert_eq!(
            search(root, "lamp", None),
            ["areas/market/market.jsonl:2: [\"PointLight\",{\"$id\":\"market.Lamp\"}]"]
        );
        assert!(search(root, "LAMP", None).is_empty());
        assert!(search(root, "arena", Some("areas/**")).is_empty());
        assert_eq!(search(root, "arena", Some("*.jsonl")).len(), 1);
    }

    #[test]
    fn an_edit_replaces_one_place_or_each_and_says_why_not() {
        let tree = tree();
        let full = tree.join("areas/market/market.jsonl");
        assert!(
            edit(&full, "market.", "x.", false)
                .unwrap_err()
                .contains("2 times")
        );
        assert!(
            edit(&full, "nothing", "x", false)
                .unwrap_err()
                .contains("not in")
        );
        assert_eq!(edit(&full, "stall", "booth", false), Ok(1));
        assert_eq!(edit(&full, "market.", "bazaar.", true), Ok(2));
        let text = fs::read_to_string(&full).unwrap();
        assert!(
            text.contains("bazaar.booth") && text.contains("bazaar.Lamp"),
            "{text}"
        );
        write(&tree.join("areas/new/new.jsonl"), "[]\n").unwrap();
        assert_eq!(
            fs::read_to_string(tree.join("areas/new/new.jsonl")).unwrap(),
            "[]\n"
        );
    }
}
