//! The file tools the agents use, as their programs' own shells and file tools
//! are off: read a file, find files by name, search them for text, and what an
//! edit makes of one. Each stays within the project's folder; `writes` makes
//! what they write. A find or a search passes by what is built or fetched, as a
//! coding agent's does: a `.git` folder, a package folder, and a folder tagged
//! as a cache, which a Cargo `target` is.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use super::area;
use super::journal::{PARTIAL, hash_file, hash_of};
use super::scope::{Scope, same};
use crate::api::transport::tools::picture_type;
use crate::authoring::named;

// The most lines one read answers with, and the most characters of each.
const LINES: usize = 2000;
const LINE_CHARS: usize = 2000;

// How much one read or search answers with, in bytes as JSON. Claude Code hands
// its agent a file's name in place of an answer of about 50,000, which that
// agent cannot open.
const ANSWER: usize = 40_000;

// The most files a find names, and the most lines a search answers with.
const FOUND: usize = 500;
const MATCHES: usize = 200;

// The largest file a read or a search looks into.
const LARGEST: u64 = 4 * 1024 * 1024;

// How much of a file is looked at first, to pass by one that is not text.
const SNIFFED: u64 = 8 * 1024;

// How deep a walk of the project goes, and how many entries it looks at.
const DEPTH: usize = 32;
const ENTRIES: usize = 200_000;

// The folders a walk passes by: a repository's history, and what a build or a
// package manager writes.
const PASSED: [&str; 4] = [".git", "node_modules", "target", ".concinnity"];

// What a folder of regenerable output holds, by the Cache Directory Tagging
// convention.
const CACHE_TAG: &str = "CACHEDIR.TAG";

/// The file `path` names, from the project's folder or in full: its full path,
/// and its path as the project names it, both where it really is, through any
/// link on the way.
///
/// # Errors
///
/// When it is outside the project.
pub(super) fn resolve(scope: &Scope, path: &str) -> Result<(PathBuf, String), String> {
    let named = scope.find(path)?;
    Ok((scope.layout().root().join(&named), named))
}

/// The text of the file `path` names in the project of `scope`, or none when it
/// is outside the project, not there, too large or not text.
pub(super) fn text(scope: &Scope, path: &str) -> Option<String> {
    let (full, _) = resolve(scope, path).ok()?;
    text_of(&full).ok()
}

/// Refuses the path an agent names `path` when its last part is a link: a
/// delete or a move acts on a file, and a link is not one, though a write
/// follows it.
///
/// # Errors
///
/// That it is a link.
pub(super) fn not_a_link(scope: &Scope, path: &str) -> Result<(), String> {
    let full = scope.layout().root().join(path);
    match full.symlink_metadata() {
        Ok(meta) if meta.file_type().is_symlink() => Err(format!(
            "{path} is a link, and only a file is deleted or moved; change the file it leads to \
             by its own path"
        )),
        _ => Ok(()),
    }
}

/// The file `path` names in the project of `scope`, as the project names it,
/// and the hash of all it holds, read in parts however large it is: or none
/// when it is outside the project or not a file there.
pub(super) fn glimpse(scope: &Scope, path: &str) -> Option<(String, String)> {
    let (full, named) = resolve(scope, path).ok()?;
    if !full.is_file() {
        return None;
    }
    Some((named, hash_file(&full).ok()?))
}

/// The picture at `path` in the project of `scope`, or none when that file is
/// not one an agent can be shown.
///
/// # Errors
///
/// Why it cannot be read.
pub(super) fn picture(scope: &Scope, path: &str) -> Result<Option<Vec<u8>>, String> {
    let (full, named) = resolve(scope, path)?;
    let read = || {
        let mut head = Vec::new();
        let mut file = open(&full)?;
        file.by_ref().take(SNIFFED).read_to_end(&mut head)?;
        if picture_type(&head).is_none() {
            return Ok(None);
        }
        file.read_to_end(&mut head)?;
        Ok(Some(head))
    };
    read().map_err(|e: io::Error| format!("{named}: {e}"))
}

/// A file an agent read.
#[derive(Debug)]
pub(super) struct Shown {
    /// The lines it is shown.
    pub(super) text: String,
    /// The file, as the project names it.
    pub(super) path: String,
    /// The hash of all the file held.
    pub(super) hash: String,
}

/// The file at `path` in the project of `scope`, each line numbered from 1:
/// `limit` lines from line `offset`, at most 2000, and fewer when they are long.
///
/// # Errors
///
/// Why it cannot be read.
pub(super) fn read(
    scope: &Scope,
    path: &str,
    offset: Option<usize>,
    limit: Option<usize>,
) -> Result<Shown, String> {
    let (full, named) = resolve(scope, path)?;
    let text = text_of(&full).map_err(|e| format!("{named}: {e}"))?;
    let first = offset.unwrap_or(1).max(1);
    let limit = limit.unwrap_or(LINES).clamp(1, LINES);
    let mut out = String::new();
    let mut size = 0;
    let mut next = first;
    for line in text.lines().skip(first - 1).take(limit) {
        let shown: String = line.chars().take(LINE_CHARS).collect();
        let line = format!("{next}\t{shown}\n");
        size += sent(&line);
        if size > ANSWER {
            break;
        }
        out.push_str(&line);
        next += 1;
    }
    let total = text.lines().count();
    if total >= next {
        let _infallible = writeln!(out, "({total} lines in all; read on from line {next})");
    }
    if out.is_empty() {
        out = format!("{named} is empty\n");
    }
    Ok(Shown {
        text: out,
        path: named,
        hash: hash_of(text.as_bytes()),
    })
}

/// The files of the project of `scope` whose path matches `pattern`: `*` and
/// `?` within a name, `**` across folders, and a pattern with no `/` matched
/// against the file's own name in any folder.
pub(super) fn find(scope: &Scope, pattern: &str) -> Vec<String> {
    let mut found = Vec::new();
    each_file(scope, &mut |named, _| {
        if matches(pattern, named) {
            found.push(named.to_string());
        }
        found.len() < FOUND
    });
    found.sort();
    found
}

/// Each line of the files of the project of `scope` that holds `text`, as
/// `path:line: line`: in the files `glob` matches, or in every file. Case is
/// ignored unless `text` has a capital.
pub(super) fn search(scope: &Scope, text: &str, glob: Option<&str>) -> Vec<String> {
    let folds = !text.chars().any(char::is_uppercase);
    let wanted = if folds {
        text.to_lowercase()
    } else {
        text.to_string()
    };
    let mut found = Vec::new();
    let mut size = 0;
    each_file(scope, &mut |named, full| {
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
                let line = format!("{named}:{}: {shown}", at + 1);
                size += sent(&line);
                if found.len() >= MATCHES || size > ANSWER {
                    return false;
                }
                found.push(line);
            }
        }
        true
    });
    found
}

/// The text of the file that holds `bytes` with `new` in place of `old`: in the
/// one place it is, or in each one with `all`. Also how many it replaced.
///
/// # Errors
///
/// When it is not there, is there more than once without `all`, or the file is
/// not text.
pub(super) fn replaced(
    bytes: Vec<u8>,
    old: &str,
    new: &str,
    all: bool,
) -> Result<(String, usize), String> {
    if old.is_empty() {
        return Err("`old` is empty; to write a whole file, use write".to_string());
    }
    let text = text_from(bytes).map_err(|e| e.to_string())?;
    let count = text.matches(old).count();
    match count {
        0 => Err("`old` is not in the file; read it again and copy it exactly".into()),
        many if many > 1 && !all => Err(format!(
            "`old` is in the file {many} times; give more of the lines around it, or set `all`"
        )),
        _ => Ok((text.replace(old, new), count)),
    }
}

// How long `text` is in an answer, which is sent as JSON.
fn sent(text: &str) -> usize {
    serde_json::Value::from(text).to_string().len()
}

// The file at `full`, refused when it is too large.
fn open(full: &Path) -> io::Result<File> {
    let meta = fs::metadata(full)?;
    if !meta.is_file() {
        return Err(io::Error::other("not a file"));
    }
    if meta.len() > LARGEST {
        return Err(io::Error::other("too large to read"));
    }
    File::open(full)
}

// The text of the file at `full`, refused when it is too large or not text.
fn text_of(full: &Path) -> io::Result<String> {
    let mut file = open(full)?;
    let mut bytes = Vec::new();
    // A model or a texture shows itself early, so the rest is not read.
    file.by_ref().take(SNIFFED).read_to_end(&mut bytes)?;
    if bytes.contains(&0) {
        return Err(not_text());
    }
    file.read_to_end(&mut bytes)?;
    text_from(bytes)
}

// The text `bytes` are, refused when they are none.
fn text_from(bytes: Vec<u8>) -> io::Result<String> {
    if bytes.contains(&0) {
        return Err(not_text());
    }
    String::from_utf8(bytes).map_err(|_| not_text())
}

fn not_text() -> io::Error {
    io::Error::other("not a text file")
}

/// How a file was when it was looked at: its size, and when it last changed.
pub(super) type Stamp = (u64, Option<SystemTime>);

/// The stamp of each file of the project of `scope` that may change what an
/// application builds: each asset and `.jsonl` file, and those in `named`.
/// Only the files' details are read, so it is cheap however large they are.
pub(super) fn stamps(scope: &Scope, named: &BTreeSet<String>) -> BTreeMap<String, Stamp> {
    let at = scope.layout();
    let mut stamps = BTreeMap::new();
    each_file(scope, &mut |file, full| {
        if (area::builds(at, file) || named.contains(file))
            && let Some(stamp) = stamp(full)
        {
            stamps.insert(file.to_string(), stamp);
        }
        true
    });
    for file in named {
        if !stamps.contains_key(file)
            && let Some(stamp) = stamp(&at.root().join(file))
        {
            stamps.insert(file.clone(), stamp);
        }
    }
    stamps
}

/// The files whose stamps differ between `before` and `after`: changed, made
/// or taken away.
pub(super) fn restamped(
    before: &BTreeMap<String, Stamp>,
    after: &BTreeMap<String, Stamp>,
) -> BTreeSet<String> {
    let differs = |file: &String| before.get(file) != after.get(file);
    before
        .keys()
        .chain(after.keys())
        .filter(|file| differs(file))
        .cloned()
        .collect()
}

// The stamp of the file at `path`, none when it is not one.
fn stamp(path: &Path) -> Option<Stamp> {
    let meta = fs::metadata(path).ok().filter(fs::Metadata::is_file)?;
    Some((meta.len(), meta.modified().ok()))
}

// Hand each file of the project of `scope` to `each`, by its path in the
// project and in full, until it answers false.
fn each_file(scope: &Scope, each: &mut dyn FnMut(&str, &Path) -> bool) {
    let root = scope.layout().root();
    let mut left = ENTRIES;
    walk(root, root, 0, &mut left, each);
}

// Hand each file under `dir` to `each`, as the project at `root` names it and
// in full, in name order, passing links and the folders a walk passes by, until
// it answers false or `left` entries have been looked at.
fn walk(
    root: &Path,
    dir: &Path,
    depth: usize,
    left: &mut usize,
    each: &mut dyn FnMut(&str, &Path) -> bool,
) -> bool {
    if depth > DEPTH || dir.join(CACHE_TAG).exists() {
        return true;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return true;
    };
    let mut entries: Vec<fs::DirEntry> = entries.flatten().collect();
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        if *left == 0 {
            return false;
        }
        *left -= 1;
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let path = entry.path();
        if kind.is_dir() {
            if PASSED.iter().any(|passed| same(&name, passed)) {
                continue;
            }
            if !walk(root, &path, depth + 1, left, each) {
                return false;
            }
        } else if kind.is_file() && !name.ends_with(PARTIAL) && !each(&named(root, &path), &path) {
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
    use crate::api::agent::scope::tests::scope;

    fn tree() -> TempTree {
        let tree = TempTree::new();
        tree.write("app.jsonl", "[\"AppConfig\",{\"name\":\"arena\"}]\n");
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\"}]\n[\"PointLight\",{\"$id\":\"market.Lamp\"}]\n",
        );
        tree.write(".git/config", "PointLight\n");
        tree
    }

    // What a command changes among the files an application may build from, or
    // that one names, is told by their stamps; any other file is not stamped.
    #[test]
    fn a_change_past_the_tools_is_told_by_the_stamps() {
        let tree = tree();
        tree.write("art/story.md", "**guide:** Hi.\n");
        tree.write("README.md", "# Arena\n");
        let scope = scope(tree.path());
        let named = BTreeSet::from(["art/story.md".to_string()]);
        let before = stamps(&scope, &named);
        let files: Vec<&str> = before.keys().map(String::as_str).collect();
        assert_eq!(
            files,
            [
                "app.jsonl",
                "art/story.md",
                "assets/areas/market/market.jsonl"
            ]
        );
        tree.write("art/story.md", "**guide:** Hello.\n");
        tree.write("assets/areas/market/kit.jsonl", "");
        tree.write("README.md", "# Arena, now\n");
        fs::remove_file(tree.join("app.jsonl")).unwrap();
        let after = stamps(&scope, &named);
        let changed: Vec<String> = restamped(&before, &after).into_iter().collect();
        assert_eq!(
            changed,
            ["app.jsonl", "art/story.md", "assets/areas/market/kit.jsonl"]
        );
        assert!(restamped(&after, &stamps(&scope, &named)).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_followed_only_while_it_stays_in_the_project() {
        let tree = tree();
        let outside = TempTree::new();
        outside.write("secret.txt", "no\n");
        let link = |target: &Path, at: &str| std::os::unix::fs::symlink(target, tree.join(at));
        link(outside.path(), "assets/areas/away").unwrap();
        link(&tree.join(".git"), "assets/areas/git").unwrap();
        link(&tree.join("assets/areas/market"), "assets/areas/here").unwrap();
        let refused = read(
            &scope(tree.path()),
            "assets/areas/away/secret.txt",
            None,
            None,
        )
        .unwrap_err();
        assert!(refused.contains("outside the project"), "{refused}");
        let refused = resolve(&scope(tree.path()), "assets/areas/away/new.jsonl").unwrap_err();
        assert!(refused.contains("outside the project"), "{refused}");
        // The history is read where it really is.
        let (_, named) = resolve(&scope(tree.path()), "assets/areas/git/config").unwrap();
        assert_eq!(named, ".git/config");
        let (full, named) = resolve(&scope(tree.path()), "assets/areas/here/market.jsonl").unwrap();
        assert_eq!(named, "assets/areas/market/market.jsonl");
        assert_eq!(full, tree.path().canonicalize().unwrap().join(&named));
    }

    #[test]
    fn a_read_from_far_on_says_nothing_of_reading_on() {
        let tree = tree();
        let read = read(&scope(tree.path()), "app.jsonl", Some(usize::MAX), Some(5))
            .unwrap()
            .text;
        assert_eq!(read, "app.jsonl is empty\n");
    }

    #[test]
    fn a_read_numbers_its_lines_and_says_where_to_go_on() {
        let tree = tree();
        let all = read(
            &scope(tree.path()),
            "assets/areas/market/market.jsonl",
            None,
            None,
        )
        .unwrap()
        .text;
        assert!(all.starts_with("1\t[\"Prop\""), "{all}");
        assert!(all.contains("\n2\t[\"PointLight\""), "{all}");
        let one = read(
            &scope(tree.path()),
            "assets/areas/market/market.jsonl",
            Some(1),
            Some(1),
        )
        .unwrap()
        .text;
        assert!(
            one.ends_with("(2 lines in all; read on from line 2)\n"),
            "{one}"
        );
        assert!(read(&scope(tree.path()), "missing.jsonl", None, None).is_err());
    }

    // A quote takes two bytes of an answer, and an agent reads on from where
    // one ended.
    #[test]
    fn a_long_answer_ends_in_time_to_be_shown() {
        let tree = tree();
        let line = format!("{}\n", "\"stall\"".repeat(20));
        tree.write("assets/long.jsonl", line.repeat(1000));
        let scope = scope(tree.path());
        let mut next = 1;
        while next <= 1000 {
            let text = read(&scope, "assets/long.jsonl", Some(next), None)
                .unwrap()
                .text;
            assert!(sent(&text) < ANSWER + 100, "{}", sent(&text));
            let shown = text.lines().filter(|line| line.contains("stall")).count();
            assert!(shown > 100, "{shown}");
            next += shown;
            let on = format!("read on from line {next})");
            assert_eq!(text.contains(&on), next <= 1000, "{next}");
        }
        let found = search(&scope, "stall", Some("long.jsonl"));
        assert!(found.len() > 100);
        assert!(found.iter().map(|line| sent(line)).sum::<usize>() <= ANSWER);
    }

    #[test]
    fn a_find_matches_names_and_folders_and_passes_by_builds_and_history() {
        let tree = tree();
        tree.write(".env", "KEY=1\n");
        tree.write("src/.hidden/lib.rs", "");
        tree.write("target/debug/out.jsonl", "");
        tree.write("web/node_modules/pkg/index.jsonl", "");
        tree.write(
            "build/CACHEDIR.TAG",
            "Signature: 8a477f597d28d172789f06886806bc55\n",
        );
        tree.write("build/cache.jsonl", "");
        let root = &scope(tree.path());
        assert_eq!(find(root, ".env"), [".env"]);
        assert_eq!(find(root, "**/*.rs"), ["src/.hidden/lib.rs"]);
        assert_eq!(
            find(root, "*.jsonl"),
            ["app.jsonl", "assets/areas/market/market.jsonl"]
        );
        assert_eq!(
            find(root, "assets/areas/**/*.jsonl"),
            ["assets/areas/market/market.jsonl"]
        );
        assert_eq!(
            find(root, "**/m?rket.jsonl"),
            ["assets/areas/market/market.jsonl"]
        );
        assert!(find(root, "config").is_empty(), "the history");
        assert_eq!(search(root, "KEY", None).len(), 1);
        assert!(find(root, "assets/areas/*.jsonl").is_empty());
        assert_eq!(find(root, "**/**/areas/**/**/*.jsonl").len(), 1);
        let many = format!("{}x", "**/".repeat(200));
        assert!(find(root, &many).is_empty());
    }

    #[test]
    fn a_search_names_each_line_and_minds_capitals_only_when_given() {
        let tree = tree();
        let root = &scope(tree.path());
        assert_eq!(
            search(root, "lamp", None),
            ["assets/areas/market/market.jsonl:2: [\"PointLight\",{\"$id\":\"market.Lamp\"}]"]
        );
        assert!(search(root, "LAMP", None).is_empty());
        assert!(search(root, "arena", Some("assets/areas/**")).is_empty());
        assert_eq!(search(root, "arena", Some("*.jsonl")).len(), 1);
    }

    #[test]
    fn an_edit_replaces_one_place_or_each_and_says_why_not() {
        let text = "market.stall market.lamp stall\n";
        let edit = |old: &str, new: &str, all: bool| replaced(text.into(), old, new, all);
        let refused = |old: &str| edit(old, "x", false).unwrap_err();
        assert!(refused("market.").contains("2 times"));
        assert!(refused("nothing").contains("read it again"));
        assert!(refused("").contains("use write"));
        assert_eq!(
            edit("lamp", "post", false),
            Ok(("market.stall market.post stall\n".to_string(), 1))
        );
        assert_eq!(
            edit("market.", "", true),
            Ok(("stall lamp stall\n".to_string(), 2))
        );
        assert!(replaced(b"a\0b".to_vec(), "a", "b", false).is_err());
    }
}
