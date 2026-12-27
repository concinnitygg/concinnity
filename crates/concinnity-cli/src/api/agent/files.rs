//! The file tools the agents use, as their programs' own shells and file tools
//! are off: read a file, find files by name, search them for text, and what an
//! edit makes of one. Each stays within what an agent may see of the project;
//! `writes` makes what they write.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};

use super::journal::{authored, hash_of};
use super::scope::Scope;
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

// How deep a walk of the project goes.
const DEPTH: usize = 32;

/// The file `path` names, from the project's folder or in full: its full path,
/// and its path as the project names it, both where it really is, through any
/// link on the way.
///
/// # Errors
///
/// When an agent of `scope` may not see it.
pub(super) fn resolve(scope: &Scope, path: &str) -> Result<(PathBuf, String), String> {
    let named = scope.find(path)?;
    Ok((scope.layout().root().join(&named), named))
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

/// The files an agent of `scope` may see whose path matches `pattern`: `*` and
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

/// Each line of the files an agent of `scope` may see that holds `text`, as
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

// Hand each file an agent of `scope` may see to `each`, by its path in the
// project and in full, until it answers false: the applications' own, then those
// of the assets folder.
fn each_file(scope: &Scope, each: &mut dyn FnMut(&str, &Path) -> bool) {
    let layout = scope.layout();
    if scope
        .top_files()
        .iter()
        .all(|(named, full)| each(named, full))
    {
        walk(layout.root(), &layout.assets_dir(), 0, each);
    }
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
        assert!(
            refused.contains("not one of the project's own"),
            "{refused}"
        );
        let refused = resolve(&scope(tree.path()), "assets/areas/away/new.jsonl").unwrap_err();
        assert!(
            refused.contains("not one of the project's own"),
            "{refused}"
        );
        let refused = resolve(&scope(tree.path()), "assets/areas/git/config").unwrap_err();
        assert!(
            refused.contains("not one of the project's own"),
            "{refused}"
        );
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
    fn a_find_matches_names_and_folders_and_skips_hidden_ones() {
        let tree = tree();
        let root = &scope(tree.path());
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
        assert!(find(root, "config").is_empty(), "hidden");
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
