// `cargo xtask ci links`: checks that the relative links in the checkout's
// Markdown lead to a file in it, and their anchors to a heading. External
// addresses and links written as raw HTML are not checked.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::{fmt, fs, io};

use pulldown_cmark::{Event, LinkType, Options, Parser, Tag, TagEnd};

use crate::cmd;

/// Check every Markdown file git tracks or would add, and fail listing each
/// link that leads nowhere.
pub(crate) fn run(root: &Path) -> io::Result<()> {
    let files = files(root)?;
    let mut pages = BTreeMap::new();
    for path in files.iter().filter(|path| is_markdown(path)) {
        let text = fs::read_to_string(root.join(path))
            .map_err(|e| io::Error::new(e.kind(), format!("could not read {path}: {e}")))?;
        pages.insert(path.clone(), Page::parse(&text));
    }
    if pages.is_empty() {
        return Err(io::Error::other("git lists no Markdown files here"));
    }
    let broken = broken(&files, &pages);
    if broken.is_empty() {
        println!("the links in {} Markdown files resolve", pages.len());
        return Ok(());
    }
    for link in &broken {
        eprintln!("  {link}");
    }
    Err(io::Error::other(format!(
        "{} Markdown links lead nowhere",
        broken.len()
    )))
}

// The checkout's files as git names them, so a link's case matters on every
// host and a link to an ignored file counts as broken.
fn files(root: &Path) -> io::Result<BTreeSet<String>> {
    let list = |args: &[&str]| -> io::Result<BTreeSet<String>> {
        let out = cmd::output(root, "git", &[&["ls-files", "-z"], args].concat())?;
        Ok(out
            .split_terminator('\0')
            .map(str::to_string)
            .collect::<BTreeSet<_>>())
    };
    let deleted = list(&["--deleted"])?;
    let mut files = list(&["--cached", "--others", "--exclude-standard"])?;
    files.retain(|path| !deleted.contains(path));
    Ok(files)
}

fn is_markdown(path: &str) -> bool {
    Path::new(path).extension().is_some_and(|ext| ext == "md")
}

// What the check needs of one Markdown file.
#[derive(Debug, Default)]
struct Page {
    // Each relative link's line and destination.
    links: Vec<(usize, String)>,
    // The anchors its headings get.
    anchors: BTreeSet<String>,
}

impl Page {
    fn parse(text: &str) -> Self {
        let options = Options::ENABLE_GFM
            | Options::ENABLE_TABLES
            | Options::ENABLE_FOOTNOTES
            | Options::ENABLE_STRIKETHROUGH;
        let start = front_matter_len(text);
        let mut page = Self::default();
        let mut heading: Option<String> = None;
        for (event, range) in Parser::new_ext(&text[start..], options).into_offset_iter() {
            match event {
                Event::Start(
                    Tag::Link {
                        link_type,
                        dest_url,
                        ..
                    }
                    | Tag::Image {
                        link_type,
                        dest_url,
                        ..
                    },
                ) if link_type != LinkType::Email && !is_external(&dest_url) => {
                    let line = text[..start + range.start].matches('\n').count() + 1;
                    page.links.push((line, dest_url.to_string()));
                }
                Event::Start(Tag::Heading { .. }) => heading = Some(String::new()),
                Event::End(TagEnd::Heading(_)) => {
                    if let Some(heading) = heading.take() {
                        page.add_anchor(&slug(&heading));
                    }
                }
                Event::Text(part) | Event::Code(part) => {
                    if let Some(heading) = &mut heading {
                        heading.push_str(&part);
                    }
                }
                _ => {}
            }
        }
        page
    }

    // A heading whose anchor is taken gets the first free number after it.
    fn add_anchor(&mut self, slug: &str) {
        let mut anchor = slug.to_string();
        let mut repeat = 0;
        while !self.anchors.insert(anchor) {
            repeat += 1;
            anchor = format!("{slug}-{repeat}");
        }
    }
}

// The length of the `---` block a file opens with, or 0 without one. The parser
// would take any `---` pair in the file for such a block, hiding what is inside.
fn front_matter_len(text: &str) -> usize {
    let mut len = 0;
    for (i, line) in text.split_inclusive('\n').enumerate() {
        len += line.len();
        match (i, line.trim_end() == "---") {
            (0, false) => return 0,
            (0, true) | (_, false) => {}
            (_, true) => return len,
        }
    }
    0
}

// Only what is plainly an address elsewhere, so that a rustdoc path such as
// `Type::field` left in a page is reported.
fn is_external(dest: &str) -> bool {
    dest.contains("://") || dest.starts_with("//") || dest.starts_with("mailto:")
}

// A heading's anchor, as GitHub and the docs site make it.
fn slug(heading: &str) -> String {
    heading
        .trim()
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_'))
        .map(|c| if c == ' ' { '-' } else { c })
        .collect()
}

// A link that leads nowhere.
#[derive(Debug, PartialEq, Eq)]
struct Broken {
    path: String,
    line: usize,
    dest: String,
    why: String,
}

impl fmt::Display for Broken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            path,
            line,
            dest,
            why,
        } = self;
        write!(f, "{path}:{line}: `{dest}`: {why}")
    }
}

fn broken(files: &BTreeSet<String>, pages: &BTreeMap<String, Page>) -> Vec<Broken> {
    let folders: BTreeSet<&str> = files
        .iter()
        .flat_map(|path| path.match_indices('/').map(|(end, _)| &path[..end]))
        .collect();
    let why = |from: &str, dest: &str| -> Option<String> {
        let (path, anchor) = dest.split_once('#').unwrap_or((dest, ""));
        let target = if path.is_empty() {
            from.to_string()
        } else {
            match resolve(from, path) {
                Some(target) => target,
                None => return Some("leaves the repository".to_string()),
            }
        };
        if !files.contains(&target) && !folders.contains(target.as_str()) && !target.is_empty() {
            return Some(format!("no file {target}"));
        }
        let page = pages.get(&target)?;
        (!anchor.is_empty() && !page.anchors.contains(anchor))
            .then(|| format!("no heading #{anchor} in {target}"))
    };
    pages
        .iter()
        .flat_map(|(path, page)| page.links.iter().map(move |link| (path, link)))
        .filter_map(|(path, (line, dest))| {
            Some(Broken {
                path: path.clone(),
                line: *line,
                dest: dest.clone(),
                why: why(path, dest)?,
            })
        })
        .collect()
}

// The path from the root that `path` names in the file `from`, or `None` when
// it climbs above the root. A leading `/` starts at the root, as on GitHub. The
// root itself is the empty path.
fn resolve(from: &str, path: &str) -> Option<String> {
    let folder = match from.rsplit_once('/') {
        Some((folder, _)) if !path.starts_with('/') => folder,
        _ => "",
    };
    let mut parts: Vec<&str> = folder.split('/').filter(|part| !part.is_empty()).collect();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            _ => parts.push(part),
        }
    }
    Some(parts.join("/"))
}

#[cfg(test)]
mod tests {
    use super::*;

    // What the check says of `docs/page.md` holding `text`, beside a few files.
    fn check(text: &str) -> Vec<String> {
        let other = "# Other\n\n## Set up\n\n## Set up\n";
        let pages: BTreeMap<String, Page> = [("docs/page.md", text), ("docs/sub/other.md", other)]
            .into_iter()
            .map(|(path, text)| (path.to_string(), Page::parse(text)))
            .collect();
        let mut files: BTreeSet<String> = pages.keys().cloned().collect();
        files.insert("src/main.rs".to_string());
        broken(&files, &pages)
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    #[test]
    fn links_to_files_folders_and_headings_resolve() {
        let text = "# Page\n\n[a](sub/other.md) [b](sub/other.md#set-up-1) [c](#page)\n\
                    [d](../src/main.rs#L3) [e](../src/) [f](..) ![g](./sub/other.md) [h][ref]\n\n\
                    [ref]: sub/other.md#other\n";
        assert_eq!(check(text), [""; 0]);
    }

    #[test]
    fn a_link_that_leads_nowhere_is_reported_with_its_line() {
        let text = "# Page\n\n[a](gone.md)\n[b](sub/Other.md)\n[c](sub/other.md#set-up-2)\n\
                    [d](#gone)\n[e](../../x.md)\n[f](Type::field)\n[g][ref]\n\n[ref]: gone.md\n";
        assert_eq!(
            check(text),
            [
                "docs/page.md:3: `gone.md`: no file docs/gone.md",
                "docs/page.md:4: `sub/Other.md`: no file docs/sub/Other.md",
                "docs/page.md:5: `sub/other.md#set-up-2`: no heading #set-up-2 in docs/sub/other.md",
                "docs/page.md:6: `#gone`: no heading #gone in docs/page.md",
                "docs/page.md:7: `../../x.md`: leaves the repository",
                "docs/page.md:8: `Type::field`: no file docs/Type::field",
                "docs/page.md:9: `gone.md`: no file docs/gone.md",
            ]
        );
    }

    #[test]
    fn external_addresses_and_code_are_not_links_to_check() {
        let text = "---\nname: \"[a](gone.md)\"\n---\n\n<https://example.com/x.md> <me@example.com>\n\
                    [b](https://example.com/gone.md) [c](mailto:me@example.com)\n\
                    `[d](gone.md)`\n\n```md\n[e](gone.md)\n# Fenced\n```\n\n[f](#fenced)\n";
        assert_eq!(
            check(text),
            ["docs/page.md:14: `#fenced`: no heading #fenced in docs/page.md"]
        );
    }

    #[test]
    fn only_a_block_at_the_top_is_front_matter() {
        let text = "# Page\n\n---\nAfter a divider, [a](gone.md).\n\n---\n";
        assert_eq!(
            check(text),
            ["docs/page.md:4: `gone.md`: no file docs/gone.md"]
        );
    }

    #[test]
    fn a_leading_slash_starts_at_the_root() {
        assert_eq!(
            check("[a](/docs/sub/other.md#other) [b](/src/) [c](/sub/other.md)\n"),
            ["docs/page.md:1: `/sub/other.md`: no file sub/other.md"]
        );
    }

    #[test]
    fn a_heading_gets_the_anchor_github_gives_it() {
        let page = Page::parse(
            "# 2.6 Developer tooling\n\n## `cn serve` & [the *page*](x.md)\n\n## snake_case -- it's\n",
        );
        let anchors: Vec<&str> = page.anchors.iter().map(String::as_str).collect();
        assert_eq!(
            anchors,
            [
                "26-developer-tooling",
                "cn-serve--the-page",
                "snake_case----its"
            ]
        );
    }
}
