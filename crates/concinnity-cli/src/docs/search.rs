// `concinnity docs --search`: the topics whose page mentions a word, each with
// an excerpt of the first line that does.

use std::cmp::Reverse;
use std::io;

use super::page::AUTOGEN_MARKER;

// The most topics one search lists.
const MAX_HITS: usize = 30;

// How many bytes of a line an excerpt keeps before and after the match.
const BEFORE: usize = 40;
const AFTER: usize = 60;

struct Hit<'a> {
    topic: &'a str,
    in_name: bool,
    count: usize,
    excerpt: String,
}

/// The search result for `word` over `pages`, each a topic and its page.
/// Matching ignores ASCII case. Topics whose name holds the word come first,
/// then those that mention it most.
pub(super) fn render(pages: &[(String, String)], word: &str) -> io::Result<String> {
    let needle = word.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the search word is empty",
        ));
    }
    let mut hits: Vec<Hit<'_>> = pages
        .iter()
        .filter_map(|(topic, page)| find(topic, page, &needle))
        .collect();
    if hits.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "no reference page mentions '{}'. `concinnity docs` lists every topic",
                word.trim()
            ),
        ));
    }
    hits.sort_by_key(|h| (Reverse(h.in_name), Reverse(h.count), h.topic));

    let total = hits.len();
    hits.truncate(MAX_HITS);
    let width = hits.iter().map(|h| h.topic.len()).max().unwrap_or(0);
    let mut out = format!(
        "{total} page{} mention '{}':\n",
        if total == 1 { "" } else { "s" },
        word.trim()
    );
    for hit in &hits {
        let line = format!("  {:<width$}  {}", hit.topic, hit.excerpt);
        out.push_str(line.trim_end());
        out.push('\n');
    }
    if total > hits.len() {
        let more = (total - hits.len()).to_string();
        out.extend(["  and ", &more, " more; search a narrower word\n"]);
    }
    Ok(out)
}

// The hit `page` makes for the lowercase `needle`, if it mentions it.
fn find<'a>(topic: &'a str, page: &str, needle: &str) -> Option<Hit<'a>> {
    let body = page.strip_prefix(AUTOGEN_MARKER).unwrap_or(page);
    let count = body.to_ascii_lowercase().matches(needle).count();
    if count == 0 {
        return None;
    }
    // The page's title only repeats the topic.
    let excerpt = body
        .lines()
        .filter(|line| !line.starts_with("# "))
        .find_map(|line| excerpt(line, needle))
        .unwrap_or_default();
    Some(Hit {
        topic,
        in_name: topic.to_ascii_lowercase().contains(needle),
        count,
        excerpt,
    })
}

// The part of `line` around its first match of the lowercase `needle`, marked
// with `...` where it was cut.
fn excerpt(line: &str, needle: &str) -> Option<String> {
    let line = line.trim();
    // ASCII lowercasing keeps every byte where it was, so the offset holds for
    // `line`.
    let at = line.to_ascii_lowercase().find(needle)?;
    let start = line.floor_char_boundary(at.saturating_sub(BEFORE));
    let end = line.ceil_char_boundary(at + needle.len() + AFTER);
    let mut out = String::new();
    if start > 0 {
        out.push_str("...");
    }
    out.push_str(&line[start..end]);
    if end < line.len() {
        out.push_str("...");
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pages() -> Vec<(String, String)> {
        [
            ("Prop", "# Prop\n\nA prop.\n\n- `collider`: Its collider."),
            ("Collider", "# Collider\n\nA shape."),
            ("Rope", "# Rope\n\nA rope with a collider."),
            ("cli", "# Command line\n\nNo match here."),
        ]
        .into_iter()
        .map(|(t, p)| (t.to_string(), format!("{AUTOGEN_MARKER}\n\n{p}\n")))
        .collect()
    }

    #[test]
    fn a_name_match_leads_then_the_most_mentions() {
        let out = render(&pages(), "COLLIDER").unwrap();
        assert_eq!(
            out,
            "3 pages mention 'COLLIDER':\n\
             \x20 Collider\n\
             \x20 Prop      - `collider`: Its collider.\n\
             \x20 Rope      A rope with a collider.\n"
        );
    }

    #[test]
    fn the_marker_is_not_searched() {
        let err = render(&pages(), "auto-generated").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(err.to_string().contains("`concinnity docs`"), "{err}");
    }

    #[test]
    fn a_blank_word_is_refused() {
        let err = render(&pages(), "  ").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn a_long_list_is_cut_and_counts_the_rest() {
        let many: Vec<(String, String)> = (0..MAX_HITS + 3)
            .map(|i| (format!("T{i:02}"), "a word".to_string()))
            .collect();
        let out = render(&many, "word").unwrap();
        assert_eq!(out.lines().count(), 1 + MAX_HITS + 1, "{out}");
        assert!(
            out.ends_with("  and 3 more; search a narrower word\n"),
            "{out}"
        );
    }

    #[test]
    fn an_excerpt_cuts_a_long_line_around_the_match() {
        let line = format!("{}needle{}", "a".repeat(100), "b".repeat(100));
        let cut = excerpt(&line, "needle").unwrap();
        assert_eq!(
            cut,
            format!("...{}needle{}...", "a".repeat(BEFORE), "b".repeat(AFTER))
        );
        assert_eq!(
            excerpt("  short needle  ", "needle").unwrap(),
            "short needle"
        );
        assert_eq!(excerpt("nothing", "needle"), None);
    }

    #[test]
    fn an_excerpt_never_splits_a_character() {
        let line = format!("{}needle{}", "é".repeat(50), "ü".repeat(50));
        let cut = excerpt(&line, "needle").unwrap();
        assert!(cut.contains("needle"), "{cut}");
    }
}
