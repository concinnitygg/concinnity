// The list a bare `cn docs` prints: every topic, grouped by kind, each
// with its one-line summary in plain text.

use super::reference::AssetDoc;
use super::summary::plain_text;

const INTRO: &str = "Reference pages. `cn docs TOPIC` prints one, and\n\
                     `cn docs --search WORD` lists the pages that mention a word.\n\
                     `cn docs assets` prints the asset types as one page.\n";

const CLI_SUMMARY: &str = "Every command and its options.";
const SETTINGS_SUMMARY: &str = "Every setting of the tool, and the files they are kept in.";
const API_SUMMARY: &str = "Every tool the concinnity server serves, by topic.";

/// A group's heading and its topics, each with a summary.
type Group<'a> = (&'a str, Vec<(&'a str, String)>);

/// Every topic for the types in `docs`, grouped by kind under a heading, each
/// with its summary in plain text.
fn groups(docs: &[AssetDoc]) -> [Group<'_>; 5] {
    [
        ("Asset types", rows(docs, false)),
        ("Reference types", rows(docs, true)),
        ("Command line", vec![("cli", CLI_SUMMARY.to_string())]),
        ("API", vec![("api", API_SUMMARY.to_string())]),
        ("Settings", vec![("settings", SETTINGS_SUMMARY.to_string())]),
    ]
}

/// The topic list for the types in `docs`.
pub(super) fn render(docs: &[AssetDoc]) -> String {
    let groups = groups(docs);
    let width = groups
        .iter()
        .flat_map(|(_, rows)| rows.iter().map(|(name, _)| name.len()))
        .max()
        .unwrap_or(0);

    let mut out = INTRO.to_string();
    for (heading, rows) in groups.iter().filter(|(_, rows)| !rows.is_empty()) {
        out.push('\n');
        out.push_str(heading);
        out.push('\n');
        for (name, summary) in rows {
            let line = format!("  {name:<width$}  {summary}");
            out.push_str(line.trim_end());
            out.push('\n');
        }
    }
    out
}

fn rows(docs: &[AssetDoc], reference_types: bool) -> Vec<(&str, String)> {
    docs.iter()
        .filter(|d| d.is_reference_type == reference_types)
        .map(|d| (d.type_name.as_str(), plain_text(&d.summary)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(name: &str, summary: &str, is_reference_type: bool) -> AssetDoc {
        AssetDoc {
            type_name: name.to_string(),
            summary: summary.to_string(),
            full_doc: String::new(),
            fields: Vec::new(),
            is_reference_type,
        }
    }

    #[test]
    fn topics_are_grouped_and_aligned_with_plain_summaries() {
        let docs = [
            doc("PointLight", "A light at a [point](Point.md).", false),
            doc("Prop", "", false),
            doc("Mode", "A set of `named` values.", true),
        ];
        let list = render(&docs);
        assert!(list.starts_with(INTRO), "{list}");
        let body = &list[INTRO.len()..];
        assert_eq!(
            body,
            "\nAsset types\n\
             \x20 PointLight  A light at a point.\n\
             \x20 Prop\n\
             \nReference types\n\
             \x20 Mode        A set of named values.\n\
             \nCommand line\n\
             \x20 cli         Every command and its options.\n\
             \nAPI\n\
             \x20 api         Every tool the concinnity server serves, by topic.\n\
             \nSettings\n\
             \x20 settings    Every setting of the tool, and the files they are kept in.\n"
        );
    }

    #[test]
    fn an_empty_group_is_left_out() {
        let list = render(&[doc("Prop", "A prop.", false)]);
        assert!(!list.contains("Reference types"), "{list}");
        assert!(list.contains("\n  Prop      A prop.\n"), "{list}");
    }
}
