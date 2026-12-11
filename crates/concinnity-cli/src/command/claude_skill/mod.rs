// `install-skill claude`, and `--claude` on `init` and `new`: the Claude Code
// skill a project gets for working with Concinnity. It stays small and sends
// Claude to `concinnity docs` for the reference, so it never copies pages that
// a newer build would change.

use std::path::{Path, PathBuf};
use std::{fs, io};

use super::version::VERSION;

const TEMPLATE: &str = include_str!("SKILL.md");

// Where the skill lands under a project, one directory at a time.
const DIRS: [&str; 3] = [".claude", "skills", "concinnity"];
const FILE: &str = "SKILL.md";

const VERSION_SLOT: &str = "{version}";

/// Where the skill lives in the project at `dir`.
pub(crate) fn path_in(dir: &Path) -> PathBuf {
    let mut path = dir.to_path_buf();
    path.extend(DIRS);
    path.push(FILE);
    path
}

/// Write the skill into the project at `dir`, replacing whatever copy is
/// there.
pub(crate) fn write(dir: &Path) -> io::Result<()> {
    let path = path_in(dir);
    match write_to(&path, &render())? {
        Outcome::Created => println!("Created {}", path.display()),
        Outcome::Updated => println!("Updated {}", path.display()),
        Outcome::Unchanged => println!("{} is up to date", path.display()),
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Created,
    Updated,
    Unchanged,
}

fn render() -> String {
    TEMPLATE.replace(VERSION_SLOT, VERSION)
}

fn write_to(path: &Path, skill: &str) -> io::Result<Outcome> {
    let outcome = match fs::read_to_string(path) {
        Ok(existing) if existing == skill => return Ok(Outcome::Unchanged),
        Ok(_) => Outcome::Updated,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Outcome::Created,
        Err(e) => return Err(e),
    };
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, skill)?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Cli;
    use clap::Parser;
    use clap::error::ErrorKind;

    #[test]
    fn the_skill_lands_under_claude_skills() {
        let path = path_in(Path::new("proj"));
        let parts: Vec<_> = path
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            parts,
            ["proj", ".claude", "skills", "concinnity", "SKILL.md"]
        );
    }

    #[test]
    fn a_fresh_project_gets_the_skill_and_a_second_write_changes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let path = path_in(dir.path());
        assert_eq!(write_to(&path, &render()).unwrap(), Outcome::Created);
        assert_eq!(fs::read_to_string(&path).unwrap(), render());
        assert_eq!(write_to(&path, &render()).unwrap(), Outcome::Unchanged);
    }

    #[test]
    fn an_older_written_skill_is_refreshed() {
        let dir = tempfile::tempdir().unwrap();
        let path = path_in(dir.path());
        let old = TEMPLATE.replace(VERSION_SLOT, "0.0.1");
        write_to(&path, &old).unwrap();
        assert_eq!(write_to(&path, &render()).unwrap(), Outcome::Updated);
        assert_eq!(fs::read_to_string(&path).unwrap(), render());
    }

    #[test]
    fn an_edited_skill_is_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = path_in(dir.path());
        write_to(&path, "hand written\n").unwrap();
        assert_eq!(write_to(&path, &render()).unwrap(), Outcome::Updated);
        assert_eq!(fs::read_to_string(&path).unwrap(), render());
    }

    // Claude Code reads the frontmatter only when it opens the file.
    #[test]
    fn the_frontmatter_names_and_describes_the_skill() {
        let skill = render();
        let rest = skill
            .strip_prefix("---\n")
            .expect("frontmatter opens the file");
        let (frontmatter, _) = rest.split_once("\n---\n").expect("frontmatter closes");
        let mut lines = frontmatter.lines();
        assert_eq!(lines.next(), Some("name: concinnity"));
        // The description is a folded block: every line after its key is
        // indented.
        assert_eq!(lines.next(), Some("description: >"));
        let description: Vec<&str> = lines
            .map(|l| l.strip_prefix("  ").expect("an indented description line"))
            .collect();
        let description = description.join(" ");
        assert!(
            !description.is_empty() && description.len() <= 1024,
            "{description}"
        );
    }

    #[test]
    fn the_version_is_filled_in() {
        let skill = render();
        assert!(!skill.contains(VERSION_SLOT));
        assert!(skill.contains(&format!("concinnity {VERSION}.")));
    }

    // Every command line the skill shows, each with whether it is a whole
    // example line rather than an inline span that may hold placeholders.
    fn command_lines(skill: &str) -> Vec<(&str, bool)> {
        let mut lines = Vec::new();
        let mut fenced = false;
        for line in skill.lines() {
            let line = line.trim();
            if line.starts_with("```") {
                fenced = !fenced;
            } else if fenced {
                if line.starts_with("concinnity ") {
                    lines.push((line, true));
                }
            } else {
                let spans = line.split('`').skip(1).step_by(2);
                lines.extend(
                    spans
                        .filter(|span| span.starts_with("concinnity "))
                        .map(|span| (span, false)),
                );
            }
        }
        lines
    }

    // A renamed command or flag fails here rather than in a user's project.
    #[test]
    fn every_command_the_skill_shows_parses() {
        let lines = command_lines(TEMPLATE);
        assert!(lines.len() > 10, "{lines:?}");
        for (line, example) in lines {
            if let Err(e) = Cli::try_parse_from(line.split_whitespace()) {
                // Prose may name a command without the arguments it needs.
                let names_only = !example && e.kind() == ErrorKind::MissingRequiredArgument;
                assert!(
                    e.kind() == ErrorKind::DisplayHelp || names_only,
                    "{line}: {e}"
                );
            }
        }
    }

    // Each page the skill names exists, and each word it searches for finds one.
    #[test]
    fn every_page_and_search_the_skill_shows_finds_something() {
        let (searches, topics): (Vec<&str>, Vec<&str>) = command_lines(TEMPLATE)
            .into_iter()
            .filter(|&(_, example)| example)
            .filter_map(|(line, _)| line.strip_prefix("concinnity docs "))
            .partition(|a| a.starts_with("--search "));
        assert!(topics.contains(&"PointLight"), "{topics:?}");
        assert!(!searches.is_empty(), "the skill shows no search");
        for topic in topics {
            crate::docs::topic_page(topic).unwrap_or_else(|e| panic!("{topic}: {e}"));
        }
        for search in searches {
            let word = &search["--search ".len()..];
            crate::docs::search(word).unwrap_or_else(|e| panic!("{word}: {e}"));
        }
    }
}
