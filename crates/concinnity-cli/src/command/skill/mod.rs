// `install-skill`: the skill a project gets for working with Concinnity in a
// coding agent. It stays small and sends the agent to `cn docs` for the
// reference, so it never copies pages that a newer build would change. The
// page's agents are given the same skill's web variants, one per role, which
// name their tools instead of commands.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::{fs, io};

use concinnity_host::store::atomic;
use concinnity_host::store::links::stay_in;

use super::version::VERSION;

const TEMPLATE: &str = include_str!("SKILL.md");

const NAME: &str = "concinnity";
const FILE: &str = "SKILL.md";

const VERSION_SLOT: &str = "{version}";
const TARGET_SLOT: &str = "{target}";

// The lines that open the command line's block, the web's (both of the
// page's roles), the coordinator's, and a worker's, and the one that ends
// any of them.
const CLI_BLOCK: &str = "{cli}";
const WEB_BLOCK: &str = "{web}";
const COORDINATOR_BLOCK: &str = "{coordinator}";
const WORKER_BLOCK: &str = "{worker}";
const END_BLOCK: &str = "{end}";

/// Which of the page's agents a web skill is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WebRole {
    /// Plans a prompt's tasks.
    Coordinator,
    /// Carries out one task.
    Worker,
}

/// A coding agent the skill is written for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SkillTarget {
    Claude,
    Codex,
}

impl SkillTarget {
    #[cfg(test)]
    pub(crate) const ALL: [Self; 2] = [Self::Claude, Self::Codex];

    // The `install-skill` argument that refreshes this agent's copy.
    fn name(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
        }
    }

    // Where the agent reads a project's skills, one directory at a time.
    fn skills_dir(self) -> [&'static str; 2] {
        match self {
            Self::Claude => [".claude", "skills"],
            Self::Codex => [".agents", "skills"],
        }
    }
}

// Where the skill for `target` lives in the project at `dir`.
fn path_in(dir: &Path, target: SkillTarget) -> PathBuf {
    let mut path = dir.to_path_buf();
    path.extend(target.skills_dir());
    path.push(NAME);
    path.push(FILE);
    path
}

/// Write the skill for `target` into the project at `dir`, replacing whatever
/// copy is there, a link included.
///
/// # Errors
///
/// When a link leads the skill's folder out of the project, or the file cannot
/// be written.
pub(crate) fn write(dir: &Path, target: SkillTarget) -> io::Result<()> {
    let path = path_in(dir, target);
    // A project may be anyone's, and a link in it may lead anywhere.
    if let Some(folder) = path_in(Path::new(""), target).parent() {
        stay_in(dir, folder)?;
    }
    match write_to(&path, &render(target))? {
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

fn render(target: SkillTarget) -> String {
    variant(TEMPLATE, Variant::Cli)
        .replace(VERSION_SLOT, VERSION)
        .replace(TARGET_SLOT, target.name())
}

/// The skill as the page's agent of `role` is given it: its web variant,
/// without the frontmatter an agent reads to find a skill.
pub(crate) fn web(role: WebRole) -> String {
    let skill = variant(
        TEMPLATE,
        match role {
            WebRole::Coordinator => Variant::Coordinator,
            WebRole::Worker => Variant::Worker,
        },
    );
    let body = skill
        .strip_prefix("---\n")
        .and_then(|rest| rest.split_once("\n---\n"))
        .map_or(skill.as_str(), |(_, body)| body);
    body.trim_start().to_string()
}

// Which of a template's blocks a skill keeps. A web block is kept by both
// of the page's roles.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Variant {
    Cli,
    Web,
    Coordinator,
    Worker,
}

impl Variant {
    fn keeps(self, block: Self) -> bool {
        block == self || (block == Self::Web && matches!(self, Self::Coordinator | Self::Worker))
    }
}

// `template` with the blocks for `keep` and the lines outside any block.
fn variant(template: &str, keep: Variant) -> String {
    let mut text = String::with_capacity(template.len());
    let mut block = None;
    for line in template.lines() {
        match line {
            CLI_BLOCK => block = Some(Variant::Cli),
            WEB_BLOCK => block = Some(Variant::Web),
            COORDINATOR_BLOCK => block = Some(Variant::Coordinator),
            WORKER_BLOCK => block = Some(Variant::Worker),
            END_BLOCK => block = None,
            _ if block.is_none_or(|block| keep.keeps(block)) => {
                text.push_str(line);
                text.push('\n');
            }
            _ => {}
        }
    }
    text
}

fn write_to(path: &Path, skill: &str) -> io::Result<Outcome> {
    let outcome = match fs::read_to_string(path) {
        Ok(existing) if existing == skill => return Ok(Outcome::Unchanged),
        Ok(_) => Outcome::Updated,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Outcome::Created,
        Err(e) => return Err(e),
    };
    atomic::replace(path, |out| out.write_all(skill.as_bytes()))?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Commands};
    use clap::Parser;
    use clap::error::ErrorKind;

    fn parts(path: &Path) -> Vec<String> {
        path.iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn each_agent_reads_the_skill_from_its_own_directory() {
        let proj = Path::new("proj");
        assert_eq!(
            parts(&path_in(proj, SkillTarget::Claude)),
            ["proj", ".claude", "skills", "concinnity", "SKILL.md"]
        );
        assert_eq!(
            parts(&path_in(proj, SkillTarget::Codex)),
            ["proj", ".agents", "skills", "concinnity", "SKILL.md"]
        );
    }

    #[test]
    fn a_fresh_project_gets_the_skill_and_a_second_write_changes_nothing() {
        for target in SkillTarget::ALL {
            let dir = tempfile::tempdir().unwrap();
            let path = path_in(dir.path(), target);
            let skill = render(target);
            assert_eq!(write_to(&path, &skill).unwrap(), Outcome::Created);
            assert_eq!(fs::read_to_string(&path).unwrap(), skill);
            assert_eq!(write_to(&path, &skill).unwrap(), Outcome::Unchanged);
        }
    }

    #[cfg(unix)]
    #[test]
    fn the_skill_is_not_written_through_a_link_out_of_the_project() {
        use std::os::unix::fs::symlink;

        let dir = concinnity_testing::TempTree::new();
        dir.write("outside/SKILL.md", "theirs");
        for (project, link) in [
            ("top", ".claude"),
            ("skills", ".claude/skills"),
            ("own", ".claude/skills/concinnity"),
        ] {
            let link = dir.join(project).join(link);
            fs::create_dir_all(link.parent().unwrap()).unwrap();
            symlink(dir.join("outside"), link).unwrap();
            let refused = write(&dir.join(project), SkillTarget::Claude);
            assert!(refused.is_err(), "{project}");
        }
        // A link at the file itself is replaced, and one that stays is used.
        let root = dir.join("file");
        fs::create_dir_all(root.join(".agents/skills/concinnity")).unwrap();
        fs::create_dir(root.join(".claude")).unwrap();
        symlink("../.agents/skills", root.join(".claude/skills")).unwrap();
        let path = path_in(&root, SkillTarget::Codex);
        symlink(dir.join("outside/SKILL.md"), &path).unwrap();
        write(&root, SkillTarget::Claude).unwrap();
        assert!(!path.is_symlink());
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            render(SkillTarget::Claude)
        );

        let outside = dir.join("outside");
        assert_eq!(
            fs::read_to_string(outside.join("SKILL.md")).unwrap(),
            "theirs"
        );
        assert_eq!(fs::read_dir(outside).unwrap().count(), 1);
    }

    #[test]
    fn both_agents_skills_live_side_by_side() {
        let dir = tempfile::tempdir().unwrap();
        for target in SkillTarget::ALL {
            write_to(&path_in(dir.path(), target), &render(target)).unwrap();
        }
        for target in SkillTarget::ALL {
            let path = path_in(dir.path(), target);
            assert_eq!(fs::read_to_string(&path).unwrap(), render(target));
        }
    }

    #[test]
    fn an_older_written_skill_is_refreshed() {
        for target in SkillTarget::ALL {
            let dir = tempfile::tempdir().unwrap();
            let path = path_in(dir.path(), target);
            let old = render(target).replace(VERSION, "0.0.1");
            write_to(&path, &old).unwrap();
            assert_eq!(write_to(&path, &render(target)).unwrap(), Outcome::Updated);
            assert_eq!(fs::read_to_string(&path).unwrap(), render(target));
        }
    }

    #[test]
    fn an_edited_skill_is_overwritten() {
        for target in SkillTarget::ALL {
            let dir = tempfile::tempdir().unwrap();
            let path = path_in(dir.path(), target);
            write_to(&path, "hand written\n").unwrap();
            assert_eq!(write_to(&path, &render(target)).unwrap(), Outcome::Updated);
            assert_eq!(fs::read_to_string(&path).unwrap(), render(target));
        }
    }

    // An agent reads the frontmatter only when it opens the file.
    #[test]
    fn the_frontmatter_names_and_describes_the_skill() {
        for target in SkillTarget::ALL {
            let skill = render(target);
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
    }

    #[test]
    fn the_version_and_target_are_filled_in() {
        for target in SkillTarget::ALL {
            let skill = render(target);
            assert!(!skill.contains(VERSION_SLOT));
            assert!(!skill.contains(TARGET_SLOT));
            assert!(skill.contains(&format!("cn {VERSION}.")));
            assert!(
                skill.contains(&format!("`cn install-skill {}`", target.name())),
                "{target:?}"
            );
        }
    }

    // The footer's refresh command writes the same agent's skill.
    #[test]
    fn each_target_name_parses_back_to_its_target() {
        for target in SkillTarget::ALL {
            let cli = Cli::try_parse_from(["cn", "install-skill", target.name()]).unwrap();
            let Commands::InstallSkill(a) = &cli.command else {
                panic!("expected install-skill");
            };
            assert_eq!(SkillTarget::from(a.target), target);
        }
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
                if line.starts_with("cn ") {
                    lines.push((line, true));
                }
            } else {
                let spans = line.split('`').skip(1).step_by(2);
                lines.extend(
                    spans
                        .filter(|span| span.starts_with("cn "))
                        .map(|span| (span, false)),
                );
            }
        }
        lines
    }

    #[test]
    fn a_variant_keeps_its_own_blocks_and_the_shared_lines() {
        let template = "a\n{cli}\nb\n{web}\nc\n{coordinator}\ne\n{worker}\nf\n{end}\nd\n";
        assert_eq!(variant(template, Variant::Cli), "a\nb\nd\n");
        assert_eq!(variant(template, Variant::Coordinator), "a\nc\ne\nd\n");
        assert_eq!(variant(template, Variant::Worker), "a\nc\nf\nd\n");
    }

    #[test]
    fn each_web_skill_names_its_tools_and_no_command() {
        let roles = [
            (
                WebRole::Coordinator,
                ["`docs`", "`plan`", "`ask`"].as_slice(),
                "`done`",
            ),
            (
                WebRole::Worker,
                ["`docs`", "`claim`", "`check`", "`ask`", "`done`"].as_slice(),
                "`plan`",
            ),
        ];
        for (role, tools, other) in roles {
            let skill = web(role);
            assert!(skill.starts_with("# Concinnity"), "{skill}");
            for tool in tools {
                assert!(skill.contains(tool), "{role:?} {tool}");
            }
            assert!(!skill.contains(other), "{role:?} {other}");
            assert!(command_lines(&skill).is_empty(), "{skill}");
            for marker in [
                CLI_BLOCK,
                WEB_BLOCK,
                COORDINATOR_BLOCK,
                WORKER_BLOCK,
                END_BLOCK,
                VERSION_SLOT,
            ] {
                assert!(!skill.contains(marker), "{marker}");
            }
        }
        for target in SkillTarget::ALL {
            let cli = render(target);
            assert!(!cli.contains("`done`"), "{target:?}");
            assert!(!cli.contains(END_BLOCK), "{target:?}");
        }
    }

    // A renamed command or flag fails here rather than in a user's project.
    #[test]
    fn every_command_the_skill_shows_parses() {
        for target in SkillTarget::ALL {
            let skill = render(target);
            let lines = command_lines(&skill);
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
    }

    // What an agent is told to build with has a page to read.
    #[test]
    fn every_type_named_for_how_it_looks_has_a_page() {
        let (_, looks) = TEMPLATE.split_once("\n## How it looks\n").unwrap();
        let (looks, _) = looks.split_once("\n## Rules\n").unwrap();
        let types: Vec<&str> = looks
            .split('`')
            .skip(1)
            .step_by(2)
            .filter(|name| name.starts_with(char::is_uppercase))
            .collect();
        assert!(types.contains(&"Surface"), "{types:?}");
        for name in types {
            crate::docs::topic_page(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }

    // Each page the skill names exists, and each word it searches for finds one.
    #[test]
    fn every_page_and_search_the_skill_shows_finds_something() {
        let (searches, topics): (Vec<&str>, Vec<&str>) = command_lines(TEMPLATE)
            .into_iter()
            .filter(|&(_, example)| example)
            .filter_map(|(line, _)| line.strip_prefix("cn docs "))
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
