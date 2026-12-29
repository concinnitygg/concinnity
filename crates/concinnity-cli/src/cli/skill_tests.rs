//! What the installed skill says of the command line, against the command line.

use clap::Parser;
use clap::error::ErrorKind;

use super::{Cli, Commands};
use concinnity_api::skill::SkillTarget;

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

// A renamed command or flag fails here rather than in a user's project.
#[test]
fn every_command_the_skill_shows_parses() {
    for target in SkillTarget::ALL {
        let dir = tempfile::tempdir().unwrap();
        concinnity_api::skill::write(dir.path(), target).unwrap();
        let folder = match target {
            SkillTarget::Claude => ".claude",
            SkillTarget::Codex => ".agents",
        };
        let path = dir.path().join(folder).join("skills/concinnity/SKILL.md");
        let skill = std::fs::read_to_string(path).unwrap();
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
