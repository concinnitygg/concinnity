//! Workspace tasks for a Concinnity checkout, run through `cargo xtask`.

mod bump;
mod ci;
mod cmd;
mod docs;
mod links;
mod manifest;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "cargo xtask",
    about = "Workspace tasks for a Concinnity checkout"
)]
struct Cli {
    #[command(subcommand)]
    task: Task,
}

#[derive(Subcommand)]
enum Task {
    /// Run the checks CI runs: the named steps, or with none named, the
    /// pre-PR lane
    ///
    /// The lane runs every step but build, and runs deny and web only when the
    /// change since the base calls for them. It stops at the first failure and
    /// ends with a summary of what ran and what was skipped.
    Ci {
        /// Steps to run, in lane order whatever order they are given in
        #[arg(value_enum, conflicts_with = "all")]
        steps: Vec<ci::Step>,
        /// Run every step, whatever changed
        #[arg(long)]
        all: bool,
        /// Leave out a step; may be repeated
        #[arg(long, value_enum, value_name = "STEP", hide_possible_values = true)]
        skip: Vec<ci::Step>,
        /// What the lane compares the checkout with, through their merge base
        #[arg(long, value_name = "REF", default_value = "origin/main")]
        base: String,
    },
    /// Set every workspace crate to VERSION: the workspace version, its `=`
    /// pins, and Cargo.lock
    ///
    /// Fails, leaving both files as they were, when anything else in
    /// Cargo.lock would move.
    Bump {
        /// The new version, such as 0.22.0 or 0.22.0-rc.1
        version: String,
    },
    /// Regenerate the reference pages under docs/user/ from this checkout
    Docs {
        /// Change nothing, and fail when a page differs from the generator
        #[arg(long)]
        check: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let root = workspace_root();
    let result = match cli.task {
        Task::Ci {
            steps,
            all,
            skip,
            base,
        } => ci::run(
            &root,
            &ci::Options {
                steps,
                all,
                skip,
                base,
            },
        ),
        Task::Bump { version } => bump::run(&root, &version),
        Task::Docs { check } => docs::run(&root, check),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

// The checkout this crate sits in, two levels above its manifest.
fn workspace_root() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest
        .ancestors()
        .nth(2)
        .unwrap_or(manifest)
        .to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    // A published crate pinned to anything but the workspace version would be
    // released against another release of its siblings.
    #[test]
    fn every_workspace_crate_is_pinned_to_the_workspace_version_or_unpublished() {
        let root = workspace_root();
        let manifest = fs::read_to_string(root.join("Cargo.toml")).unwrap();
        let version = manifest::workspace_version(&manifest).unwrap();
        let crates: Vec<_> = manifest::workspace_deps(&manifest)
            .unwrap()
            .into_iter()
            .filter(|dep| dep.path.is_some())
            .collect();
        assert!(!crates.is_empty());
        for dep in crates {
            if let Some(pin) = dep.version {
                assert_eq!(pin, format!("={version}"), "{}", dep.name);
            } else {
                let path = root.join(dep.path.unwrap()).join("Cargo.toml");
                let own = fs::read_to_string(&path).unwrap();
                assert!(
                    manifest::is_unpublished(&own).unwrap(),
                    "{} has no version pin, so it must not be published",
                    dep.name
                );
            }
        }
    }

    #[test]
    fn the_command_line_is_well_formed() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }
}
