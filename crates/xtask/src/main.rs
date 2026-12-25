//! Workspace tasks for a Concinnity checkout, run through `cargo xtask`.
//!
//! This binary links no engine crate, so it builds in seconds: a task that
//! needs the engine runs `cn` and reads the files it writes. Only the `docs`
//! binary, behind its feature, links one.

mod ab;
mod app;
mod bump;
mod capture;
mod ci;
mod cmd;
mod diff;
mod docs;
mod image;
mod launch;
mod links;
mod log;
mod manifest;
mod noise;
mod report;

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
    /// Run an app, save a frame of it and check its log
    ///
    /// Builds `cn` and runs FILE under `cn bench` to the moment the frame is
    /// saved at, with the graphics API's validation layer on. Fails when the
    /// run does, or when its log shows an error, a panic or a validation
    /// message. The run neither uses nor changes your settings and saves.
    Capture {
        #[command(flatten)]
        run: app::RunArgs,
        /// The folder to save frame.png and run.log in, over any there
        /// [default: target/xtask/capture]
        #[arg(long, value_name = "DIR")]
        out: Option<PathBuf>,
    },
    /// Score how far apart two images are, or two folders of images
    ///
    /// Prints the root mean square difference (0 to 1), the share of pixels
    /// that differ by more than 2 levels of 255, and the largest difference in
    /// levels. Transparency is ignored. Folders pair their .png files by name.
    Diff { before: PathBuf, after: PathBuf },
    /// Check that a still picture holds still from one frame to the next
    ///
    /// Builds `cn` and runs FILE to save frames in a row, then prints how much
    /// of the picture drifts over them: the share of its 8x8 pixel blocks whose
    /// brightness varies by more than 2 levels of 255. Fails when that is more
    /// than --max. Draws on the high graphics quality unless a flag after `--`
    /// names another. Motion counts as drift, so FILE must hold nothing in view
    /// that moves.
    ///
    /// A small flickering object, or a change slower than a few levels a
    /// second, can pass, so read the "levels at most" figure and drift.png as
    /// well. The share grows with --frames, and --max is set for 24. Compare
    /// runs of one machine only: a block covers less of a larger frame.
    Noise(noise::Args),
    /// Compare this checkout with a git ref: the frame each draws, and the
    /// time each takes
    ///
    /// Builds `cn` from both and runs FILE under each in turn. The ref is
    /// checked out under target/xtask/ab/base, apart from your branch, index
    /// and files, and its build is kept for the next comparison. A ref whose
    /// `cn bench` has no `--state-dir` and `--report` is too old and refused.
    Ab(ab::Args),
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
        Task::Capture { run, out } => capture::run(&root, &run, out.as_deref()),
        Task::Diff { before, after } => diff::run(&before, &after),
        Task::Noise(args) => noise::run(&root, &args),
        Task::Ab(args) => ab::run(&root, &args),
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
