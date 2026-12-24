// `cargo xtask ci`: the checks CI runs, one step at a time or the whole
// pre-PR lane.

use std::collections::BTreeSet;
use std::io;
use std::path::Path;

use clap::ValueEnum;

use crate::{cmd, docs, links, manifest};

/// One check, named as `cargo xtask ci <step>` takes it. The lane runs them in
/// this order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, ValueEnum)]
pub(crate) enum Step {
    /// cargo fmt --check
    Fmt,
    /// Check the relative links and anchors in the Markdown files
    Links,
    /// cargo deny check (lane: when a third-party crate or deny.toml changed)
    Deny,
    /// cargo clippy over every target and feature
    Clippy,
    /// cargo build over every target and feature (not in the lane)
    Build,
    /// cn vendor: stage the third-party binaries the tests need
    Vendor,
    /// cargo nextest, suites excluded
    Test,
    /// cargo nextest --profile suites
    Suites,
    /// cargo test --doc
    Doctest,
    /// cargo xtask docs --check
    Docs,
    /// pnpm install --frozen-lockfile, then pnpm run check (lane: when apps/,
    /// assets/ or a root pnpm file changed)
    Web,
}

/// What to run: `steps` alone when any are named, every step with `all`, and
/// otherwise the lane, which adds the conditional steps when the change since
/// `base` calls for them. `skip` drops steps from any of these.
pub(crate) struct Options {
    pub(crate) steps: Vec<Step>,
    pub(crate) all: bool,
    pub(crate) skip: Vec<Step>,
    pub(crate) base: String,
}

pub(crate) fn run(root: &Path, options: &Options) -> io::Result<()> {
    let plan = plan(root, options);
    let mut report = Vec::new();
    let mut failure = None;
    for (step, why_not) in plan {
        if let Some(why_not) = why_not {
            report.push(format!("skipped  {}: {why_not}", name(step)));
            continue;
        }
        if failure.is_some() {
            report.push(format!("not run  {}: an earlier step failed", name(step)));
            continue;
        }
        println!("\n== {} ==", name(step));
        match run_step(root, step) {
            Ok(()) => report.push(format!("ok       {}", name(step))),
            Err(e) => {
                report.push(format!("FAILED   {}: {e}", name(step)));
                failure = Some(step);
            }
        }
    }
    println!("\n== summary ==");
    for line in &report {
        println!("{line}");
    }
    match failure {
        Some(step) => Err(io::Error::other(format!(
            "step {} failed; rerun it alone with `cargo xtask ci {}`",
            name(step),
            name(step)
        ))),
        None => Ok(()),
    }
}

// Each step in order, with the reason it is skipped, if it is.
fn plan(root: &Path, options: &Options) -> Vec<(Step, Option<String>)> {
    let skip: BTreeSet<Step> = options.skip.iter().copied().collect();
    let named: BTreeSet<Step> = options.steps.iter().copied().collect();
    let lane = !options.all && named.is_empty();
    let changes = lane.then(|| Changes::since(root, &options.base));

    Step::value_variants()
        .iter()
        .filter(|step| options.all || lane || named.contains(step))
        .map(|&step| {
            let why_not = if skip.contains(&step) {
                Some("--skip".to_string())
            } else if lane && step == Step::Build {
                Some("not in the lane; clippy and the tests cover it".to_string())
            } else if let Some(changes) = &changes {
                changes.why_not(step)
            } else {
                None
            };
            (step, why_not)
        })
        .collect()
}

fn run_step(root: &Path, step: Step) -> io::Result<()> {
    const ALL: [&str; 2] = ["--locked", "--all-features"];
    let cargo = |args: &[&str]| cmd::run(root, "cargo", args);
    match step {
        Step::Fmt => cargo(&["fmt", "--all", "--check"]),
        Step::Links => links::run(root),
        Step::Deny => cargo(&["deny", "check"]),
        // A warning fails it, here as on CI, whose toolchain turns warnings
        // into errors for every step.
        Step::Clippy => cargo(
            &[
                &["clippy"],
                &ALL[..],
                &["--all-targets", "--workspace", "--", "-D", "warnings"],
            ]
            .concat(),
        ),
        // Leaves out this crate: its binary is running, and Windows refuses to
        // overwrite it. Clippy and the tests still cover it.
        Step::Build => cargo(
            &[
                &["build"],
                &ALL[..],
                &["--all-targets", "--workspace", "--exclude", "xtask"],
            ]
            .concat(),
        ),
        Step::Vendor => cargo(&[&["run"], &ALL[..], &["--", "vendor"]].concat()),
        Step::Test => cargo(
            &[
                &["nextest", "run"],
                &ALL[..],
                &["--all-targets", "--workspace"],
            ]
            .concat(),
        ),
        Step::Suites => cargo(
            &[
                &["nextest", "run"],
                &ALL[..],
                &["--workspace", "--profile", "suites"],
            ]
            .concat(),
        ),
        Step::Doctest => cargo(&[&["test"], &ALL[..], &["--doc", "--workspace"]].concat()),
        Step::Docs => docs::run(root, true),
        Step::Web => {
            cmd::run(root, "pnpm", &["install", "--frozen-lockfile"])?;
            cmd::run(root, "pnpm", &["run", "check"])
        }
    }
}

fn name(step: Step) -> String {
    step.to_possible_value()
        .map_or_else(|| format!("{step:?}"), |v| v.get_name().to_string())
}

// What changed since the base, as far as the lane's conditional steps care.
enum Changes {
    Known { base: String, deny: bool, web: bool },
    // Comparing with the base failed, so every conditional step runs.
    Unknown,
}

impl Changes {
    fn since(root: &Path, base: &str) -> Self {
        match Self::compare(root, base) {
            Ok(changes) => changes,
            Err(e) => {
                eprintln!("warning: could not compare with {base}, so every step runs: {e}");
                Self::Unknown
            }
        }
    }

    fn compare(root: &Path, base: &str) -> io::Result<Self> {
        let git = |args: &[&str]| cmd::output(root, "git", args);
        let merge_base = git(&["merge-base", "HEAD", base])?.trim().to_string();
        let mut files: Vec<String> = git(&["diff", "--name-only", &merge_base])?
            .lines()
            .map(str::to_string)
            .collect();
        files.extend(
            git(&["ls-files", "--others", "--exclude-standard"])?
                .lines()
                .map(str::to_string),
        );
        let lock_changed = files.iter().any(|f| f == "Cargo.lock")
            && match (
                git(&["show", &format!("{merge_base}:Cargo.lock")]),
                std::fs::read_to_string(root.join("Cargo.lock")),
            ) {
                (Ok(before), Ok(after)) => third_party_changed(&before, &after),
                _ => true,
            };
        Ok(Self::Known {
            base: base.to_string(),
            deny: lock_changed || files.iter().any(|f| f == "deny.toml"),
            web: files.iter().any(|f| touches_web(f)),
        })
    }

    fn why_not(&self, step: Step) -> Option<String> {
        let Self::Known { base, deny, web } = self else {
            return None;
        };
        match step {
            Step::Deny if !deny => Some(format!(
                "no third-party crate in Cargo.lock or deny.toml changed since {base}"
            )),
            Step::Web if !web => Some(format!(
                "nothing under apps/ or assets/ and no root pnpm file changed since {base}"
            )),
            _ => None,
        }
    }
}

// Whether the change from `before` to `after` adds, removes or moves a
// third-party package, as opposed to only the workspace's own crates.
// A lockfile that cannot be read counts as a change, so deny still runs.
fn third_party_changed(before: &str, after: &str) -> bool {
    let third_party = |lock: &str| -> Result<BTreeSet<manifest::LockPackage>, String> {
        Ok(manifest::lock_packages(lock)?
            .into_iter()
            .filter(|p| p.source.is_some())
            .collect())
    };
    match (third_party(before), third_party(after)) {
        (Ok(before), Ok(after)) => before != after,
        _ => true,
    }
}

fn touches_web(path: &str) -> bool {
    path.starts_with("apps/")
        || path.starts_with("assets/")
        || matches!(
            path,
            "package.json" | "pnpm-lock.yaml" | "pnpm-workspace.yaml"
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOCK: &str = r#"version = 4

[[package]]
name = "demo-core"
version = "0.4.1"

[[package]]
name = "libm"
version = "0.2.15"
source = "registry+https://github.com/rust-lang/crates.io-index"
"#;

    #[test]
    fn a_workspace_version_change_is_not_a_third_party_change() {
        let bumped = LOCK.replace("0.4.1", "0.5.0");
        assert!(!third_party_changed(LOCK, &bumped));
    }

    #[test]
    fn an_unreadable_lockfile_is_a_third_party_change() {
        assert!(third_party_changed(LOCK, "[[package"));
    }

    #[test]
    fn a_moved_or_added_registry_crate_is_a_third_party_change() {
        assert!(third_party_changed(LOCK, &LOCK.replace("0.2.15", "0.2.16")));
        let added = format!(
            "{LOCK}\n[[package]]\nname = \"zip\"\nversion = \"9.0.0\"\nsource = \"registry+x\"\n"
        );
        assert!(third_party_changed(LOCK, &added));
    }

    #[test]
    fn the_web_step_follows_apps_and_the_pnpm_files() {
        assert!(touches_web("apps/web/src/main.ts"));
        assert!(touches_web("assets/logo-small.svg"));
        assert!(touches_web("package.json"));
        assert!(touches_web("pnpm-lock.yaml"));
        assert!(touches_web("pnpm-workspace.yaml"));
        assert!(!touches_web("crates/concinnity-web/src/lib.rs"));
        assert!(!touches_web("docs/apps.md"));
    }

    fn known(deny: bool, web: bool) -> Changes {
        Changes::Known {
            base: "origin/main".to_string(),
            deny,
            web,
        }
    }

    #[test]
    fn the_lane_skips_unneeded_conditional_steps() {
        let quiet = known(false, false);
        assert!(quiet.why_not(Step::Deny).is_some());
        assert!(quiet.why_not(Step::Web).is_some());
        assert!(quiet.why_not(Step::Suites).is_none());

        let busy = known(true, true);
        assert!(busy.why_not(Step::Deny).is_none());
        assert!(busy.why_not(Step::Web).is_none());

        let unknown = Changes::Unknown;
        assert!(unknown.why_not(Step::Deny).is_none());
    }

    #[test]
    fn named_steps_run_in_lane_order_and_skip_drops_them() {
        let options = Options {
            steps: vec![Step::Test, Step::Fmt, Step::Test],
            all: false,
            skip: vec![Step::Test],
            base: "origin/main".to_string(),
        };
        let plan = plan(Path::new("."), &options);
        assert_eq!(
            plan,
            [(Step::Fmt, None), (Step::Test, Some("--skip".to_string()))]
        );
    }

    #[test]
    fn every_step_has_a_name_its_command_line_takes() {
        for &step in Step::value_variants() {
            assert_eq!(Step::from_str(&name(step), false), Ok(step));
        }
        assert_eq!(name(Step::Doctest), "doctest");
    }
}
