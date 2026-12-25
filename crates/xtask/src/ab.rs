// `cargo xtask ab`: run an app from this checkout and from a git ref, and
// compare the frames they draw and the time they take.

mod base;
mod summary;

use std::io;
use std::path::{Path, PathBuf};

use crate::app::{App, RunArgs, build_cn, seconds};
use crate::cmd;
use crate::launch::{Launch, Purpose, hold};
use crate::report::Report;
use base::Base;
use summary::{Run, Runs};

#[derive(clap::Args)]
pub(crate) struct Args {
    #[command(flatten)]
    run: RunArgs,
    /// The git ref to compare this checkout with
    #[arg(long, value_name = "REF", default_value = "origin/main")]
    base: String,
    /// Seconds into a run to stop measuring its times at
    #[arg(long, value_name = "SECONDS", default_value = "10", value_parser = seconds)]
    stop_at: f32,
    /// How many times to run each side; one says nothing of the noise
    #[arg(long, value_name = "N", default_value = "3", value_parser = clap::value_parser!(u32).range(1..))]
    repeats: u32,
}

pub(crate) fn run(root: &Path, args: &Args) -> io::Result<()> {
    let app = args.run.app(root)?;
    let (_held, folder) = hold(root)?;
    let folder = folder.join("ab");
    let base = Base::check_out(
        root,
        &folder.join("base"),
        &args.base,
        &app,
        !args.run.foreground,
    )?;
    let before = Side {
        name: "before",
        cn: build_cn(&base.tree, Some(&base.target), args.run.release)?,
        app: base.app.clone(),
    };
    let after = Side {
        name: "after",
        cn: build_cn(root, None, args.run.release)?,
        app,
    };

    let short = &base.commit[..base.commit.len().min(9)];
    println!("app     {}", after.app.file.display());
    println!("before  {} ({})", args.base, short);
    println!("after   {}", checkout(root)?);
    let mut runs = Runs::default();
    for round in 1..=args.repeats {
        // Which side goes first alternates, so that a machine that slows as it
        // warms up does not count against one of them.
        let (first, second) = if round % 2 == 1 {
            (&before, &after)
        } else {
            (&after, &before)
        };
        for side in [first, second] {
            println!("run {round} of {}: {}", args.repeats, side.name);
            let run = side.run(&folder, round, args)?;
            if side.name == before.name {
                runs.before.push(run);
            } else {
                runs.after.push(run);
            }
        }
    }
    runs.print(args.run.at)?;
    println!("\nframes, reports and logs are in {}", folder.display());
    println!(
        "the build of {short} is kept in {}; delete that folder to clear it",
        base.folder.display()
    );
    Ok(())
}

// One of the two builds, and the app as it has it.
struct Side {
    name: &'static str,
    cn: PathBuf,
    app: App,
}

impl Side {
    // Run the app twice, since a run that saves the same frame each time has
    // no frame times to give.
    fn run(&self, folder: &Path, round: u32, args: &Args) -> io::Result<Run> {
        let folder = folder.join(self.name);
        let flags = args.run.flags();
        let launch = |name: &str, purpose| {
            Launch {
                cn: &self.cn,
                app: &self.app,
                out: &folder.join(round.to_string()).join(name),
                state: &folder.join("state"),
                purpose,
                // It costs time, and would measure itself.
                validate: false,
                flags: &flags,
                timeout: args.run.timeout(),
            }
            .run()
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", self.name)))
        };
        let frame = launch("frame", Purpose::Frame(args.run.at))?;
        let times = launch("times", Purpose::Times(args.stop_at))?;
        Ok(Run {
            frame: frame.file().to_path_buf(),
            report: Report::read(times.file())?,
        })
    }
}

// What the checkout at `root` is, as a person would name it.
fn checkout(root: &Path) -> io::Result<String> {
    let commit = cmd::git(root, &["rev-parse", "--short", "HEAD"])?;
    let changes = cmd::git(root, &["status", "--porcelain"])?;
    Ok(format!(
        "this checkout ({}{})",
        commit.trim(),
        if changes.is_empty() {
            ""
        } else {
            " and uncommitted changes"
        }
    ))
}
