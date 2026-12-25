// `cargo xtask noise`: how much a picture that should hold still changes from
// one frame to the next.

mod drift;

use std::io;
use std::path::{Path, PathBuf};

use crate::app::{RunArgs, build_cn};
use crate::image::{Image, write_gray};
use crate::launch::{Launch, MOST_FRAMES, Purpose, hold};
use drift::Drift;

// A room lit mostly by bounced light, in which nothing moves.
const STILL_ROOM: &str = "crates/xtask/worlds/still_room.jsonl";
// The preset a run draws on unless its flags name one, so that a machine's GPU
// does not pick it: the lowest with every pass on.
const QUALITY: [&str; 2] = ["--graphics-quality", "high"];
// Where the picture drifts, in the output folder.
const MAP: &str = "drift.png";

#[derive(clap::Args)]
pub(crate) struct Args {
    #[command(flatten)]
    run: RunArgs,
    /// How many frames in a row to compare
    #[arg(long, value_name = "N", default_value = "24", value_parser = clap::value_parser!(u16).range(2..=MOST_FRAMES as i64))]
    frames: u16,
    /// The most of the picture that may drift, in percent
    #[arg(long, value_name = "PERCENT", default_value = "4", value_parser = percent)]
    max: f64,
    /// The folder to save the frames, drift.png and run.log in, over any there
    /// [default: target/xtask/noise]
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
}

fn percent(value: &str) -> Result<f64, String> {
    value
        .parse()
        .ok()
        .filter(|p| (0.0..=100.0).contains(p))
        .ok_or_else(|| "not a percentage".to_string())
}

pub(crate) fn run(root: &Path, args: &Args) -> io::Result<()> {
    let app = args.run.app_or(root, STILL_ROOM)?;
    let (_held, folder) = hold(root)?;
    let folder = folder.join("noise");
    let out = args
        .out
        .as_ref()
        .map_or_else(|| Ok(folder.clone()), std::path::absolute)?;
    let cn = build_cn(root, None, args.run.release)?;
    println!("running {}", app.file.display());
    let ran = Launch {
        cn: &cn,
        app: &app,
        out: &out,
        state: &folder.join("state"),
        purpose: Purpose::Frames(args.run.at, args.frames),
        validate: false,
        flags: &flags(&args.run.flags()),
        timeout: args.run.timeout(),
    }
    .run()?;

    let mut drift = Drift::default();
    for file in &ran.files {
        drift.add(&Image::read(file)?)?;
    }
    let map = out.join(MAP);
    write_gray(&map, drift.width(), &drift.map())?;
    let share = drift.share() * 100.0;
    println!("frames  {} in {}", ran.files.len(), out.display());
    println!("map     {}, brighter where it drifts more", map.display());
    println!(
        "drift   {share:.2}% of the picture, {:.1} levels at most",
        drift.most()
    );
    if share > args.max {
        return Err(io::Error::other(format!(
            "{share:.2}% of the picture drifts, more than {}%",
            args.max
        )));
    }
    Ok(())
}

// The person's flags, with the preset this command draws on unless they name
// one.
fn flags(given: &[String]) -> Vec<String> {
    let mut flags = given.to_vec();
    if !given.iter().any(|flag| flag.starts_with(QUALITY[0])) {
        flags.extend(QUALITY.map(String::from));
    }
    flags
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_run_draws_on_high_unless_told_otherwise() {
        let flags = |given: &[&str]| {
            let given: Vec<String> = given.iter().map(ToString::to_string).collect();
            super::flags(&given).join(" ")
        };
        assert_eq!(flags(&["--no-ssgi"]), "--no-ssgi --graphics-quality high");
        assert_eq!(
            flags(&["--graphics-quality=ultra"]),
            "--graphics-quality=ultra"
        );
    }
}
