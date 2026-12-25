// `cargo xtask capture`: run an app, save a frame and check its log.

use std::io;
use std::path::{Path, PathBuf};

use crate::app::{RunArgs, build_cn};
use crate::image::Image;
use crate::launch::{Launch, Purpose, hold};

pub(crate) fn run(root: &Path, args: &RunArgs, out: Option<&Path>) -> io::Result<()> {
    let app = args.app(root)?;
    let (_held, folder) = hold(root)?;
    let folder = folder.join("capture");
    let out: PathBuf = out.map_or_else(|| Ok(folder.clone()), std::path::absolute)?;
    let cn = build_cn(root, None, args.release)?;
    println!("running {}", app.file.display());
    let flags = args.flags();
    let ran = Launch {
        cn: &cn,
        app: &app,
        out: &out,
        state: &folder.join("state"),
        purpose: Purpose::Frame(args.at),
        validate: true,
        flags: &flags,
        timeout: args.timeout(),
    }
    .run()?;
    let Image { width, height, .. } = Image::read(ran.file())?;
    println!("frame   {} ({width}x{height})", ran.file().display());
    println!("log     {}, no problems", ran.log.display());
    println!(
        "checked by the graphics API's validation layer: {}",
        if ran.validated { "yes" } else { "no" }
    );
    Ok(())
}
