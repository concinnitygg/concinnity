// `cargo xtask docs`: runs the reference docs generator, the `docs` binary,
// which builds apart from this one because it links the engine.

use std::io;
use std::path::Path;

use crate::cmd;

/// Bring the reference pages under `root` up to date, or with `check`, fail
/// when one is not.
pub(crate) fn run(root: &Path, check: bool) -> io::Result<()> {
    let mut args = vec![
        "run",
        "--locked",
        "--quiet",
        "--package",
        "xtask",
        "--features",
        "docs",
        "--bin",
        "docs",
    ];
    if check {
        args.extend(["--", "--check"]);
    }
    cmd::run(root, "cargo", &args)
}
