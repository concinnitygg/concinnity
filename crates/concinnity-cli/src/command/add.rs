//! Target wrapper around `concinnity_api::authoring::add_to_path`.
//!
//! Adds to the file `-f` names, else the project's application. With no
//! application, it starts one in a file at the top of the project named after
//! the project's folder, and gives it a `.gitignore` beside it, unless the
//! settings say not to. An application found, rather than named, is not changed
//! through a link out of the project.

use std::path::Path;

use concinnity_api::authoring::{AppFile, add_to_app, add_to_path};
use concinnity_api::project::Target;

/// Add the assets `targets` name to the file `target` names. An application
/// this starts gets a `.gitignore` with the folders in `ignore` too, or none
/// without any.
pub(crate) fn add(
    target: Target<'_>,
    name: Option<&str>,
    targets: &[String],
    template: Option<&str>,
    ignore: Option<&[String]>,
) -> std::io::Result<()> {
    if let Some(path) = target.find_to_change()? {
        return add_to_path(&path, name, targets, template);
    }
    let folder = concinnity_api::project::folder_or_cwd();
    let app = AppFile::first(&folder)?;
    let root = Path::new("");
    for line in add_to_app(&folder, root, &app, name, targets, template, ignore)? {
        println!("{line}");
    }
    Ok(())
}
