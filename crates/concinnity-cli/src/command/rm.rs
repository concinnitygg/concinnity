//! Target wrapper around `concinnity_api::authoring::rm_at_path`.

use concinnity_api::authoring::rm_at_path;
use concinnity_api::project::Target;

/// Delete the asset named `name` from the file `target` names.
pub(crate) fn rm(target: Target<'_>, name: &str) -> std::io::Result<()> {
    rm_at_path(&target.resolve_to_change()?, name)
}
