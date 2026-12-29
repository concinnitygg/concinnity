//! The implementations behind each `cn` subcommand: discovery and printing
//! wrappers over `concinnity-api`'s authoring API and the concinnity-cook
//! compile pipeline.
//!
//! The authoring API returns values and errors; a command resolves which file
//! was meant, calls it, and formats the result for a terminal. Keeping that
//! split means the same authoring call is equally usable from the CLI and the
//! API.

mod add;
mod check;
mod cook;
mod docs;
mod explain;
mod list;
mod rm;
#[cfg(all(test, unix))]
mod tests;
mod version;

pub(crate) use add::add;
pub(crate) use check::check;
pub(crate) use cook::cook;
pub(crate) use docs::docs;
pub(crate) use explain::explain;
pub(crate) use list::{list, provenance};
pub(crate) use rm::rm;
pub(crate) use version::{version, version_details};
