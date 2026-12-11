//! The implementations behind each `cn` subcommand: discovery and printing
//! wrappers over this crate's authoring API and the concinnity-cook compile
//! pipeline.
//!
//! This is where stdout lives. The authoring API returns values and errors; a
//! command resolves which file was meant, calls it, and formats the result for
//! a terminal. Keeping that split means the same authoring call is equally
//! usable from the editor and the API.

mod add;
mod app;
mod check;
mod claude_skill;
mod cook;
mod data_files;
mod docs;
mod explain;
pub(crate) mod export;
mod list;
mod new;
mod rm;
mod target;
mod version;

pub(crate) use add::add;
pub(crate) use app::{apps_under, no_application};
pub(crate) use check::check;
pub(crate) use claude_skill::write as write_claude_skill;
pub(crate) use cook::{Verbosity, cook, cook_path};
pub(crate) use docs::docs;
pub(crate) use explain::explain;
pub(crate) use list::{list, provenance};
pub(crate) use new::{init, new, write_starter};
pub(crate) use rm::rm;
pub(crate) use target::Target;
pub(crate) use version::{version, version_details};
