//! The implementations behind each `cn` subcommand: discovery and printing
//! wrappers over this crate's authoring API and the concinnity-cook compile
//! pipeline.
//!
//! This is where stdout lives. The authoring API returns values and errors; a
//! command resolves which file was meant, calls it, and formats the result for
//! a terminal. Keeping that split means the same authoring call is equally
//! usable from the CLI and the API.

mod add;
mod app;
mod app_name;
mod check;
mod cook;
mod data_files;
mod docs;
mod explain;
pub(crate) mod export;
mod list;
mod rm;
mod skill;
mod target;
mod version;

pub(crate) use add::{
    add, add_to_project, app_config_line, app_file, folder_name, write_gitignore,
};
pub(crate) use app::{
    App, app_at, app_files, apps_under, no_application, project_files, stays_under,
};
pub(crate) use app_name::{first_app, free_names, title_from};
pub(crate) use check::check;
pub(crate) use cook::{Verbosity, cook, cook_path};
pub(crate) use data_files::{DATA_EXTENSION, DataFiles, data_files};
pub(crate) use docs::docs;
pub(crate) use explain::explain;
pub(crate) use list::{list, provenance};
pub(crate) use rm::rm;
pub(crate) use skill::{SkillTarget, WebRole, web as web_skill, write as write_skill};
pub(crate) use target::Target;
pub(crate) use version::{version, version_details};
