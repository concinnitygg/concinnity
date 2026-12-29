// In-memory world authoring + build orchestration.
//
// The add / rm / check / build operations on a .jsonl file, plus the templates
// bridge, used by this crate's `command` layer and the API.

mod add;
mod application;
mod build;
mod check;
mod directory;
mod locate;
mod rm;
mod template_spec;

pub(crate) use add::{EXTENSIONS, add_in, add_to_path};
pub(crate) use application::{AppFile, add_to_app, add_to_project, app_config_line, app_file};
pub(crate) use build::{
    build_world_and_assets, build_world_file_as, build_world_file_for, build_world_from_str,
    isolated, world_from_assets,
};
pub(crate) use check::{
    check_at_path, check_located, report_validation_errors, validate, validation_failed,
};
pub(crate) use locate::{includes, locate, named, slashed, sourced, sourced_and_broken, top_files};
pub(crate) use rm::rm_at_path;
