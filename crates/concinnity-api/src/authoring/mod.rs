// In-memory world authoring + build orchestration.
//
// The add / rm / check / build operations on a .jsonl file, plus the templates
// bridge, used by `concinnity-cli`'s commands and the API.

mod add;
mod application;
mod build;
mod check;
mod directory;
mod locate;
mod rm;
mod template_spec;

pub use add::add_to_path;
pub(crate) use add::{EXTENSIONS, add_in};
pub use application::{AppFile, add_to_app};
pub(crate) use application::{add_to_project, app_config_line, app_file};
pub(crate) use build::{build_world_and_assets, build_world_file_for, isolated, world_from_assets};
pub use build::{build_world_file_as, build_world_from_str};
pub use check::{check_at_path, check_located, report_validation_errors};
pub(crate) use check::{validate, validation_failed};
pub(crate) use locate::{includes, locate, slashed, sourced, sourced_and_broken};
pub use locate::{named, top_files};
pub use rm::rm_at_path;
