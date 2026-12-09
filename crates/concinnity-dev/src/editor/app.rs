// How the `concinnity-editor` binary starts. It takes no arguments and sets no
// environment variables: what it opens comes from the editor's per-user
// directory. A launch opens on the recent-projects screen, unless that screen
// just asked for a project, in which case it opens that project.

use std::path::PathBuf;

use concinnity_engine::launch::{LaunchArgs, LaunchCommand};
use concinnity_host::store::paths::StateTree;

use super::projects;

/// One run of the editor app: the per-user directory it keeps its state in,
/// and the project it opens, if any.
pub struct EditorApp {
    home: PathBuf,
    // The project the recent-projects screen asked for, as an absolute path;
    // `None` opens that screen.
    project: Option<PathBuf>,
}

impl EditorApp {
    /// Find the editor's per-user directory and what this launch opens.
    ///
    /// # Errors
    ///
    /// Fails when the platform names no per-user directory to keep the
    /// editor's state in.
    pub fn resolve() -> std::io::Result<Self> {
        let home = projects::app_home().ok_or_else(|| {
            std::io::Error::other(
                "this platform names no per-user application directory for the editor's state",
            )
        })?;
        let project = projects::take_pending_open(&home);
        Ok(Self { home, project })
    }

    /// The state tree the session runs against: a project's content where it
    /// is, with its settings, saves, crash log, editor session and caches in
    /// its own folder in the per-user directory; the recent-projects screen
    /// has a folder there for its settings, crash log and caches.
    pub fn tree(&self) -> StateTree {
        match &self.project {
            Some(project) => projects::per_user_tree(project, &self.home),
            None => projects::picker_tree(&self.home),
        }
    }

    /// Open the editor on the project, or on the recent-projects screen.
    ///
    /// # Errors
    ///
    /// Returns the error the session failed with.
    pub fn run(&self, tree: &StateTree) -> std::io::Result<()> {
        let root = self.project.as_deref().unwrap_or(&self.home);
        // Shaders compile with the dxc `concinnity vendor` pinned, and the
        // launch loads the runtime SDKs it staged, which the renderer has to
        // know of before anything probes a device.
        crate::vendor::use_vendored_tools_from(root);
        crate::vendor::use_staged_runtime_from(root);
        let launch = LaunchArgs {
            command: LaunchCommand::Run,
            // Graphics validation is a development aid, asked for through
            // `concinnity`; the editor app never sets up the layers it needs.
            graphics_validation: Some(false),
            ..LaunchArgs::NONE
        };
        crate::run::select_graphics_api(&launch, tree);
        // The tree's caches keep compiled shaders between launches, the
        // recent-projects screen's included.
        crate::project::open(tree.clone());
        let Some(project) = &self.project else {
            return crate::editor::run_project_picker(launch, &self.home);
        };
        if let Err(e) = projects::remember(&self.home, project) {
            tracing::warn!("editor: could not record the project it opened: {e}");
        }
        crate::run_editor(launch)
    }
}
