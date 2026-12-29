//! The tool's settings: what the person set for `cn` and the apps they run
//! with it, in `settings.json`. Their own file is in the per-user directory,
//! and a project's, in its `.concinnity/`, wins over it one setting at a time.
//! A flag on the command line wins over both.
//!
//!   field    what is known of a setting beside its value
//!   table    every setting, described once
//!   file     the person's file
//!   project  a project's file
//!   folder   the folders either names in a project
//!   schema   the JSON schema of the files

mod field;
mod file;
mod folder;
mod project;
mod schema;
mod table;

use std::path::{Path, PathBuf};

use concinnity_engine::launch::{DEFAULT_SCREENSHOTS_DIR, LaunchArgs, Preferences};

pub(crate) use field::{Field, FieldKind, Role, Scope, Tab};
pub use file::{FILE, kept_at};
pub(crate) use folder::reserved;
pub(crate) use project::{ProjectSettings, assets_dir_in};
pub(crate) use schema::{SCHEMA_URL, render as render_schema};
pub(crate) use table::FIELDS;
pub use table::ToolSettings;

/// The folder of a project that holds what a person authors, unless the
/// project's settings name another.
pub(crate) const DEFAULT_ASSETS_DIR: &str = "assets";

/// Where `cn export` writes when no `--out` is given and the settings name no
/// folder.
pub(crate) const DEFAULT_EXPORT_DIR: &str = "dist";

/// The port the server listens on unless something names another.
pub const DEFAULT_PORT: u16 = 8777;

/// How many of a prompt's tasks run at once unless a setting says otherwise.
const DEFAULT_AGENT_WORKERS: u8 = 4;

// How many days a prompt can be undone for, unless the settings say.
const DEFAULT_UNDO_KEEP_DAYS: u16 = 30;

/// The most of a prompt's tasks that may run at once.
const MOST_AGENT_WORKERS: u8 = 50;

/// How the server's page looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Theme {
    /// As the system does.
    System,
    /// Light, whatever the system does.
    Light,
    /// Dark, whatever the system does.
    Dark,
}

/// One agent program's settings, each unset by default.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct AgentSettings {
    /// Where the program is, when it is not where it is looked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) path: Option<PathBuf>,
    /// The model it runs, or its own default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) model: Option<String>,
    /// How hard it thinks, as the program names it, or its own default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) effort: Option<String>,
    /// How fast it runs, as the program names it, or its own default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) speed: Option<String>,
    /// Whether it thinks, for a model that can go without, or its own default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) thinking: Option<bool>,
}

impl ToolSettings {
    // Take an earlier version's Claude Code settings as Claude Code's own,
    // unless they are set there already.
    fn adopt_earlier(&mut self) {
        let (path, model) = (self.claude_path.take(), self.agent_model.take());
        if path.is_none() && model.is_none() {
            return;
        }
        let claude = self.agents.entry("claude".to_string()).or_default();
        claude.path = claude.path.take().or(path);
        claude.model = claude.model.take().or(model);
    }

    /// Check that each setting is within what it may hold, taking a blank
    /// program, path, folder, model, effort or speed as none.
    ///
    /// # Errors
    ///
    /// When one is not; what is blank is unset first all the same.
    pub(crate) fn check(&mut self) -> Result<(), String> {
        for text in [
            &mut self.agent,
            &mut self.assets_dir,
            &mut self.screenshots_dir,
            &mut self.export_dir,
        ] {
            *text = text.as_deref().and_then(unblank);
        }
        for settings in self.agents.values_mut() {
            settings.path = settings
                .path
                .take()
                .filter(|path| !path.as_os_str().is_empty());
            settings.model = settings.model.as_deref().and_then(unblank);
            settings.effort = settings.effort.as_deref().and_then(unblank);
            settings.speed = settings.speed.as_deref().and_then(unblank);
        }
        let values = serde_json::to_value(&*self).map_err(|e| e.to_string())?;
        for field in FIELDS {
            field
                .check(&values[field.name])
                .map_err(|e| format!("{FILE}: {e}"))?;
        }
        self.check_assets_apart()
    }

    // Check that neither folder the tools write to in a project is its assets
    // folder, whose names differ only by case on some file systems.
    fn check_assets_apart(&self) -> Result<(), String> {
        let assets = self.assets_dir.as_deref().unwrap_or(DEFAULT_ASSETS_DIR);
        for (name, folder) in [
            ("screenshots_dir", self.screenshots_folder_named()),
            ("export_dir", self.export_folder_named()),
        ] {
            let same = Path::new(&folder)
                .components()
                .filter(|part| !matches!(part, std::path::Component::CurDir))
                .map(|part| part.as_os_str().to_string_lossy().to_lowercase())
                .eq([assets.to_lowercase()]);
            if same {
                return Err(format!(
                    "{FILE}: {name} is the assets folder, {assets}; what is written there \
                     would be read as the project's content"
                ));
            }
        }
        Ok(())
    }

    /// The settings of the agent program `id`, each unset when none are kept.
    pub(crate) fn agent_settings(&self, id: &str) -> AgentSettings {
        self.agents.get(id).cloned().unwrap_or_default()
    }

    /// The launch `flags` asks for in the project at `project`, with what they
    /// leave out taken from here. The screenshots folder stays unset when nothing
    /// sets it, and the default it then means is checked all the same.
    ///
    /// # Errors
    ///
    /// When no flag names the screenshots folder and it leads out of the project.
    pub fn launch_under(&self, flags: &LaunchArgs, project: &Path) -> Result<LaunchArgs, String> {
        let mut launch = flags.clone();
        launch.graphics_validation = launch.graphics_validation.or(self.graphics_validation);
        if launch.screenshots_dir.is_none() {
            launch.screenshots_dir = self.screenshots_dir.as_deref().and_then(unblank);
            folder::check_links(
                project,
                "screenshots_dir",
                &self.screenshots_folder_named(),
                "--screenshots-dir",
            )?;
        }
        Ok(launch)
    }

    /// The folder `cn export` writes to in the project at `project` when no
    /// flag names one.
    ///
    /// # Errors
    ///
    /// When it leads out of the project.
    pub fn export_folder(&self, project: &Path) -> Result<String, String> {
        let out = self.export_folder_named();
        folder::check_links(project, "export_dir", &out, "--out")?;
        Ok(out)
    }

    fn export_folder_named(&self) -> String {
        self.export_dir
            .as_deref()
            .and_then(unblank)
            .unwrap_or_else(|| DEFAULT_EXPORT_DIR.to_string())
    }

    fn screenshots_folder_named(&self) -> String {
        self.screenshots_dir
            .as_deref()
            .and_then(unblank)
            .unwrap_or_else(|| DEFAULT_SCREENSHOTS_DIR.to_string())
    }

    /// The folders in a project that screenshots and exports are written to,
    /// for its `.gitignore`, or `None` when it is to be given none.
    pub fn ignored_folders(&self) -> Option<Vec<String>> {
        self.write_gitignore.then(|| {
            [self.screenshots_folder_named(), self.export_folder_named()]
                .into_iter()
                .filter(|named| folder::stays(named))
                .collect()
        })
    }

    /// What an app run under these settings is told of them: the defaults it
    /// may choose over, and the limits it is held to.
    pub fn preferences(&self) -> Preferences {
        Preferences {
            graphics_api: self.graphics_api,
            window_mode: self.window_mode,
            hud: (!self.hud).then_some(false),
            limit_fps: self.limit_fps,
            max_memory_mb: self.max_memory_mb,
            job_threads: self.job_threads,
        }
    }
}

/// `text` trimmed, or none when that leaves nothing.
pub(crate) fn unblank(text: &str) -> Option<String> {
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

#[cfg(test)]
mod tests;
