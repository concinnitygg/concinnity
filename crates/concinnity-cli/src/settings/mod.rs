//! The tool's settings: what the person set for `cn` and the apps they run
//! with it, in `settings.json`. Their own file is in the per-user directory,
//! and a project's, in its `.concinnity/`, wins over it one setting at a time.
//! A flag on the command line wins over both.
//!
//!   field    what is known of a setting beside its value
//!   table    every setting, described once
//!   file     the person's file
//!   project  a project's file
//!   schema   the JSON schema of the files

mod field;
mod file;
mod project;
mod schema;
mod table;

use std::path::PathBuf;

use concinnity_engine::launch::{LaunchArgs, Preferences};

pub(crate) use field::{Field, FieldKind, Role, Scope, Tab};
pub(crate) use file::{FILE, kept_at};
pub(crate) use project::ProjectSettings;
pub(crate) use schema::{SCHEMA_URL, render as render_schema};
pub(crate) use table::{FIELDS, ToolSettings};

/// The port the server listens on unless something names another.
pub(crate) const DEFAULT_PORT: u16 = 8777;

/// What one prompt's agents may spend together unless a setting says
/// otherwise.
const DEFAULT_AGENT_BUDGET_USD: f64 = 3.0;

/// How many of a prompt's tasks run at once unless a setting says otherwise.
const DEFAULT_AGENT_WORKERS: u8 = 2;

/// The most of a prompt's tasks that may run at once.
const MOST_AGENT_WORKERS: u8 = 4;

/// How the server's page looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Theme {
    /// As the system does.
    System,
    Light,
    Dark,
}

/// One agent program's settings, each unset by default.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct AgentSettings {
    /// Where the program is, when it is not where it is looked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) path: Option<PathBuf>,
    /// The model it runs, or its own default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) model: Option<String>,
    /// How hard it thinks, as the program names it, or its own default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) effort: Option<String>,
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
    /// program, path, folder, model or effort as none.
    ///
    /// # Errors
    ///
    /// When one is not; what is blank is unset first all the same.
    pub(crate) fn check(&mut self) -> Result<(), String> {
        for text in [
            &mut self.agent,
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
        }
        let values = serde_json::to_value(&*self).map_err(|e| e.to_string())?;
        for field in FIELDS {
            field
                .check(&values[field.name])
                .map_err(|e| format!("{FILE}: {e}"))?;
        }
        Ok(())
    }

    /// The settings of the agent program `id`, each unset when none are kept.
    pub(crate) fn agent_settings(&self, id: &str) -> AgentSettings {
        self.agents.get(id).cloned().unwrap_or_default()
    }

    /// The launch `flags` asks for, with what they leave out taken from here.
    ///
    /// # Errors
    ///
    /// When these name a graphics API this tool does not know.
    pub(crate) fn launch_under(&self, flags: &LaunchArgs) -> Result<LaunchArgs, String> {
        let mut launch = flags.clone();
        if launch.graphics_api.is_none()
            && let Some(api) = &self.graphics_api
        {
            launch
                .set("graphics-api", Some(api))
                .map_err(|e| format!("{FILE}: {e}"))?;
        }
        launch.graphics_validation = launch.graphics_validation.or(self.graphics_validation);
        launch.screenshots_dir = launch
            .screenshots_dir
            .or_else(|| self.screenshots_dir.as_deref().and_then(unblank));
        Ok(launch)
    }

    /// What an app run under these settings is told of them: the defaults it
    /// may choose over, and the limits it is held to.
    pub(crate) fn preferences(&self) -> Preferences {
        Preferences {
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
