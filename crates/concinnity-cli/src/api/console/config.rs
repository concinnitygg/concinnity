//! The tool's config while the server runs: read and changed by the page, kept
//! in its file, and applied at once where the server can take it.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use concinnity_engine::launch::LaunchArgs;
use serde_json::{Value, json};

use crate::config::{FIELDS, ToolConfig};

/// The config the server runs with, and the file it is kept in.
#[derive(Debug)]
pub(in crate::api) struct LiveConfig {
    // `None` when this machine has nowhere to keep it.
    path: Option<PathBuf>,
    config: Mutex<ToolConfig>,
    mcp: AtomicBool,
    install_tools: AtomicBool,
}

impl LiveConfig {
    pub(in crate::api) fn new(config: ToolConfig, path: Option<PathBuf>) -> Self {
        Self {
            path,
            mcp: AtomicBool::new(config.mcp),
            install_tools: AtomicBool::new(config.install_tools),
            config: Mutex::new(config),
        }
    }

    /// Whether MCP clients are admitted now.
    pub(in crate::api) fn admits_mcp(&self) -> bool {
        self.mcp.load(Ordering::Relaxed)
    }

    /// Whether a session installs the shader tools it needs now.
    pub(in crate::api) fn installs_tools(&self) -> bool {
        self.install_tools.load(Ordering::Relaxed)
    }

    /// The config as it stands now.
    pub(in crate::api) fn current(&self) -> ToolConfig {
        self.lock().clone()
    }

    /// The config's values, as its file holds them.
    pub(in crate::api) fn values(&self) -> Value {
        serde_json::to_value(&*self.lock()).unwrap_or_default()
    }

    /// The config as a form shows it: where it is kept, its fields and their
    /// values.
    pub(in crate::api) fn describe(&self) -> Value {
        json!({
            "path": self.path.as_deref().map(Path::to_string_lossy),
            "fields": FIELDS,
            "values": self.values(),
        })
    }

    /// Change the settings `patch` names, keep the config in its file, apply
    /// what the server takes at once, and hand the config changed to
    /// `then` before any other change can come between. Returns it too.
    /// A project folder must exist unless the config listed it already.
    ///
    /// # Errors
    ///
    /// When `patch` names a setting the config has not, or a value it cannot
    /// take, or the file cannot be written.
    pub(in crate::api) fn change(
        &self,
        patch: &Value,
        then: impl FnOnce(&ToolConfig),
    ) -> Result<ToolConfig, String> {
        let patch = patch
            .as_object()
            .ok_or("the settings to change must be an object")?;
        let mut config = self.lock();
        let mut values = serde_json::to_value(&*config).map_err(|e| e.to_string())?;
        if let Value::Object(values) = &mut values {
            values.extend(patch.clone());
        }
        let mut changed: ToolConfig = serde_json::from_value(values).map_err(|e| e.to_string())?;
        changed.launch_under(&LaunchArgs::NONE)?;
        changed.check_agent()?;
        for project in &mut changed.projects {
            if !config.projects.contains(project) {
                *project = folder(project)?;
            }
        }
        self.keep(&changed)?;
        self.mcp.store(changed.mcp, Ordering::Relaxed);
        self.install_tools
            .store(changed.install_tools, Ordering::Relaxed);
        *config = changed.clone();
        then(&changed);
        Ok(changed)
    }

    /// Add `folder` to the config's projects, unless it lists it already, and
    /// hand the config to `then` as `change` does, saying whether this changed
    /// it.
    ///
    /// # Errors
    ///
    /// When the file cannot be written.
    pub(in crate::api) fn remember(
        &self,
        folder: &Path,
        then: impl FnOnce(&ToolConfig, bool),
    ) -> Result<(), String> {
        let mut config = self.lock();
        if config.projects.iter().any(|known| known == folder) {
            then(&config, false);
            return Ok(());
        }
        let mut changed = config.clone();
        changed.projects.push(folder.to_path_buf());
        self.keep(&changed)?;
        *config = changed;
        then(&config, true);
        Ok(())
    }

    /// Take `folder` out of the config's projects, if it lists it, and hand
    /// the config to `then` as `remember` does.
    ///
    /// # Errors
    ///
    /// When the file cannot be written.
    pub(in crate::api) fn forget(
        &self,
        folder: &Path,
        then: impl FnOnce(&ToolConfig, bool),
    ) -> Result<(), String> {
        let mut config = self.lock();
        if !config.projects.iter().any(|known| known == folder) {
            then(&config, false);
            return Ok(());
        }
        let mut changed = config.clone();
        changed.projects.retain(|known| known != folder);
        self.keep(&changed)?;
        *config = changed;
        then(&config, true);
        Ok(())
    }

    fn keep(&self, config: &ToolConfig) -> Result<(), String> {
        let path = self
            .path
            .as_deref()
            .ok_or("this machine has no per-user folder to keep the config in")?;
        config.save(path).map_err(|e| e.to_string())
    }

    fn lock(&self) -> MutexGuard<'_, ToolConfig> {
        self.config.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// `path` as a project is kept: the folder's canonical path.
///
/// # Errors
///
/// When `path` is no folder.
pub(in crate::api) fn folder(path: &Path) -> Result<PathBuf, String> {
    let folder = path
        .canonicalize()
        .map_err(|e| format!("{} cannot be opened: {e}", path.display()))?;
    if folder.is_dir() {
        Ok(folder)
    } else {
        Err(format!("{} is not a folder", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;
    use crate::config::FILE;

    fn live(dir: &TempTree) -> LiveConfig {
        LiveConfig::new(ToolConfig::default(), Some(dir.join(FILE)))
    }

    #[test]
    fn a_change_is_kept_and_mcp_follows_it_at_once() {
        let dir = TempTree::new();
        let config = live(&dir);
        assert!(config.admits_mcp());
        let changed = config
            .change(&json!({ "mcp": false, "graphics_api": "vulkan" }), |_| {})
            .unwrap();
        assert!(!changed.mcp && !config.admits_mcp());
        assert_eq!(ToolConfig::load_named(&dir.join(FILE)).unwrap(), changed);
        assert_eq!(config.values()["graphics_api"], "vulkan");

        assert!(config.installs_tools());
        config
            .change(&json!({ "install_tools": false }), |_| {})
            .unwrap();
        assert!(!config.installs_tools());
    }

    #[test]
    fn a_change_the_config_cannot_take_leaves_it_as_it_was() {
        let dir = TempTree::new();
        let config = live(&dir);
        for patch in [
            json!({ "prot": 9000 }),
            json!({ "mcp": "no" }),
            json!({ "graphics_api": "glide" }),
            json!({ "projects": [dir.join("missing")] }),
            json!(["mcp"]),
        ] {
            assert!(config.change(&patch, |_| {}).is_err(), "{patch}");
        }
        assert_eq!(
            config.values(),
            serde_json::to_value(ToolConfig::default()).unwrap()
        );
        assert!(!dir.join(FILE).exists());
    }

    #[test]
    fn projects_are_kept_by_their_canonical_folders() {
        let dir = TempTree::new();
        dir.write("arena/app.jsonl", b"");
        let config = live(&dir);
        let roundabout = dir.join("arena").join("..").join("arena");
        let changed = config
            .change(&json!({ "projects": [roundabout] }), |_| {})
            .unwrap();
        let arena = dir.join("arena").canonicalize().unwrap();
        assert_eq!(changed.projects, std::slice::from_ref(&arena));
        let kept = ToolConfig::load_named(&dir.join(FILE)).unwrap();
        assert_eq!(kept.projects, [arena]);
        let file = json!({ "projects": [dir.join("arena/app.jsonl")] });
        assert!(config.change(&file, |_| {}).is_err());
    }

    #[test]
    fn a_project_is_remembered_once() {
        let dir = TempTree::new();
        let config = live(&dir);
        config.remember(&dir.join("arena"), |_, _| {}).unwrap();
        config.remember(&dir.join("arena"), |_, _| {}).unwrap();
        let kept = ToolConfig::load_named(&dir.join(FILE)).unwrap();
        assert_eq!(kept.projects, [dir.join("arena")]);
    }

    #[test]
    fn with_nowhere_to_keep_it_nothing_changes() {
        let config = LiveConfig::new(ToolConfig::default(), None);
        assert!(config.change(&json!({ "mcp": false }), |_| {}).is_err());
        assert!(config.admits_mcp());
        assert!(config.describe()["path"].is_null());
        assert_eq!(config.describe()["fields"][0]["name"], "mcp");
    }
}
