//! The tool's settings while the server runs: read and changed by the page,
//! for all projects or for one, kept in their files, and applied at once where
//! the server can take them.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::settings::{FIELDS, ProjectSettings, Scope, Tab, ToolSettings};

/// The person's settings the server runs with, and the file they are kept in. A
/// project's are read from its own file each time they are asked for, so an
/// edit to it counts at once.
#[derive(Debug)]
pub(in crate::api) struct LiveSettings {
    // `None` when this machine has nowhere to keep them.
    path: Option<PathBuf>,
    settings: Mutex<ToolSettings>,
    mcp: AtomicBool,
}

impl LiveSettings {
    pub(in crate::api) fn new(settings: ToolSettings, path: Option<PathBuf>) -> Self {
        Self {
            path,
            mcp: AtomicBool::new(settings.mcp),
            settings: Mutex::new(settings),
        }
    }

    /// Whether MCP clients are admitted now.
    pub(in crate::api) fn admits_mcp(&self) -> bool {
        self.mcp.load(Ordering::Relaxed)
    }

    /// The person's settings as they stand now.
    pub(in crate::api) fn current(&self) -> ToolSettings {
        self.lock().clone()
    }

    /// The settings as they stand now in the project at `folder`, with a
    /// warning logged of any its file holds that are not its to set.
    ///
    /// # Errors
    ///
    /// When the project's file cannot be read or used.
    pub(in crate::api) fn in_project(&self, folder: &Path) -> Result<ToolSettings, String> {
        let (settings, ignored) = self.current().in_project(folder)?;
        if let Some(ignored) = ignored {
            tracing::warn!("{ignored}");
        }
        Ok(settings)
    }

    /// The person's settings as a form shows them: where they are kept, the
    /// fields, and their values.
    pub(in crate::api) fn describe(&self) -> Value {
        described(self.path.as_deref(), &self.current(), false)
    }

    /// The settings of the project at `folder` as a form shows them, with the
    /// ones it sets over the person's as `overridden`, the limits the person's
    /// hold it under as `held`, and what is wrong with its file as `ignored`.
    ///
    /// # Errors
    ///
    /// When the project's file cannot be read or used.
    pub(in crate::api) fn describe_project(&self, folder: &Path) -> Result<Value, String> {
        let project = ProjectSettings::load(folder).map_err(|e| e.to_string())?;
        let user = self.current();
        let mut form = described(Some(project.path()), &project.over(&user)?, true);
        form["overridden"] = json!(project.overridden());
        form["held"] = Value::Object(project.held(&user));
        form["ignored"] = json!(project.ignored());
        Ok(form)
    }

    /// Change the settings `patch` names, keep them all in their file, apply
    /// what the server takes at once, and hand the settings changed to
    /// `then` before any other change can come between. Returns them too.
    /// A project folder must exist unless the settings listed it already.
    ///
    /// # Errors
    ///
    /// When `patch` names what is not a setting, or a value one cannot take, or
    /// the file cannot be written.
    pub(in crate::api) fn change(
        &self,
        patch: &Value,
        then: impl FnOnce(&ToolSettings),
    ) -> Result<ToolSettings, String> {
        let patch = named(patch)?;
        if let Some(field) = FIELDS
            .iter()
            .find(|f| f.scope == Scope::ProjectOnly && patch.contains_key(f.name))
        {
            return Err(format!(
                "{} is a project's own, so it goes in the project's settings, not yours",
                field.name
            ));
        }
        let mut settings = self.lock();
        let mut values = serde_json::to_value(&*settings).map_err(|e| e.to_string())?;
        if let Value::Object(values) = &mut values {
            values.extend(patch.clone());
        }
        let mut changed: ToolSettings =
            serde_json::from_value(values).map_err(|e| e.to_string())?;
        changed.check()?;
        for project in &mut changed.projects {
            if !settings.projects.contains(project) {
                *project = folder(project)?;
            }
        }
        self.keep(&changed)?;
        self.mcp.store(changed.mcp, Ordering::Relaxed);
        *settings = changed.clone();
        then(&changed);
        Ok(changed)
    }

    /// Set what `patch` names for the project at `folder` alone, leave what
    /// `reset` names to the person's settings again, and describe what that
    /// makes of the project's settings.
    ///
    /// # Errors
    ///
    /// When either names what a project cannot set, or `patch` a value a
    /// setting cannot take, or the project's file cannot be read or written.
    pub(in crate::api) fn change_project(
        &self,
        folder: &Path,
        patch: &Value,
        reset: &[String],
    ) -> Result<Value, String> {
        let patch = match patch {
            Value::Null => &Map::new(),
            patch => named(patch)?,
        };
        // Held to the end, so two changes to one file never cross.
        let user = self.lock();
        let mut project = ProjectSettings::load(folder).map_err(|e| e.to_string())?;
        project.change(patch, reset)?;
        project.over(&user)?.check()?;
        // What reads the project's assets folder checks its file alone.
        project.alone()?;
        project.save().map_err(|e| e.to_string())?;
        drop(user);
        self.describe_project(folder)
    }

    /// Add `folder` to the settings' projects, unless they list it already, and
    /// hand the settings to `then` as `change` does, saying whether this changed
    /// them.
    ///
    /// # Errors
    ///
    /// When the file cannot be written.
    pub(in crate::api) fn remember(
        &self,
        folder: &Path,
        then: impl FnOnce(&ToolSettings, bool),
    ) -> Result<(), String> {
        let mut settings = self.lock();
        if settings.projects.iter().any(|known| known == folder) {
            then(&settings, false);
            return Ok(());
        }
        let mut changed = settings.clone();
        changed.projects.push(folder.to_path_buf());
        self.keep(&changed)?;
        *settings = changed;
        then(&settings, true);
        Ok(())
    }

    /// Take `folder` out of the settings' projects, if they list it, and hand
    /// the settings to `then` as `remember` does.
    ///
    /// # Errors
    ///
    /// When the file cannot be written.
    pub(in crate::api) fn forget(
        &self,
        folder: &Path,
        then: impl FnOnce(&ToolSettings, bool),
    ) -> Result<(), String> {
        let mut settings = self.lock();
        if !settings.projects.iter().any(|known| known == folder) {
            then(&settings, false);
            return Ok(());
        }
        let mut changed = settings.clone();
        changed.projects.retain(|known| known != folder);
        self.keep(&changed)?;
        *settings = changed;
        then(&settings, true);
        Ok(())
    }

    fn keep(&self, settings: &ToolSettings) -> Result<(), String> {
        let path = self
            .path
            .as_deref()
            .ok_or("this machine has no per-user folder to keep settings in")?;
        settings.save(path).map_err(|e| e.to_string())
    }

    fn lock(&self) -> MutexGuard<'_, ToolSettings> {
        self.settings.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

// The settings `patch` names, by name.
fn named(patch: &Value) -> Result<&Map<String, Value>, String> {
    patch
        .as_object()
        .ok_or_else(|| "the settings to change must be an object".to_string())
}

// The form for the file at `path`, a project's or the person's, which shows
// nothing that only a project sets.
fn described(path: Option<&Path>, settings: &ToolSettings, project: bool) -> Value {
    #[derive(Serialize)]
    struct Titled {
        id: Tab,
        title: &'static str,
    }
    let tabs = Tab::ALL.map(|id| Titled {
        id,
        title: id.title(),
    });
    json!({
        "path": path.map(Path::to_string_lossy),
        "shown": path.map(|path| crate::per_user::shown(path).to_string_lossy().into_owned()),
        "tabs": tabs,
        "fields": FIELDS
            .iter()
            .filter(|field| field.shown && (project || field.scope != Scope::ProjectOnly))
            .collect::<Vec<_>>(),
        "values": serde_json::to_value(settings).unwrap_or_default(),
        "overridden": [],
        "held": {},
        "ignored": null,
    })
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
    use crate::settings::FILE;

    fn live(dir: &TempTree) -> LiveSettings {
        LiveSettings::new(ToolSettings::default(), Some(dir.join(FILE)))
    }

    #[test]
    fn a_change_is_kept_and_mcp_follows_it_at_once() {
        let dir = TempTree::new();
        let settings = live(&dir);
        assert!(settings.admits_mcp());
        let changed = settings
            .change(&json!({ "mcp": false, "graphics_api": "vulkan" }), |_| {})
            .unwrap();
        assert!(!changed.mcp && !settings.admits_mcp());
        assert_eq!(ToolSettings::load_named(&dir.join(FILE)).unwrap(), changed);
        assert_eq!(settings.describe()["values"]["graphics_api"], "vulkan");
    }

    #[test]
    fn a_change_the_config_cannot_take_leaves_it_as_it_was() {
        let dir = TempTree::new();
        let settings = live(&dir);
        for patch in [
            json!({ "prot": 9000 }),
            json!({ "mcp": "no" }),
            json!({ "graphics_api": "glide" }),
            json!({ "projects": [dir.join("missing")] }),
            json!(["mcp"]),
        ] {
            assert!(settings.change(&patch, |_| {}).is_err(), "{patch}");
        }
        assert_eq!(settings.current(), ToolSettings::default());
        assert!(!dir.join(FILE).exists());
    }

    #[test]
    fn projects_are_kept_by_their_canonical_folders() {
        let dir = TempTree::new();
        dir.write("arena/app.jsonl", b"");
        let settings = live(&dir);
        let roundabout = dir.join("arena").join("..").join("arena");
        let changed = settings
            .change(&json!({ "projects": [roundabout] }), |_| {})
            .unwrap();
        let arena = dir.join("arena").canonicalize().unwrap();
        assert_eq!(changed.projects, std::slice::from_ref(&arena));
        let kept = ToolSettings::load_named(&dir.join(FILE)).unwrap();
        assert_eq!(kept.projects, [arena]);
        let file = json!({ "projects": [dir.join("arena/app.jsonl")] });
        assert!(settings.change(&file, |_| {}).is_err());
    }

    #[test]
    fn a_project_is_remembered_once() {
        let dir = TempTree::new();
        let settings = live(&dir);
        settings.remember(&dir.join("arena"), |_, _| {}).unwrap();
        settings.remember(&dir.join("arena"), |_, _| {}).unwrap();
        let kept = ToolSettings::load_named(&dir.join(FILE)).unwrap();
        assert_eq!(kept.projects, [dir.join("arena")]);
    }

    #[test]
    fn with_nowhere_to_keep_it_nothing_changes() {
        let settings = LiveSettings::new(ToolSettings::default(), None);
        assert!(settings.change(&json!({ "mcp": false }), |_| {}).is_err());
        assert!(settings.admits_mcp());
        assert!(settings.describe()["path"].is_null());
        assert_eq!(settings.describe()["fields"][0]["name"], "port");
    }

    #[test]
    fn a_project_sets_its_own_and_resets_to_the_persons() {
        let dir = TempTree::new();
        dir.write("arena/app.jsonl", b"");
        let arena = dir.join("arena");
        let settings = live(&dir);
        settings
            .change(&json!({ "limit_fps": 120 }), |_| {})
            .unwrap();

        let described = settings
            .change_project(&arena, &json!({ "limit_fps": 60 }), &[])
            .unwrap();
        assert_eq!(described["values"]["limit_fps"], 60);
        assert_eq!(described["overridden"], json!(["limit_fps"]));
        assert_eq!(
            settings.current().limit_fps.map(std::num::NonZero::get),
            Some(120)
        );

        let described = settings
            .change_project(&arena, &Value::Null, &["limit_fps".to_string()])
            .unwrap();
        assert_eq!(described["values"]["limit_fps"], 120);
        assert_eq!(described["overridden"], json!([]));

        let described = settings
            .change_project(&arena, &json!({ "limit_fps": 240 }), &[])
            .unwrap();
        assert_eq!(described["values"]["limit_fps"], 120);
        assert_eq!(described["held"], json!({ "limit_fps": 240 }));
    }

    // The assets folder is a project's to name and nobody else's, so only a
    // project's form shows it.
    #[test]
    fn only_a_projects_form_names_its_assets_folder() {
        let dir = TempTree::new();
        dir.write("arena/app.jsonl", b"");
        let settings = live(&dir);
        let shows = |form: &Value| {
            form["fields"]
                .as_array()
                .is_some_and(|fields| fields.iter().any(|field| field["name"] == "assets_dir"))
        };
        assert!(!shows(&settings.describe()));
        let refused = settings
            .change(&json!({ "assets_dir": "content" }), |_| {})
            .unwrap_err();
        assert!(refused.contains("a project's own"), "{refused}");

        let described = settings
            .change_project(&dir.join("arena"), &json!({ "assets_dir": "content" }), &[])
            .unwrap();
        assert!(shows(&described));
        assert_eq!(described["values"]["assets_dir"], "content");
        assert_eq!(
            crate::project::assets_name(&dir.join("arena")).unwrap(),
            "content"
        );
    }

    #[test]
    fn a_project_change_it_cannot_take_writes_nothing() {
        let dir = TempTree::new();
        dir.write("arena/app.jsonl", b"");
        let settings = live(&dir);
        for patch in [
            json!({ "port": 9000 }),
            json!({ "agent_token_limit": 1 }),
            json!({ "limit_fps": 0 }),
            json!({ "export_dir": "../out" }),
            json!({ "assets_dir": "art/content" }),
        ] {
            assert!(
                settings
                    .change_project(&dir.join("arena"), &patch, &[])
                    .is_err(),
                "{patch}"
            );
        }
        // Apart from this person's export folder, and still the one a project
        // exports to unless it says otherwise.
        settings
            .change(&json!({ "export_dir": "out" }), |_| {})
            .unwrap();
        let clash = json!({ "assets_dir": "dist" });
        let refused = settings.change_project(&dir.join("arena"), &clash, &[]);
        assert!(refused.unwrap_err().contains("export_dir"));
        assert!(!dir.join("arena/.concinnity").exists());
    }
}
