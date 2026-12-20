//! A project's own settings, in its `.concinnity/settings.json`: the few it
//! sets over the person's, each alone. A project may be anyone's, so it sets
//! only what the table lets it and holds its apps to no more than the person
//! does.

use std::io;
use std::path::{Path, PathBuf};

use concinnity_host::store::atomic::replace_durable;
use concinnity_host::store::links::stay_in;
use concinnity_host::store::source::LIBRARY_MARKER;
use serde_json::{Map, Value};

use super::ToolSettings;
use super::field::{Field, FieldKind, Role, Scope};
use super::file::{FILE, at, linked};
use super::folder::stays;
use super::table::{FIELDS, field};

// The key an editor reads the file's schema from, which is no setting.
const SCHEMA_KEY: &str = "$schema";

/// What one project sets over the person's settings.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ProjectSettings {
    path: PathBuf,
    // Only what the file holds, so the rest stays the person's.
    values: Map<String, Value>,
}

impl ProjectSettings {
    /// The settings of the project at `folder`, none when it has no file.
    ///
    /// # Errors
    ///
    /// When the file cannot be read, or holds what is not a setting or a folder
    /// outside the project.
    pub(crate) fn load(folder: &Path) -> io::Result<Self> {
        let path = folder.join(LIBRARY_MARKER).join(FILE);
        let values = match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| at(&path, &e))?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => Map::new(),
            Err(e) => return Err(at(&path, &e)),
        };
        for (key, value) in values.iter().filter(|(key, _)| *key != SCHEMA_KEY) {
            known(key)
                .and_then(|field| match field.scope {
                    Scope::User => Ok(()),
                    Scope::Project => contained(field, value),
                })
                .map_err(|e| at(&path, &e))?;
        }
        Ok(Self { path, values })
    }

    /// The file they are kept in.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// The settings the project sets.
    pub(crate) fn overridden(&self) -> Vec<&str> {
        self.holding(Scope::Project)
    }

    /// What to tell the person of the settings the file holds that are not a
    /// project's to set, if any.
    pub(crate) fn ignored(&self) -> Option<String> {
        let keys = self.holding(Scope::User);
        (!keys.is_empty()).then(|| {
            format!(
                "{}: ignored {}, which only your own {FILE} can set",
                self.path.display(),
                keys.join(", ")
            )
        })
    }

    /// The limits the project would raise over those in `user`, with what it
    /// asks for each.
    pub(crate) fn held(&self, user: &ToolSettings) -> Map<String, Value> {
        let user = serde_json::to_value(user).unwrap_or_default();
        self.values
            .iter()
            .filter(|(key, asked)| {
                field(key).is_some_and(|f| f.scope == Scope::Project && f.role == Role::Limit)
                    && raises(asked, &user[key.as_str()])
            })
            .map(|(key, asked)| (key.clone(), asked.clone()))
            .collect()
    }

    // The settings of `scope` the file holds, in the table's order.
    fn holding(&self, scope: Scope) -> Vec<&'static str> {
        FIELDS
            .iter()
            .filter(|field| field.scope == scope && self.values.contains_key(field.name))
            .map(|field| field.name)
            .collect()
    }

    /// Set what `patch` names, and leave what `reset` names to the person's
    /// settings again. Nothing is written until `save`.
    ///
    /// # Errors
    ///
    /// When either names what is not a setting a project can set, or `patch`
    /// names a folder outside the project.
    pub(crate) fn change(
        &mut self,
        patch: &Map<String, Value>,
        reset: &[String],
    ) -> Result<(), String> {
        for (key, value) in patch {
            contained(settable(key)?, value)?;
        }
        for key in reset {
            settable(key)?;
            self.values.remove(key);
        }
        self.values.extend(patch.clone());
        Ok(())
    }

    /// The person's settings `user` with this project's over them, except a
    /// limit it would raise.
    ///
    /// # Errors
    ///
    /// When the project gives a setting a value it cannot take.
    pub(crate) fn over(&self, user: &ToolSettings) -> Result<ToolSettings, String> {
        let wrong = |e: &dyn std::fmt::Display| format!("{}: {e}", self.path.display());
        let mut values = serde_json::to_value(user).map_err(|e| wrong(&e))?;
        let held = self.held(user);
        for key in self.overridden() {
            if !held.contains_key(key) {
                values[key] = self.values[key].clone();
            }
        }
        serde_json::from_value(values).map_err(|e| wrong(&e))
    }

    /// Keep them in their file, or the one it links to in the project.
    ///
    /// # Errors
    ///
    /// When a link leads the file out of the project, or it cannot be written.
    pub(crate) fn save(&self) -> io::Result<()> {
        let mut text = serde_json::to_string_pretty(&self.values).map_err(io::Error::other)?;
        text.push('\n');
        let project = self
            .path
            .ancestors()
            .nth(2)
            .unwrap_or_else(|| Path::new(""));
        stay_in(project, &Path::new(LIBRARY_MARKER).join(FILE)).map_err(|e| at(&self.path, &e))?;
        self.keep_marker().map_err(|e| at(&self.path, &e))?;
        replace_durable(&linked(&self.path), text.as_bytes()).map_err(|e| at(&self.path, &e))
    }

    // An empty marker directory marks a library and one holding only settings
    // does not, so one that is empty now is given a file that keeps it a mark.
    fn keep_marker(&self) -> io::Result<()> {
        let Some(marker) = self.path.parent() else {
            return Ok(());
        };
        let empty = std::fs::read_dir(marker).is_ok_and(|mut entries| entries.next().is_none());
        if empty {
            std::fs::write(marker.join(".gitkeep"), "")?;
        }
        Ok(())
    }
}

impl ToolSettings {
    /// These settings with those of the project at `folder` over them, and what
    /// to tell the person of any there that are ignored.
    ///
    /// # Errors
    ///
    /// When the project's file cannot be read or used, or a setting is not
    /// within what it may hold.
    pub(crate) fn in_project(&self, folder: &Path) -> Result<(Self, Option<String>), String> {
        let project = ProjectSettings::load(folder).map_err(|e| e.to_string())?;
        let mut settings = project.over(self)?;
        settings.check()?;
        Ok((settings, project.ignored()))
    }
}

fn known(key: &str) -> Result<&'static Field, String> {
    field(key).ok_or_else(|| format!("there is no setting called '{key}'"))
}

// The setting `key` a project can set, or why it cannot.
fn settable(key: &str) -> Result<&'static Field, String> {
    let field = known(key)?;
    match field.scope {
        Scope::Project => Ok(field),
        Scope::User => Err(format!(
            "{key} applies to all projects, so it goes in your own {FILE}, not a project's"
        )),
    }
}

// Whether a project's limit `asked` is over the person's `own`, where none is
// the most there is.
fn raises(asked: &Value, own: &Value) -> bool {
    match (asked.as_u64(), own.as_u64()) {
        (Some(asked), Some(own)) => asked > own,
        (None, Some(_)) => asked.is_null(),
        _ => false,
    }
}

// Refuse a folder whose path leaves the project, so opening a project from
// elsewhere never writes where its settings point. A link on it is followed
// when the folder is used.
fn contained(field: &Field, value: &Value) -> Result<(), String> {
    match value.as_str() {
        Some(folder) if field.kind == FieldKind::Folder && !stays(folder.trim()) => Err(format!(
            "{} must be a folder in the project, not {folder}",
            field.name
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;
    use serde_json::json;

    use super::*;

    fn written(text: &str) -> TempTree {
        let dir = TempTree::new();
        dir.write(".concinnity/settings.json", text.as_bytes());
        dir
    }

    fn user() -> ToolSettings {
        ToolSettings {
            port: 9100,
            agent_budget_usd: 7.0,
            screenshots_dir: Some("shots".to_string()),
            ..ToolSettings::default()
        }
    }

    #[test]
    fn a_project_wins_only_where_it_sets_something() {
        let none = TempTree::new();
        assert_eq!(user().in_project(none.path()).unwrap(), (user(), None));

        let dir = written(r#"{"$schema":"x","screenshots_dir":null,"hud":false}"#);
        let expected = ToolSettings {
            screenshots_dir: None,
            hud: false,
            ..user()
        };
        assert_eq!(user().in_project(dir.path()).unwrap(), (expected, None));
    }

    // The whole list, since what a project from elsewhere may set is a
    // decision and not a default.
    #[test]
    fn a_project_sets_only_these() {
        let allowed: Vec<&str> = FIELDS
            .iter()
            .filter(|f| f.scope == Scope::Project)
            .map(|f| f.name)
            .collect();
        assert_eq!(
            allowed,
            [
                "window_mode",
                "hud",
                "graphics_api",
                "graphics_validation",
                "screenshots_dir",
                "limit_fps",
                "max_memory_mb",
                "job_threads",
                "export_format",
                "export_dir",
            ]
        );
    }

    #[test]
    fn a_setting_for_all_projects_is_ignored_in_one_and_named() {
        let dir = written(r#"{"agent_budget_usd":500,"install_tools":"x","hud":false}"#);
        let (settings, ignored) = user().in_project(dir.path()).unwrap();
        assert_eq!(
            settings,
            ToolSettings {
                hud: false,
                ..user()
            }
        );
        let ignored = ignored.unwrap();
        assert!(
            ignored.contains("settings.json: ignored agent_budget_usd, install_tools,"),
            "{ignored}"
        );
        let project = ProjectSettings::load(dir.path()).unwrap();
        assert_eq!(project.overridden(), ["hud"]);
    }

    #[test]
    fn a_project_lowers_a_limit_and_never_raises_it() {
        let limited = |fps| ToolSettings {
            limit_fps: std::num::NonZeroU32::new(fps),
            ..user()
        };
        for (own, asked, applies, held) in [
            (120, json!(60), 60, false),
            (120, json!(120), 120, false),
            (120, json!(240), 120, true),
            (120, Value::Null, 120, true),
            (0, json!(60), 60, false),
            (0, Value::Null, 0, false),
        ] {
            let dir = written(&json!({ "limit_fps": asked }).to_string());
            let project = ProjectSettings::load(dir.path()).unwrap();
            let own = limited(own);
            assert_eq!(project.over(&own).unwrap(), limited(applies), "{asked}");
            assert_eq!(project.held(&own).get("limit_fps"), held.then_some(&asked));
        }
    }

    #[test]
    fn a_file_that_does_not_hold_settings_is_refused() {
        for text in [r#"{"hudd":true}"#, "{", r#"{"hud":"yes"}"#] {
            assert!(user().in_project(written(text).path()).is_err(), "{text}");
        }
    }

    #[test]
    fn a_project_names_only_folders_in_it() {
        for (folder, stays) in [
            ("shots/today", true),
            ("./shots", true),
            ("../shots", false),
            ("shots/../../x", false),
            ("/tmp/shots", false),
        ] {
            let dir = written(&json!({ "screenshots_dir": folder }).to_string());
            assert_eq!(ProjectSettings::load(dir.path()).is_ok(), stays, "{folder}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_file_linked_out_of_the_project_is_never_written() {
        use std::os::unix::fs::symlink;

        let dir = TempTree::new();
        let kept = dir.write("outside/settings.json", "{}");
        for (project, link, target) in [
            (
                "file",
                ".concinnity/settings.json",
                "../../outside/settings.json",
            ),
            ("folder", ".concinnity", "../outside"),
        ] {
            let folder = dir.join(project);
            let link = folder.join(link);
            std::fs::create_dir_all(link.parent().unwrap()).unwrap();
            symlink(target, link).unwrap();
            let mut settings = ProjectSettings::load(&folder).unwrap();
            settings
                .change(json!({ "hud": false }).as_object().unwrap(), &[])
                .unwrap();
            assert!(settings.save().is_err(), "{project}");
            assert_eq!(std::fs::read(&kept).unwrap(), b"{}");
        }
    }

    // What a project's files name is the same once it has settings, whether or
    // not it was marked as a library.
    #[test]
    fn saving_settings_changes_no_path_resolution() {
        use concinnity_host::store::source::marked_root;

        for marked in [false, true] {
            let dir = TempTree::new();
            if marked {
                std::fs::create_dir(dir.join(LIBRARY_MARKER)).unwrap();
            }
            let root = || marked_root(&dir.join("worlds/w.jsonl"), dir.path());
            let before = root();
            assert_eq!(before.is_some(), marked);
            let mut project = ProjectSettings::load(dir.path()).unwrap();
            project
                .change(json!({ "hud": false }).as_object().unwrap(), &[])
                .unwrap();
            project.save().unwrap();
            assert_eq!(root(), before);
        }
    }

    #[test]
    fn a_change_writes_only_what_the_project_sets_and_a_reset_removes_it() {
        let dir = TempTree::new();
        let mut project = ProjectSettings::load(dir.path()).unwrap();
        let patch = json!({ "limit_fps": 60, "hud": false });
        project.change(patch.as_object().unwrap(), &[]).unwrap();
        project.save().unwrap();
        let file = || -> Value {
            let text = std::fs::read(dir.join(".concinnity/settings.json")).unwrap();
            serde_json::from_slice(&text).unwrap()
        };
        assert_eq!(file(), patch);

        project.change(&Map::new(), &["hud".to_string()]).unwrap();
        project.save().unwrap();
        assert_eq!(file(), json!({ "limit_fps": 60 }));
        assert_eq!(project.overridden(), ["limit_fps"]);
        assert!(project.change(&Map::new(), &["port".to_string()]).is_err());
    }
}
