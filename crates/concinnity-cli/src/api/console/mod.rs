//! What the page asks the server beside the tools: the server itself, the
//! machine it runs on, the tool's config, the project folders sessions may
//! open, the demo's preview image and the prompt's runs. MCP clients never reach these, so an
//! agent cannot change what it is allowed.
//!
//!   config  the tool's config, kept in its file and applied as it changes
//!   host    the machine: its OS, CPU, memory and GPU

pub(in crate::api) mod config;
mod host;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Value, json};

use super::agent::Agents;
use super::feed::{Event, Feed, now};
use super::host::projects::{Grant, Projects};
use super::transport::server::Methods;
use crate::config::ToolConfig;
use crate::demo;
use config::LiveConfig;

/// The page's own methods.
pub(in crate::api) struct Console {
    config: Arc<LiveConfig>,
    projects: Projects,
    feed: Feed,
    // The folder the server started in.
    folder: PathBuf,
    // When the server started, in milliseconds since the epoch.
    started: u64,
    preview: demo::Preview,
    agents: Agents,
}

impl Console {
    pub(in crate::api) fn new(
        config: Arc<LiveConfig>,
        projects: Projects,
        feed: Feed,
        folder: PathBuf,
        preview: demo::Preview,
        agents: Agents,
    ) -> Self {
        Self {
            config,
            projects,
            feed,
            folder,
            started: now(),
            preview,
            agents,
        }
    }

    // The demo's preview image, base64-encoded, or null when it has none.
    fn demo_preview(&self) -> Result<Value, String> {
        let png = (self.preview)()
            .map_err(|e| format!("the demo's preview could not be fetched: {e}"))?;
        Ok(json!({ "png": png.map(|png| BASE64.encode(png)) }))
    }

    fn info(&self) -> Value {
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "folder": self.folder.to_string_lossy(),
            "started": self.started,
        })
    }

    // The config changed, with the folders it lists that cannot be opened now.
    fn set_config(&self, params: &Value) -> Result<Value, String> {
        // Applied under the config's lock, so concurrent changes apply in the
        // order they are kept.
        let mut inactive = Vec::new();
        let config = self.config.change(&params["values"], |config| {
            self.publish(config);
            inactive = self.apply_projects(config);
        })?;
        Ok(json!({
            "values": serde_json::to_value(&config).map_err(|e| e.to_string())?,
            "inactive": inactive,
        }))
    }

    // Take one folder out of the config's projects, as the config is now, so
    // a removal made from an older list leaves every other folder alone.
    fn remove_project(&self, params: &Value) -> Result<Value, String> {
        let folder = params["folder"]
            .as_str()
            .ok_or("projects/remove needs a folder")?;
        self.config.forget(Path::new(folder), |config, changed| {
            if changed {
                self.publish(config);
                self.apply_projects(config);
            }
        })?;
        Ok(folders(&self.projects))
    }

    // Let sessions open the folders `config` lists, telling the page when that
    // changes them, and return the listed ones that cannot be opened now.
    fn apply_projects(&self, config: &ToolConfig) -> Vec<String> {
        if self.projects.configure(&config.projects) {
            announce(&self.feed, &self.projects);
        }
        config
            .projects
            .iter()
            .filter(|folder| !self.projects.admits(folder))
            .map(|folder| folder.to_string_lossy().into_owned())
            .collect()
    }

    fn add_project(&self, params: &Value) -> Result<Value, String> {
        let folder = params["folder"]
            .as_str()
            .ok_or("projects/add needs a folder")?;
        let folder = config::folder(Path::new(folder))?;
        // Kept first, so a folder the server cannot keep is not opened either,
        // and opened under the config's lock as `set_config` applies a change.
        let mut added = Ok(false);
        self.config.remember(&folder, |config, changed| {
            if changed {
                self.publish(config);
            }
            added = self.projects.add(&folder, Grant::Config);
            if matches!(added, Ok(true)) {
                announce(&self.feed, &self.projects);
            }
        })?;
        added.map_err(|e| {
            format!(
                "{} is kept in the config but cannot be opened: {e}",
                folder.display()
            )
        })?;
        Ok(json!({
            "folder": folder.to_string_lossy(),
            "folders": folders(&self.projects),
        }))
    }

    // Tell the page the config is now `config`.
    fn publish(&self, config: &ToolConfig) {
        if let Ok(values) = serde_json::to_value(config) {
            self.feed.publish(&Event::Config { values });
        }
    }
}

impl Methods for Console {
    fn answer(&self, method: &str, params: &Value) -> Option<Result<Value, String>> {
        Some(match method {
            "server/info" => Ok(self.info()),
            "host/info" => Ok(host::info()),
            "feed/state-seq" => Ok(json!(self.feed.state_seq())),
            "config/get" => Ok(self.config.describe()),
            "config/set" => self.set_config(params),
            "projects/list" => Ok(folders(&self.projects)),
            "projects/add" => self.add_project(params),
            "projects/remove" => self.remove_project(params),
            "demo/preview" => self.demo_preview(),
            "upload/clashes" => super::upload::clashes(&self.projects, params),
            "upload/extensions" => Ok(json!(crate::authoring::EXTENSIONS)),
            _ => return self.agents.answer(method, params),
        })
    }
}

/// Tell the page which folders sessions may open now.
pub(in crate::api) fn announce(feed: &Feed, projects: &Projects) {
    projects.publish_with(|folders| {
        let folders: Vec<String> = folders
            .iter()
            .map(|folder| folder.to_string_lossy().into_owned())
            .collect();
        feed.publish(&Event::Projects { folders: &folders });
    });
}

fn folders(projects: &Projects) -> Value {
    projects
        .folders()
        .iter()
        .map(|folder| Value::String(folder.to_string_lossy().into_owned()))
        .collect()
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::super::agent::sessions::Sessions;
    use super::*;
    use crate::config::{FILE, ToolConfig};

    struct Fixture {
        console: Console,
        feed: Feed,
        dir: TempTree,
    }

    fn fixture() -> Fixture {
        kept(true)
    }

    // A console whose config is kept in a file when `kept`.
    fn kept(kept: bool) -> Fixture {
        let dir = TempTree::new();
        dir.write("home/app.jsonl", b"");
        dir.write("arena/app.jsonl", b"");
        let feed = Feed::default();
        let path = kept.then(|| dir.join(FILE));
        let config = Arc::new(LiveConfig::new(ToolConfig::default(), path));
        let projects = Projects::new([dir.join("home")]);
        let agents = Agents::new(
            feed.clone(),
            Arc::clone(&config),
            projects.clone(),
            0,
            None,
            Sessions::none(),
        );
        let console = Console::new(
            config,
            projects,
            feed.clone(),
            dir.join("home"),
            || Ok(Some(b"png".to_vec())),
            agents,
        );
        Fixture { console, feed, dir }
    }

    impl Fixture {
        fn ask(&self, method: &str, params: &Value) -> Result<Value, String> {
            self.console
                .answer(method, params)
                .expect("a method of the page's")
        }

        fn kinds(&self) -> Vec<String> {
            self.feed
                .subscribe()
                .backlog
                .iter()
                .map(|text| serde_json::from_str::<Value>(text).unwrap()["kind"].to_string())
                .collect()
        }
    }

    #[test]
    fn the_server_says_where_and_when_it_started() {
        let fixture = fixture();
        let info = fixture.ask("server/info", &Value::Null).unwrap();
        assert_eq!(
            info["folder"],
            fixture.dir.join("home").to_string_lossy().as_ref()
        );
        assert!(info["started"].as_u64().unwrap() <= now());
    }

    #[test]
    fn the_page_learns_which_files_an_upload_adds() {
        let listed = fixture().ask("upload/extensions", &Value::Null).unwrap();
        let listed = listed.as_array().unwrap();
        assert!(listed.contains(&json!("jsonl")) && listed.contains(&json!("glb")));
    }

    #[test]
    fn an_added_project_is_opened_kept_and_announced() {
        let fixture = fixture();
        let arena = fixture.dir.join("arena");
        let listed = fixture
            .ask(
                "projects/add",
                &json!({ "folder": arena.to_string_lossy() }),
            )
            .unwrap();
        assert_eq!(listed["folders"].as_array().unwrap().len(), 2);
        let canonical = arena.canonicalize().unwrap();
        assert_eq!(listed["folder"], canonical.to_string_lossy().as_ref());
        let kept = ToolConfig::load_named(&fixture.dir.join(FILE)).unwrap();
        assert_eq!(kept.projects, [arena.canonicalize().unwrap()]);
        assert_eq!(fixture.kinds(), [r#""config""#, r#""projects""#]);

        let missing = json!({ "folder": fixture.dir.join("missing").to_string_lossy() });
        assert!(fixture.ask("projects/add", &missing).is_err());
        assert!(fixture.ask("projects/add", &json!({})).is_err());
    }

    #[test]
    fn a_project_the_config_cannot_keep_is_not_opened() {
        let fixture = kept(false);
        let arena = json!({ "folder": fixture.dir.join("arena").to_string_lossy() });
        assert!(fixture.ask("projects/add", &arena).is_err());
        assert!(!fixture.console.projects.admits(&fixture.dir.join("arena")));
        assert!(fixture.kinds().is_empty());
    }

    #[test]
    fn a_config_change_is_kept_and_announced() {
        let fixture = fixture();
        let changed = fixture
            .ask("config/set", &json!({ "values": { "mcp": false } }))
            .unwrap();
        assert_eq!(changed["values"]["mcp"], false);
        assert_eq!(changed["inactive"], json!([]));
        assert!(!fixture.console.config.admits_mcp());
        assert_eq!(fixture.kinds(), [r#""config""#]);
        let refused = fixture.ask("config/set", &json!({ "values": { "mcp": "no" } }));
        assert!(refused.is_err());
    }

    #[test]
    fn a_project_the_config_drops_is_closed_at_once() {
        let fixture = fixture();
        let arena = fixture.dir.join("arena");
        fixture
            .ask(
                "projects/add",
                &json!({ "folder": arena.to_string_lossy() }),
            )
            .unwrap();
        fixture
            .ask("config/set", &json!({ "values": { "projects": [] } }))
            .unwrap();
        assert!(!fixture.console.projects.admits(&arena));
        assert!(fixture.console.projects.admits(&fixture.dir.join("home")));
        assert_eq!(
            fixture.kinds(),
            [
                r#""config""#,
                r#""projects""#,
                r#""config""#,
                r#""projects""#
            ]
        );
    }

    // Each removal takes its own folder out of the config as it is now, so
    // two made from the same older list both hold.
    #[test]
    fn removing_a_project_leaves_the_others() {
        let fixture = fixture();
        let listed: Vec<String> = ["arena", "home"]
            .iter()
            .map(|name| {
                let added = fixture
                    .ask(
                        "projects/add",
                        &json!({ "folder": fixture.dir.join(name).to_string_lossy() }),
                    )
                    .unwrap();
                added["folder"].as_str().unwrap().to_string()
            })
            .collect();
        for folder in &listed {
            fixture
                .ask("projects/remove", &json!({ "folder": folder }))
                .unwrap();
        }
        let kept = ToolConfig::load_named(&fixture.dir.join(FILE)).unwrap();
        assert!(kept.projects.is_empty());
        assert!(!fixture.console.projects.admits(&fixture.dir.join("arena")));
        assert!(
            fixture.console.projects.admits(&fixture.dir.join("home")),
            "the server started in it"
        );
        let unknown = json!({ "folder": fixture.dir.join("other").to_string_lossy() });
        assert!(fixture.ask("projects/remove", &unknown).is_ok());
        assert!(fixture.ask("projects/remove", &json!({})).is_err());
    }

    // A listed folder that has since gone blocks no other change.
    #[test]
    fn a_missing_listed_project_leaves_other_settings_changeable() {
        let fixture = fixture();
        let gone = fixture.dir.join("gone");
        std::fs::create_dir(&gone).unwrap();
        fixture
            .ask("projects/add", &json!({ "folder": gone.to_string_lossy() }))
            .unwrap();
        let kept = gone.canonicalize().unwrap();
        std::fs::remove_dir(&gone).unwrap();
        let changed = fixture
            .ask("config/set", &json!({ "values": { "mcp": false } }))
            .unwrap();
        assert_eq!(changed["values"]["mcp"], false);
        assert_eq!(changed["values"]["projects"].as_array().unwrap().len(), 1);
        assert_eq!(
            changed["inactive"],
            json!([kept.to_string_lossy()]),
            "kept but not opened"
        );

        // Listed already, it is opened again once it is back.
        std::fs::create_dir(&gone).unwrap();
        fixture
            .ask("projects/add", &json!({ "folder": gone.to_string_lossy() }))
            .unwrap();
        assert!(fixture.console.projects.admits(&gone));
    }

    #[test]
    fn the_feed_says_how_far_the_state_it_reported_has_moved() {
        let fixture = fixture();
        assert_eq!(fixture.ask("feed/state-seq", &Value::Null).unwrap(), 0);
        fixture
            .ask("config/set", &json!({ "values": { "mcp": false } }))
            .unwrap();
        assert_eq!(fixture.ask("feed/state-seq", &Value::Null).unwrap(), 1);
    }

    #[test]
    fn another_method_is_not_the_pages() {
        assert!(
            fixture()
                .console
                .answer("tools/list", &Value::Null)
                .is_none()
        );
    }

    #[test]
    fn the_demos_preview_is_sent_as_base64() {
        let mut fixture = fixture();
        let preview = fixture.ask("demo/preview", &Value::Null).unwrap();
        assert_eq!(preview, json!({ "png": "cG5n" }));

        fixture.console.preview = || Ok(None);
        let none = fixture.ask("demo/preview", &Value::Null).unwrap();
        assert_eq!(none, json!({ "png": null }));

        fixture.console.preview = || Err(std::io::Error::other("offline"));
        let offline = fixture.ask("demo/preview", &Value::Null).unwrap_err();
        assert!(offline.ends_with("offline"), "{offline}");
    }
}
