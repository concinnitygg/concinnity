//! What the page asks the server beside the tools: the server itself, the
//! tool's config, the project folders sessions may open, and the reference
//! docs. MCP clients never reach these, so an agent cannot change what it is
//! allowed.
//!
//!   config  the tool's config, kept in its file and applied as it changes
//!   docs    the reference pages this build generates

pub(in crate::api) mod config;
mod docs;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value, json};

use super::feed::{Event, Feed};
use super::host::projects::Projects;
use super::transport::server::Methods;
use config::LiveConfig;

/// The page's own methods.
pub(in crate::api) struct Console {
    config: Arc<LiveConfig>,
    projects: Projects,
    feed: Feed,
    // The folder the server started in.
    folder: PathBuf,
}

impl Console {
    pub(in crate::api) fn new(
        config: Arc<LiveConfig>,
        projects: Projects,
        feed: Feed,
        folder: PathBuf,
    ) -> Self {
        Self {
            config,
            projects,
            feed,
            folder,
        }
    }

    fn info(&self) -> Value {
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "folder": self.folder.to_string_lossy(),
            "mcp": self.config.admits_mcp(),
        })
    }

    fn set_config(&self, params: &Value) -> Result<Value, String> {
        let config = self.config.change(&params["values"])?;
        for folder in &config.projects {
            self.add(folder)?;
        }
        let values = self.config.values();
        self.feed.publish(&Event::Config {
            values: values.clone(),
        });
        Ok(values)
    }

    fn add_project(&self, params: &Value) -> Result<Value, String> {
        let folder = params["folder"]
            .as_str()
            .ok_or("projects/add needs a folder")?;
        let folder = config::folder(Path::new(folder))?;
        // Kept first, so a folder the server cannot keep is not opened either.
        self.config.remember(&folder)?;
        self.add(&folder)?;
        Ok(folders(&self.projects))
    }

    // Let sessions open `folder`, and tell the page when they could not before.
    fn add(&self, folder: &Path) -> Result<(), String> {
        let added = self
            .projects
            .add(folder)
            .map_err(|e| format!("{} cannot be opened: {e}", folder.display()))?;
        if added {
            announce(&self.feed, &self.projects);
        }
        Ok(())
    }
}

impl Methods for Console {
    fn answer(&self, method: &str, params: &Value) -> Option<Result<Value, String>> {
        Some(match method {
            "server/info" => Ok(self.info()),
            "config/get" => Ok(self.config.describe()),
            "config/set" => self.set_config(params),
            "projects/list" => Ok(folders(&self.projects)),
            "projects/add" => self.add_project(params),
            "docs/topics" => Ok(docs::topics().clone()),
            "docs/page" => docs::page(params),
            _ => return None,
        })
    }
}

/// Tell the page which folders sessions may open now.
pub(in crate::api) fn announce(feed: &Feed, projects: &Projects) {
    let folders: Vec<String> = projects
        .folders()
        .iter()
        .map(|folder| folder.to_string_lossy().into_owned())
        .collect();
    feed.publish(&Event::Projects { folders: &folders });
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
        let config = LiveConfig::new(ToolConfig::default(), path);
        let console = Console::new(
            Arc::new(config),
            Projects::new([dir.join("home")]),
            feed.clone(),
            dir.join("home"),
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
    fn the_server_says_where_it_started_and_whether_mcp_is_admitted() {
        let fixture = fixture();
        let info = fixture.ask("server/info", &Value::Null).unwrap();
        assert_eq!(
            info["folder"],
            fixture.dir.join("home").to_string_lossy().as_ref()
        );
        assert_eq!(info["mcp"], true);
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
        assert_eq!(listed.as_array().unwrap().len(), 2);
        let kept = ToolConfig::load_named(&fixture.dir.join(FILE)).unwrap();
        assert_eq!(kept.projects, [arena.canonicalize().unwrap()]);
        assert_eq!(fixture.kinds(), [r#""projects""#]);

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
        let values = fixture
            .ask("config/set", &json!({ "values": { "mcp": false } }))
            .unwrap();
        assert_eq!(values["mcp"], false);
        assert!(!fixture.console.config.admits_mcp());
        assert_eq!(fixture.kinds(), [r#""config""#]);
        let refused = fixture.ask("config/set", &json!({ "values": { "mcp": "no" } }));
        assert!(refused.is_err());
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
}
