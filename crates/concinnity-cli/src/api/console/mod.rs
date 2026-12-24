//! What the page asks the server beside the tools: the server itself, the
//! machine it runs on, the tool's settings, the project folders sessions may
//! open, the applications in each, their exports and the prompt's runs. MCP clients never
//! reach these, so an agent cannot change what it is allowed.
//!
//!   settings  the tool's settings, kept in their files and applied as they change
//!   host      the machine: its OS, CPU, memory and GPU
//!   dialog    the system's folder dialog, which adds the folder picked
//!   refuse    what a folder the page adds is refused for

pub(in crate::api) mod apps;
mod dialog;
mod host;
mod refuse;
pub(in crate::api) mod settings;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use serde_json::{Value, json};

use super::agent::Agents;
use super::export::Exports;
use super::feed::{Event, Feed, now};
use super::host::projects::{self, Grant, Projects};
use super::transport::server::Methods;
use crate::settings::ToolSettings;
use dialog::{Dialog, Picked};
use settings::LiveSettings;

// What shows the person a folder dialog and says what they picked.
type Picker = Box<dyn Fn() -> Picked + Send + Sync>;

// The setting that names a project's assets folder.
const ASSETS_DIR_KEY: &str = "assets_dir";

// The scope of the person's own settings, beside a project's folder.
const ALL_PROJECTS: &str = "all";

/// The page's own methods.
pub(in crate::api) struct Console {
    settings: Arc<LiveSettings>,
    projects: Projects,
    feed: Feed,
    // The folder the server started in.
    folder: PathBuf,
    // When the server started, in milliseconds since the epoch.
    started: u64,
    agents: Agents,
    exports: Exports,
    // The person's home folder, canonical, which is not added as a project.
    home: Option<PathBuf>,
    pick: Picker,
    // Why the folder the server started in is no place to keep apps, found
    // when first asked for.
    unfit: OnceLock<Option<String>>,
    // Held from a folder's checks to its adding, so two adds cannot both pass
    // the checks against a list neither is on yet.
    adding: Mutex<()>,
}

impl Console {
    pub(in crate::api) fn new(
        settings: Arc<LiveSettings>,
        projects: Projects,
        feed: Feed,
        folder: PathBuf,
        agents: Agents,
        exports: Exports,
    ) -> Self {
        let dialog = Dialog::default();
        Self {
            settings,
            projects,
            feed,
            folder,
            started: now(),
            agents,
            exports,
            home: std::env::home_dir().and_then(|home| home.canonicalize().ok()),
            pick: Box::new(move || dialog.pick()),
            unfit: OnceLock::new(),
            adding: Mutex::new(()),
        }
    }

    fn info(&self) -> Value {
        let unfit = self.unfit.get_or_init(|| {
            let folder = self.folder.canonicalize();
            let folder = folder.as_deref().unwrap_or(&self.folder);
            refuse::unfit(folder, self.home.as_deref())
        });
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "folder": self.folder.to_string_lossy(),
            "started": self.started,
            // Why the folder it started in is no place to keep apps, so the
            // page asks for another.
            "unfit": unfit,
        })
    }

    // The settings a form asks for: the person's, or a project's over them.
    fn get_settings(&self, params: &Value) -> Result<Value, String> {
        match self.scope(params)? {
            None => Ok(self.settings.describe()),
            Some(folder) => self.settings.describe_project(&folder),
        }
    }

    // The project whose settings `params` name, `None` for the person's own,
    // which hold for all projects.
    fn scope(&self, params: &Value) -> Result<Option<PathBuf>, String> {
        match params["scope"].as_str() {
            None | Some(ALL_PROJECTS) => Ok(None),
            Some(folder) => self.projects.admitted(folder).map(Some),
        }
    }

    // Change the settings of the scope `params` name. The person's say which
    // of the folders they list cannot be opened now.
    fn set_settings(&self, params: &Value) -> Result<Value, String> {
        let reset: Vec<String> = match &params["reset"] {
            Value::Null => Vec::new(),
            names => serde_json::from_value(names.clone()).map_err(|e| e.to_string())?,
        };
        if let Some(folder) = self.scope(params)? {
            let change = || {
                self.settings
                    .change_project(&folder, &params["values"], &reset)
            };
            // What a run or an open session works in is the folder it started
            // with, so the name changes only while neither is there.
            let renames = params["values"].get(ASSETS_DIR_KEY).is_some()
                || reset.iter().any(|name| name == ASSETS_DIR_KEY);
            if !renames {
                return change();
            }
            return self.agents.between_runs(&folder, || {
                if self.session_open_in(&folder)? {
                    return Err(
                        "a session of this project is open; close it to change its assets folder"
                            .to_string(),
                    );
                }
                change()
            });
        }
        if !reset.is_empty() {
            return Err("only a project's settings are reset".to_string());
        }
        // Applied under the settings' lock, so concurrent changes apply in the
        // order they are kept.
        let mut inactive = Vec::new();
        let settings = self.settings.change(&params["values"], |settings| {
            self.publish(settings);
            inactive = self.apply_projects(settings);
        })?;
        Ok(json!({
            "values": serde_json::to_value(&settings).map_err(|e| e.to_string())?,
            "inactive": inactive,
        }))
    }

    // Whether the open session is of the project at `folder`.
    //
    // # Errors
    //
    // When the session's status cannot be read, so it may be.
    fn session_open_in(&self, folder: &Path) -> Result<bool, String> {
        let real = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let status = self
            .agents
            .sessions()
            .ask("session-status", json!({}))
            .map_err(|e| format!("whether a session of this project is open is not known: {e}"))?;
        Ok(status["open"] == true
            && status["project"].as_str().map(|path| real(Path::new(path))) == Some(real(folder)))
    }

    // Take one folder out of the settings' projects, as they are now, so
    // a removal made from an older list leaves every other folder alone.
    fn remove_project(&self, params: &Value) -> Result<Value, String> {
        let folder = params["folder"]
            .as_str()
            .ok_or("projects/remove needs a folder")?;
        if self.projects.started_in(Path::new(folder)) {
            return Err("cn started in this folder, so it stays on the list".to_string());
        }
        self.settings
            .forget(Path::new(folder), |settings, changed| {
                if changed {
                    self.publish(settings);
                    self.apply_projects(settings);
                }
            })?;
        Ok(folders(&self.projects))
    }

    // Let sessions open the folders `settings` list, telling the page when that
    // changes them, and return the listed ones that cannot be opened now.
    fn apply_projects(&self, settings: &ToolSettings) -> Vec<String> {
        if self.projects.configure(&settings.projects) {
            announce(&self.feed, &self.projects);
        }
        settings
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
        self.add_folder(Path::new(folder))
    }

    // Show the system's folder dialog and add the folder picked. Cancelling it,
    // or a machine that cannot show one, is an outcome, not a failure.
    fn pick_project(&self) -> Result<Value, String> {
        match (self.pick)() {
            Picked::Folder(folder) => {
                let mut added = self.add_folder(&folder)?;
                added["outcome"] = json!("added");
                Ok(added)
            }
            Picked::Cancelled => Ok(json!({ "outcome": "cancelled" })),
            Picked::Unavailable(why) => Ok(json!({ "outcome": "unavailable", "why": why })),
        }
    }

    // Add `folder` as a project, kept in the settings, unless it is refused. A
    // folder listed already is opened as it is.
    fn add_folder(&self, folder: &Path) -> Result<Value, String> {
        let folder = settings::folder(folder)?;
        let _adding = self.adding.lock().unwrap_or_else(PoisonError::into_inner);
        if !self.projects.admits(&folder) {
            let listed = self.projects.folders();
            if let Some(why) = refuse::refusal(&folder, self.home.as_deref(), &listed) {
                return Err(why);
            }
            refuse::writable(&folder)?;
        }
        // Kept first, so a folder the server cannot keep is not opened either,
        // and opened under the settings' lock as `set_settings` applies a change.
        let mut added = Ok(false);
        self.settings.remember(&folder, |settings, changed| {
            if changed {
                self.publish(settings);
            }
            added = self.projects.add(&folder, Grant::Settings);
            if matches!(added, Ok(true)) {
                announce(&self.feed, &self.projects);
            }
        })?;
        added.map_err(|e| {
            format!(
                "{} is kept in the settings but cannot be opened: {e}",
                folder.display()
            )
        })?;
        let id = projects::id(&folder);
        let folders = self.projects.listed();
        let added = folders.iter().find(|listed| listed.id == id).cloned();
        Ok(json!({ "folder": added, "folders": folders }))
    }

    // Tell the page the settings are now `settings`.
    fn publish(&self, settings: &ToolSettings) {
        if let Ok(values) = serde_json::to_value(settings) {
            self.feed.publish(&Event::Settings { values });
        }
    }
}

impl Methods for Console {
    fn answer(&self, method: &str, params: &Value) -> Option<Result<Value, String>> {
        Some(match method {
            "server/info" => Ok(self.info()),
            "host/info" => Ok(host::info()),
            "feed/state-seq" => Ok(json!(self.feed.state_seq())),
            "settings/get" => self.get_settings(params),
            "settings/set" => self.set_settings(params),
            "projects/list" => Ok(folders(&self.projects)),
            "projects/add" => self.add_project(params),
            "projects/pick" => self.pick_project(),
            "projects/remove" => self.remove_project(params),
            "apps/list" => apps::list(&self.projects, params),
            "apps/assets" => apps::assets(&self.projects, params),
            "apps/preview" => apps::preview(&self.projects, params),
            "apps/deletable" => apps::deletable(&self.projects, params),
            "apps/put-back" => apps::put_back(&self.projects, &self.agents, params),
            "apps/delete" => apps::delete(&self.projects, &self.agents, params, apps::to_trash),
            "apps/archive" => apps::archive(&self.projects, &self.agents, params),
            "apps/archived" => apps::archived(&self.projects, params),
            "apps/restore" => apps::restore(&self.projects, &self.agents, params),
            "apps/capture" => apps::capture(&self.projects, self.agents.sessions(), params),
            "upload/clashes" => super::upload::clashes(&self.projects, params),
            "upload/extensions" => Ok(json!(crate::authoring::EXTENSIONS)),
            _ => {
                return self
                    .exports
                    .answer(method, params)
                    .or_else(|| self.agents.answer(method, params));
            }
        })
    }
}

/// Tell the page which folders sessions may open now.
pub(in crate::api) fn announce(feed: &Feed, projects: &Projects) {
    projects.publish_with(|folders| feed.publish(&Event::Projects { folders }));
}

fn folders(projects: &Projects) -> Value {
    serde_json::to_value(projects.listed()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use std::sync::Mutex;

    use serde_json::Map;

    use super::super::agent::sessions::Sessions;
    use super::*;
    use crate::api::transport::server::{Executor, Reply};
    use crate::api::transport::tools::call_result;
    use crate::settings::{FILE, ToolSettings};

    struct Fixture {
        console: Console,
        feed: Feed,
        dir: TempTree,
    }

    fn fixture() -> Fixture {
        kept(true)
    }

    // A session host that answers `session-status` with what it was last set
    // to, and fails until then.
    #[derive(Clone)]
    struct Status(Arc<Mutex<Result<Value, String>>>);

    impl Default for Status {
        fn default() -> Self {
            Self(Arc::new(Mutex::new(Err("no answer".to_string()))))
        }
    }

    impl Status {
        fn set(&self, status: Result<Value, String>) {
            *self.0.lock().unwrap() = status;
        }
    }

    impl Executor for Status {
        fn call(&self, _: &str, _: Map<String, Value>, reply: Reply) {
            reply.send(call_result(self.0.lock().unwrap().clone()));
        }
    }

    // A console whose settings are kept in a file when `kept`.
    fn kept(kept: bool) -> Fixture {
        hosted(kept, Sessions::none())
    }

    // That console, with `sessions` as its session host.
    fn hosted(kept: bool, sessions: Sessions) -> Fixture {
        let dir = TempTree::new();
        dir.write("home/app.jsonl", b"");
        dir.write("arena/app.jsonl", b"");
        dir.write("person/notes.txt", b"");
        let feed = Feed::default();
        let path = kept.then(|| dir.join(FILE));
        let settings = Arc::new(LiveSettings::new(ToolSettings::default(), path));
        let projects = Projects::new([dir.join("home")]);
        let agents = Agents::new(
            feed.clone(),
            Arc::clone(&settings),
            projects.clone(),
            0,
            None,
            sessions,
        );
        let exports = Exports::new(
            feed.clone(),
            Arc::clone(&settings),
            projects.clone(),
            agents.clone(),
        );
        let folder = dir.join("home");
        let mut console = Console::new(settings, projects, feed.clone(), folder, agents, exports);
        console.home = Some(dir.join("person").canonicalize().unwrap());
        Fixture { console, feed, dir }
    }

    // A console whose folder dialog answers `picked` of the fixture's folder.
    fn picking(picked: impl Fn(&Path) -> Picked + Send + Sync + 'static) -> Fixture {
        let mut fixture = fixture();
        let dir = fixture.dir.path().to_path_buf();
        fixture.console.pick = Box::new(move || picked(&dir));
        fixture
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
        assert_eq!(info["unfit"], Value::Null);
    }

    #[test]
    fn a_server_started_in_the_home_folder_says_it_is_unfit() {
        let mut fixture = fixture();
        fixture.console.home = Some(fixture.dir.join("home").canonicalize().unwrap());
        let info = fixture.ask("server/info", &Value::Null).unwrap();
        assert_eq!(info["unfit"], "This is your home folder.");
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
        assert_eq!(
            listed["folder"]["path"],
            canonical.to_string_lossy().as_ref()
        );
        assert_eq!(listed["folder"]["id"], projects::id(&canonical));
        assert_eq!(listed["folders"][1], listed["folder"]);
        let kept = ToolSettings::load_named(&fixture.dir.join(FILE)).unwrap();
        assert_eq!(kept.projects, [arena.canonicalize().unwrap()]);
        assert_eq!(fixture.kinds(), [r#""settings""#, r#""projects""#]);

        let missing = json!({ "folder": fixture.dir.join("missing").to_string_lossy() });
        assert!(fixture.ask("projects/add", &missing).is_err());
        assert!(fixture.ask("projects/add", &json!({})).is_err());
    }

    #[test]
    fn a_project_the_settings_cannot_keep_is_not_opened() {
        let fixture = kept(false);
        let arena = json!({ "folder": fixture.dir.join("arena").to_string_lossy() });
        assert!(fixture.ask("projects/add", &arena).is_err());
        assert!(!fixture.console.projects.admits(&fixture.dir.join("arena")));
        assert!(fixture.kinds().is_empty());
    }

    #[test]
    fn a_settings_change_is_kept_and_announced() {
        let fixture = fixture();
        let changed = fixture
            .ask("settings/set", &json!({ "values": { "mcp": false } }))
            .unwrap();
        assert_eq!(changed["values"]["mcp"], false);
        assert_eq!(changed["inactive"], json!([]));
        assert!(!fixture.console.settings.admits_mcp());
        assert_eq!(fixture.kinds(), [r#""settings""#]);
        let refused = fixture.ask("settings/set", &json!({ "values": { "mcp": "no" } }));
        assert!(refused.is_err());
    }

    // A run or an upload works in the folder it started with, so the name
    // waits for it; the project's other settings do not.
    #[test]
    fn the_assets_folder_is_not_renamed_under_work_in_the_project() {
        let status = Status::default();
        let fixture = hosted(true, Sessions::new(status.clone(), status.clone()));
        let home = fixture.dir.join("home").to_string_lossy().into_owned();
        let rename = json!({ "scope": home, "values": { "assets_dir": "content" } });
        let other = json!({ "scope": home, "values": { "hud": false } });

        // A status that cannot be read may be of a session open here.
        let refused = fixture.ask("settings/set", &rename).unwrap_err();
        assert!(refused.contains("not known"), "{refused}");
        status.set(Ok(json!({ "open": true, "project": home })));
        let refused = fixture.ask("settings/set", &rename).unwrap_err();
        assert!(refused.contains("close it"), "{refused}");
        assert!(fixture.ask("settings/set", &other).is_ok());

        // A session of another project holds nothing here.
        let arena = fixture.dir.join("arena");
        status.set(Ok(json!({ "open": true, "project": arena })));
        let upload = fixture.console.agents.uploading().unwrap();
        assert!(fixture.ask("settings/set", &rename).is_err());
        drop(upload);
        let set = fixture.ask("settings/set", &rename).unwrap();
        assert_eq!(set["values"]["assets_dir"], "content");
        status.set(Ok(json!({ "open": false })));
        let reset = json!({ "scope": home, "reset": ["assets_dir"] });
        assert!(fixture.ask("settings/set", &reset).is_ok());
    }

    #[test]
    fn a_projects_settings_are_its_own() {
        let fixture = fixture();
        let home = fixture.dir.join("home").to_string_lossy().into_owned();
        let set = fixture
            .ask(
                "settings/set",
                &json!({ "scope": home, "values": { "hud": false } }),
            )
            .unwrap();
        assert_eq!(set["overridden"], json!(["hud"]));
        assert!(fixture.kinds().is_empty(), "the person's are unchanged");
        let get = |scope: &str| {
            fixture
                .ask("settings/get", &json!({ "scope": scope }))
                .unwrap()
        };
        assert_eq!(get(&home)["values"]["hud"], false);
        assert_eq!(get(ALL_PROJECTS)["values"]["hud"], true);

        fixture
            .ask("settings/set", &json!({ "scope": home, "reset": ["hud"] }))
            .unwrap();
        assert_eq!(get(&home)["values"]["hud"], true);
        let arena = fixture.dir.join("arena").to_string_lossy().into_owned();
        for refused in [
            json!({ "scope": arena, "values": { "hud": false } }),
            json!({ "scope": "all", "reset": ["hud"] }),
        ] {
            assert!(fixture.ask("settings/set", &refused).is_err(), "{refused}");
        }
    }

    #[test]
    fn a_project_the_settings_drops_is_closed_at_once() {
        let fixture = fixture();
        let arena = fixture.dir.join("arena");
        fixture
            .ask(
                "projects/add",
                &json!({ "folder": arena.to_string_lossy() }),
            )
            .unwrap();
        fixture
            .ask("settings/set", &json!({ "values": { "projects": [] } }))
            .unwrap();
        assert!(!fixture.console.projects.admits(&arena));
        assert!(fixture.console.projects.admits(&fixture.dir.join("home")));
        assert_eq!(
            fixture.kinds(),
            [
                r#""settings""#,
                r#""projects""#,
                r#""settings""#,
                r#""projects""#
            ]
        );
    }

    // Each removal takes its own folder out of the settings as they are now, so
    // two made from the same older list both hold.
    #[test]
    fn removing_a_project_leaves_the_others() {
        let fixture = fixture();
        fixture.dir.write("third/app.jsonl", b"");
        let listed: Vec<String> = ["arena", "third"]
            .iter()
            .map(|name| {
                let added = fixture
                    .ask(
                        "projects/add",
                        &json!({ "folder": fixture.dir.join(name).to_string_lossy() }),
                    )
                    .unwrap();
                added["folder"]["path"].as_str().unwrap().to_string()
            })
            .collect();
        for folder in &listed {
            fixture
                .ask("projects/remove", &json!({ "folder": folder }))
                .unwrap();
        }
        let kept = ToolSettings::load_named(&fixture.dir.join(FILE)).unwrap();
        assert!(kept.projects.is_empty());
        assert!(!fixture.console.projects.admits(&fixture.dir.join("arena")));
        let home = json!({ "folder": fixture.dir.join("home").to_string_lossy() });
        let refused = fixture.ask("projects/remove", &home).unwrap_err();
        assert!(refused.contains("cn started in"), "{refused}");
        assert!(fixture.console.projects.admits(&fixture.dir.join("home")));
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
            .ask("settings/set", &json!({ "values": { "mcp": false } }))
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
    fn a_folder_is_refused_with_the_reason() {
        let fixture = fixture();
        fixture.dir.write("person/apps/app.jsonl", b"");
        fixture.dir.write("home/levels/app.jsonl", b"");
        let ask = |folder: &str| {
            let folder = fixture.dir.join(folder).to_string_lossy().into_owned();
            fixture.ask("projects/add", &json!({ "folder": folder }))
        };
        let home = ask("person").unwrap_err();
        assert!(home.starts_with("This is your home folder."), "{home}");
        let inside = ask("home/levels").unwrap_err();
        assert!(inside.starts_with("This is inside home"), "{inside}");
        assert!(fixture.kinds().is_empty(), "nothing was added");

        ask("person/apps").unwrap();
        ask("home").unwrap();
    }

    #[test]
    fn a_picked_folder_is_added_and_opened() {
        let fixture = picking(|dir| Picked::Folder(dir.join("arena")));
        let picked = fixture.ask("projects/pick", &Value::Null).unwrap();
        assert_eq!(picked["outcome"], "added");
        assert_eq!(picked["folder"]["name"], "arena");
        assert!(fixture.console.projects.admits(&fixture.dir.join("arena")));
    }

    #[test]
    fn a_pick_cancelled_or_with_no_dialog_adds_nothing() {
        let cancelled = picking(|_| Picked::Cancelled);
        let answered = cancelled.ask("projects/pick", &Value::Null).unwrap();
        assert_eq!(answered, json!({ "outcome": "cancelled" }));
        let none = picking(|_| Picked::Unavailable("no desktop".to_string()));
        let answered = none.ask("projects/pick", &Value::Null).unwrap();
        assert_eq!(
            answered,
            json!({ "outcome": "unavailable", "why": "no desktop" })
        );
        let refused = picking(|dir| Picked::Folder(dir.join("person")));
        assert!(refused.ask("projects/pick", &Value::Null).is_err());
        for fixture in [cancelled, none, refused] {
            assert!(fixture.kinds().is_empty());
        }
    }

    #[test]
    fn the_feed_says_how_far_the_state_it_reported_has_moved() {
        let fixture = fixture();
        assert_eq!(fixture.ask("feed/state-seq", &Value::Null).unwrap(), 0);
        fixture
            .ask("settings/set", &json!({ "values": { "mcp": false } }))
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
}
