//! The backend a front end runs in its own process: the host that opens
//! sessions, the page's methods, its prompt and its exports, and the feed they
//! tell.
//!
//! A front end starts one, calls it through its [`Services`], follows their
//! feed, and runs it on a thread of its choosing until something stops it
//! through a [`Stopper`]. How the calls and the feed travel is the front
//! end's.

use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use concinnity_engine::launch::LaunchArgs;

use super::agent::Agents;
use super::agent::sessions::Sessions;
use super::console::Console;
use super::console::settings::LiveSettings;
use super::export::Exports;
use super::feed::{Event, Feed, now};
use super::host::projects::Projects;
use super::host::tools::{self, Defaults};
use super::host::{Caller, Calls, Host, Spawned};
use super::transport::server::Server;
use crate::log::Watching;
use crate::session::SessionSpec;
use crate::settings::ToolSettings;
use crate::vendor::Vendoring;

// The folder, in the tool's per-user folder, the prompt's runs are kept in.
const AGENT_DIR: &str = "agent";

// What starts a session's child.
type Spawn = fn(&SessionSpec) -> io::Result<Spawned>;

/// What a backend starts from.
pub(in crate::api) struct Options {
    /// The folder it is started in, a project unless it is the home directory
    /// or the tool's own.
    pub(in crate::api) folder: PathBuf,
    /// What every session starts from, which wins over every setting.
    pub(in crate::api) launch: LaunchArgs,
    pub(in crate::api) settings: ToolSettings,
    /// The file changes to `settings` are kept in, `None` when there is nowhere
    /// to keep them.
    pub(in crate::api) settings_path: Option<PathBuf>,
    /// The address the prompt's agents reach their tools at, which the front
    /// end answers with [`Agents::tools`]. No prompt runs without one.
    pub(in crate::api) agent_tools: Option<String>,
}

/// What a front end reaches a backend through. Copies share it.
#[derive(Clone)]
pub(in crate::api) struct Services<E> {
    /// The tools, for MCP clients.
    pub(in crate::api) mcp: Arc<Server<E>>,
    /// The tools and the page's own methods, for the page.
    pub(in crate::api) console: Arc<Server<E>>,
    pub(in crate::api) feed: Feed,
    /// Whether MCP clients are admitted, among the rest of the tool's settings.
    pub(in crate::api) settings: Arc<LiveSettings>,
    pub(in crate::api) projects: Projects,
    /// The page's prompt, whose live agents reach their tools here.
    pub(in crate::api) agents: Agents,
}

/// A backend, whose calls wait until it runs.
pub(in crate::api) struct Backend {
    host: Host<Spawn>,
    services: Services<Calls>,
    exports: Exports,
    watching: Watching,
}

/// Stops a backend, from any thread.
#[derive(Clone)]
pub(in crate::api) struct Stopper(Calls);

/// A backend that answers no more calls, whose prompt and export may still be
/// going on. What this process logs reaches its feed until this is dropped.
#[must_use = "what it still has going on is ended through this"]
pub(in crate::api) struct Stopped {
    agents: Agents,
    exports: Exports,
    _watching: Watching,
}

impl Backend {
    /// A backend started from `options`, which hands what this process logs to
    /// its feed for as long as it lives.
    pub(in crate::api) fn start(options: Options) -> Self {
        let feed = Feed::default();
        let watching = watch_log(&feed);
        let Options {
            folder,
            launch,
            settings,
            settings_path,
            agent_tools,
        } = options;
        // The project is each session's own.
        crate::project::close();
        let start = (!crate::per_user::is_no_project(&folder)).then(|| folder.clone());
        let projects = Projects::new(start);
        projects.configure(&settings.projects);
        let settings = Arc::new(LiveSettings::new(settings, settings_path));
        let host = Host::new(
            Defaults {
                project: folder.clone(),
                launch,
                projects: projects.clone(),
                demo: crate::demo::fetch,
                settings: Arc::clone(&settings),
                graphics_api: crate::session::graphics_api,
                vendoring: Vendoring::here(),
                tools: Vendoring::ensure_shader_tools,
            },
            super::host::spawn as Spawn,
            feed.clone(),
        );
        let agents = Agents::new(
            feed.clone(),
            Arc::clone(&settings),
            projects.clone(),
            agent_tools,
            crate::per_user::dir().map(|dir| dir.join(AGENT_DIR)),
            Sessions::new(host.calls(Caller::Console), host.calls(Caller::Look)),
        );
        let exports = Exports::new(
            feed.clone(),
            Arc::clone(&settings),
            projects.clone(),
            agents.clone(),
        );
        let console = Console::new(
            Arc::clone(&settings),
            projects.clone(),
            feed.clone(),
            folder,
            agents.clone(),
            exports.clone(),
        );
        let mcp = Server::new(tools::list(Caller::Mcp), host.calls(Caller::Mcp));
        let console = Server::new(tools::list(Caller::Console), host.calls(Caller::Console))
            .with_methods(console);
        Self {
            host,
            services: Services {
                mcp: Arc::new(mcp),
                console: Arc::new(console),
                feed,
                settings,
                projects,
                agents,
            },
            exports,
            watching,
        }
    }

    pub(in crate::api) fn services(&self) -> &Services<Calls> {
        &self.services
    }

    pub(in crate::api) fn stopper(&self) -> Stopper {
        Stopper(self.host.calls(Caller::Mcp))
    }

    /// Answer calls on this thread until stopped, then stop the session, if one
    /// is open, and wait for the installs still running.
    pub(in crate::api) fn run(self) -> Stopped {
        self.host.run();
        Stopped {
            agents: self.services.agents,
            exports: self.exports,
            _watching: self.watching,
        }
    }
}

impl Stopper {
    /// Stop the backend once every call made before this is answered.
    pub(in crate::api) fn stop(&self) {
        self.0.hang_up();
    }
}

impl Stopped {
    /// Stop the prompt and the export going on, and wait for what the export
    /// wrote to be removed.
    pub(in crate::api) fn end(&self) {
        self.agents.end();
        self.end_export();
    }

    /// [`end`](Self::end), but for the prompt: its agents end with this
    /// process, and its cook does not.
    pub(in crate::api) fn end_export(&self) {
        self.exports.end();
    }
}

// Hand what the process logs to `feed` while the guard lives.
fn watch_log(feed: &Feed) -> Watching {
    let feed = feed.clone();
    crate::log::watch(move |line| {
        feed.publish(&Event::Log {
            level: line.level.as_str(),
            target: line.target,
            message: line.message,
            at: now(),
        });
    })
}

#[cfg(test)]
impl<E> Services<E> {
    /// `mcp` and `console` with MCP admitted, no folder known, and the default
    /// settings kept nowhere.
    pub(in crate::api) fn admitting(mcp: Server<E>, console: Server<E>) -> Self {
        let feed = Feed::default();
        let settings = Arc::new(LiveSettings::new(ToolSettings::default(), None));
        let projects = Projects::default();
        let agents = Agents::new(
            feed.clone(),
            Arc::clone(&settings),
            projects.clone(),
            None,
            None,
            Sessions::none(),
        );
        Self {
            mcp: Arc::new(mcp),
            console: Arc::new(console),
            feed,
            settings,
            projects,
            agents,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;
    use std::time::Duration;

    use concinnity_testing::TempTree;
    use serde_json::{Value, json};

    use super::*;

    const LONG: Duration = Duration::from_secs(20);

    // The answer to the page's call of `method` with `params`.
    fn ask(services: &Services<Calls>, method: &str, params: &Value) -> Value {
        let message = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
        let (sender, answers) = channel();
        services
            .console
            .handle(&message.to_string(), move |answer| {
                sender.send(answer).expect("the test waits");
            });
        let answer = answers.recv_timeout(LONG).expect("an answer");
        answer.expect("a call is answered")
    }

    #[test]
    fn a_front_end_with_no_server_calls_follows_and_stops_a_backend() {
        crate::test_support::own_process();
        let dir = TempTree::new();
        dir.write("lamp/app.jsonl", "[\"AppConfig\",{\"name\":\"lamp\"}]\n");
        let folder = dir.join("lamp");
        let backend = Backend::start(Options {
            folder: folder.clone(),
            launch: LaunchArgs::NONE,
            settings: ToolSettings::default(),
            settings_path: Some(dir.join(crate::settings::FILE)),
            agent_tools: None,
        });
        let services = backend.services().clone();
        let stopper = backend.stopper();
        let running = std::thread::spawn(move || backend.run().end());

        let info = ask(&services, "server/info", &Value::Null);
        assert_eq!(info["result"]["folder"], folder.to_string_lossy().as_ref());
        let status = json!({ "name": "session-status" });
        let status = ask(&services, "tools/call", &status);
        assert_eq!(status["result"]["isError"], false, "{status}");

        let events = services.feed.subscribe().events;
        let values = json!({ "values": { "mcp": false } });
        let set = ask(&services, "settings/set", &values);
        assert!(set["error"].is_null(), "{set}");
        let event = events.recv_timeout(LONG).expect("an event");
        assert!(event.contains(r#""kind":"settings""#), "{event}");

        let asked = json!({ "folder": folder, "text": "add a lamp" });
        let refused = ask(&services, "agent/prompt", &asked);
        let why = refused["error"]["message"].as_str().expect("why");
        assert!(why.contains("reach their tools"), "{refused}");

        stopper.stop();
        running.join().expect("the backend returned");
    }
}
