use std::time::Instant;

use concinnity_testing::TempTree;

use super::*;
use crate::api::agent::sessions::Sessions;
use crate::settings::{FILE, ToolSettings};

struct Fixture {
    exports: Exports,
    agents: Agents,
    dir: TempTree,
}

const FILE_ASKED: &str = "app.jsonl";

// A project with one app, whose exports run `script` with `sh`: it is the file
// at the top of the project named as the first argument a child is given.
// `$out` in it is the folder it is to write to.
fn fixture(script: &str) -> Fixture {
    with_tools(script, || Ok(()))
}

fn with_tools(script: &str, tools: fn() -> Result<(), MissingTool>) -> Fixture {
    let dir = TempTree::new();
    dir.write(FILE_ASKED, br#"["AppConfig",{"name":"Star Arena"}]"#);
    let script = format!("read start\nfor out; do :; done\n{script}\n");
    dir.write(crate::child::WORD, script.as_bytes());
    let feed = Feed::default();
    let settings = Arc::new(LiveSettings::new(
        ToolSettings::default(),
        Some(dir.join(FILE)),
    ));
    let projects = Projects::new([dir.path().to_path_buf()]);
    let agents = Agents::new(
        feed.clone(),
        Arc::clone(&settings),
        projects.clone(),
        None,
        None,
        Sessions::none(),
    );
    let system = System {
        program: Some("/bin/sh".into()),
        tools,
        show: |_| Ok(()),
    };
    let exports = Exports::on(system, feed, settings, projects, agents.clone());
    Fixture {
        exports,
        agents,
        dir,
    }
}

impl Fixture {
    fn ask(&self, method: &str) -> Result<Value, String> {
        let params = json!({ "folder": self.dir.path(), "file": FILE_ASKED });
        self.exports.answer(method, &params).unwrap()
    }

    // The export's view once it is over.
    fn ended(&self) -> Value {
        let state = self.exports.0.lock();
        let (state, waited) = self
            .exports
            .0
            .over
            .wait_timeout_while(state, Duration::from_secs(30), |s| s.stop.is_some())
            .unwrap();
        assert!(!waited.timed_out(), "the export did not end");
        json!(state.view)
    }

    // The names in the project's export folder, in order.
    fn listed(&self) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(self.dir.join("dist")) else {
            return Vec::new();
        };
        let mut names: Vec<String> = entries
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    // Wait for the running export to write its file.
    fn writing(&self) {
        let file = self.dir.join("dist/Star-Arena (unfinished)/app");
        let limit = Instant::now() + Duration::from_secs(30);
        while !file.exists() {
            assert!(Instant::now() < limit, "the export wrote nothing");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

const EXPORTED: &str = r#"
echo '{"status":{"line":"Compiling 1/2","progress":0.5}}'
echo 'a line of its own'
echo one > "$out/app"
echo '{"exported":{"name":"Star-Arena-0.1.0-mac"}}'"#;

// Writes, then goes on until it is ended, as does what it started.
const ENDLESS: &str = r#"
sleep 600 &
echo part > "$out/app"
wait"#;

#[test]
fn each_export_gets_a_folder_of_its_own() {
    let fixture = fixture(EXPORTED);
    assert_eq!(fixture.ask("export/start").unwrap()["state"], "running");
    let first = fixture.ended();
    assert_eq!(first["state"], "done", "{first}");
    assert_eq!(first["name"], "Star Arena");
    let made = fixture.dir.join("dist/Star-Arena-0.1.0-mac");
    std::fs::write(made.join("app"), "kept").unwrap();
    fixture.ask("export/start").unwrap();
    let second = fixture.ended();
    assert!(
        second["path"].as_str().unwrap().ends_with("-mac-2"),
        "{second}"
    );
    assert_eq!(
        fixture.listed(),
        ["Star-Arena-0.1.0-mac", "Star-Arena-0.1.0-mac-2"]
    );
    assert_eq!(std::fs::read(made.join("app")).unwrap(), b"kept");

    assert!(fixture.ask("export/reveal").is_ok());
    std::fs::remove_dir_all(fixture.dir.join("dist/Star-Arena-0.1.0-mac-2")).unwrap();
    let gone = fixture.ask("export/reveal").unwrap_err();
    assert!(gone.contains("no longer there"), "{gone}");
    fixture.ask("export/dismiss").unwrap();
    assert_eq!(fixture.ask("export/status").unwrap(), Value::Null);
    assert!(fixture.ask("export/reveal").is_err());
}

#[test]
fn an_export_that_fails_says_why_and_leaves_nothing() {
    let fixture = fixture("echo part > \"$out/app\"\necho 'Error: disk full' >&2\nexit 1");
    fixture.dir.write("dist/Star-Arena-0.1.0-mac/app", b"kept");
    fixture.ask("export/start").unwrap();
    let view = fixture.ended();
    assert_eq!(view["state"], "failed");
    assert_eq!(view["error"], "disk full");
    assert_eq!(fixture.listed(), ["Star-Arena-0.1.0-mac"]);
}

#[test]
fn an_export_that_is_canceled_or_outlived_by_its_server_leaves_nothing() {
    let fixture = fixture(ENDLESS);
    let end: [&dyn Fn(); 2] = [&|| drop(fixture.ask("export/cancel").unwrap()), &|| {
        fixture.exports.end();
    }];
    for end in end {
        fixture.ask("export/start").unwrap();
        fixture.writing();
        let second = fixture.ask("export/start").unwrap_err();
        assert!(second.contains("going on"), "{second}");
        assert!(fixture.ask("export/dismiss").is_err());
        end();
        assert_eq!(fixture.ended(), Value::Null);
        assert!(fixture.listed().is_empty(), "{:?}", fixture.listed());
    }
    assert!(fixture.ask("export/cancel").is_err());
}

// Nothing the page does changes a project while an app in it is exported.
#[test]
fn the_project_is_held_as_it_is_while_it_is_exported() {
    let fixture = fixture(ENDLESS);
    let folder = fixture.dir.path().canonicalize().unwrap();
    let change = || fixture.agents.between_runs(&folder, || Ok(()));
    let upload = fixture.agents.uploading().unwrap();
    assert!(fixture.ask("export/start").is_err());
    drop(upload);

    fixture.ask("export/start").unwrap();
    assert!(change().unwrap_err().contains("being exported"));
    assert!(fixture.agents.uploading().is_err());
    let elsewhere = Path::new("/elsewhere");
    assert!(fixture.agents.between_runs(elsewhere, || Ok(())).is_ok());
    fixture.ask("export/cancel").unwrap();
    fixture.ended();
    assert!(change().is_ok());
    assert!(fixture.agents.uploading().is_ok());
}

#[test]
fn an_export_that_lacks_a_tool_names_it_and_starts_nothing() {
    let fixture = with_tools(EXPORTED, || {
        Err(MissingTool {
            component: "dxc",
            reason: "dxc is not installed".to_string(),
        })
    });
    assert_eq!(
        fixture.ask("export/start").unwrap(),
        json!({ "missing": "dxc" })
    );
    assert_eq!(fixture.ask("export/status").unwrap(), Value::Null);
    assert!(fixture.listed().is_empty());
}
