//! A real `cn serve` exports an app for its page: each export goes in a folder
//! of its own beside the earlier ones, and one that is canceled, or cut off as
//! the server is killed, changes none of them.

mod server_support;

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Lines};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

use concinnity_testing::TempTree;
use serde_json::{Value, json};
use server_support::{homed, post, served};

const APP: &str = "assets/app.jsonl";

// What the folder of an export is called until it is done.
const UNFINISHED: &str = "Hello (unfinished)";

// How long an export may take, most of it compiling the engine's shaders.
const LONG: Duration = Duration::from_mins(8);

struct Server {
    process: Child,
    address: String,
    admits: String,
    folder: PathBuf,
    // Kept open, as the server may print more.
    _printed: Lines<BufReader<ChildStdout>>,
}

// Killed where it stands, with nothing of its own run.
impl Drop for Server {
    fn drop(&mut self) {
        self.process.kill().expect("the server is killed");
        self.process.wait().expect("the server ended");
    }
}

impl Server {
    fn start(home: &Path, project: &Path) -> Self {
        let mut process = Command::new(env!("CARGO_BIN_EXE_cn"))
            .args(["serve", "--port", "0"])
            .envs(homed(home))
            .current_dir(project)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("cn serve starts");
        let mut printed = BufReader::new(process.stdout.take().expect("piped stdout")).lines();
        let (address, token) = served(printed.by_ref().map_while(Result::ok)).expect("its page");
        Self {
            process,
            address,
            admits: format!("Authorization: Bearer {token}\r\nContent-Type: application/json\r\n"),
            folder: project.to_path_buf(),
            _printed: printed,
        }
    }

    fn call(&self, method: &str) -> Value {
        let params = json!({ "folder": self.folder, "file": APP });
        let call = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
        let answer =
            post(&self.address, "/api", &self.admits, &call.to_string()).expect("an answer");
        let (_, body) = answer.split_once("\r\n\r\n").expect("a body");
        let mut body: Value = serde_json::from_str(body).expect("it is JSON");
        assert!(body["error"].is_null(), "{method}: {body}");
        body["result"].take()
    }

    // Start an export, and wait until its folder is made and its process builds.
    fn exporting(&self) {
        // The only project's folder in the tool's own.
        let projects = self.folder.join("home/.concinnity/projects");
        let mut entries = fs::read_dir(projects).expect("the projects' folder reads");
        let build = entries
            .next()
            .expect("one")
            .expect("an entry")
            .path()
            .join("export");
        // One cut off before leaves its build there.
        drop(fs::remove_dir_all(&build));
        let started = self.call("export/start");
        assert_eq!(started["state"], "running", "{started}");
        let cut_off = self.folder.join("dist").join(UNFINISHED);
        until("a build", || {
            (build.exists() && cut_off.exists()).then_some(())
        });
    }

    // How the export going on ends.
    fn ended(&self) -> Value {
        until("the export's end", || {
            let view = self.call("export/status");
            (view["state"] != "running").then_some(view)
        })
    }
}

fn until<T>(what: &str, mut look: impl FnMut() -> Option<T>) -> T {
    let from = Instant::now();
    loop {
        if let Some(found) = look() {
            return found;
        }
        assert!(from.elapsed() < LONG, "waited too long for {what}");
        sleep(Duration::from_millis(50));
    }
}

// Every file under `root` and what it holds, by its path from there.
fn files(root: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut found = BTreeMap::new();
    let mut folders = vec![root.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else if let Ok(held) = fs::read(&path) {
                let name = path.strip_prefix(root).expect("it is under the root");
                found.insert(name.to_string_lossy().replace('\\', "/"), held);
            }
        }
    }
    found
}

// The names of the folders the exports are in.
fn exports(dist: &Path) -> Vec<String> {
    let entries = fs::read_dir(dist).expect("the export folder reads");
    let mut names: Vec<String> = entries
        .map(|entry| {
            entry
                .expect("an entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

#[test]
fn an_export_from_the_page_leaves_the_earlier_ones_alone() {
    let tree = TempTree::new();
    let project = tree.path();
    let home = project.join("home");
    fs::create_dir_all(&home).expect("a home directory");
    fs::create_dir_all(project.join("assets")).expect("an assets folder");
    fs::write(
        project.join(APP),
        "[\"AppConfig\",{\"name\":\"Hello\",\"version\":\"0.1.0\"}]\n",
    )
    .expect("an app");
    let dist = project.join("dist");

    let server = Server::start(&home, project);
    server.call("export/start");
    let first = server.ended();
    assert_eq!(first["state"], "done", "{first}");
    let [kept] = &exports(&dist)[..] else {
        panic!("one folder: {:?}", exports(&dist));
    };
    let before = files(&dist);
    let zip = format!("{kept}/{kept}.zip");
    assert!(before.contains_key(&zip), "no {zip}: {:?}", before.keys());

    server.exporting();
    server.call("export/cancel");
    assert_eq!(server.ended(), Value::Null);
    assert_eq!(files(&dist), before);
    assert_eq!(exports(&dist), [kept.as_str()]);

    server.exporting();
    drop(server);
    let server = Server::start(&home, project);
    assert_eq!(server.call("export/status"), Value::Null);
    assert_eq!(exports(&dist), [UNFINISHED, kept]);

    server.call("export/start");
    let second = server.ended();
    assert_eq!(second["state"], "done", "{second}");
    let numbered = format!("{kept}-2");
    assert_eq!(exports(&dist), [UNFINISHED, kept, &numbered]);
    let after = files(&dist);
    for (name, held) in &before {
        assert!(after.get(name) == Some(held), "{name} changed");
    }
}
