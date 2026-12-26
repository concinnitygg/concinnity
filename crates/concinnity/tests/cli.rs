//! End-to-end tests that drive the built `cn` binary through the paths
//! that never touch the renderer: `--help`, an unknown subcommand, `cn mcp` and
//! `cn serve` with no session open, and every authoring subcommand
//! (`cook` / `add` / `rm` / `list` / `explain` / `check` / `docs` / `export` /
//! `install-skill`). They exercise `fn main()` and the command dispatch (which the
//! in-crate unit tests cannot, since those never run the binary), plus the
//! application discovery each command reaches for when no `-f` is given,
//! which read process-global path anchors that a unit test in the shared test
//! binary could not redirect without racing its neighbors. Under
//! `cargo llvm-cov` the profile data the spawned binary writes on exit is
//! merged, so this coverage counts.
//!
//! Only the non-engine paths are driven here; `cn run` and `cn bench` stand up
//! a renderer + window and are verified by screenshot probes instead, but for a
//! headless benchmark, which needs neither.

mod server_support;

use concinnity_core::math::SaturatingFrom;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use server_support::{homed, served};

// Path to the freshly built binary, provided by Cargo to integration tests.
const BIN: &str = env!("CARGO_BIN_EXE_cn");

// Run `cn` in the working directory, with a home directory of its own.
fn run(args: &[&str]) -> Output {
    let home = tempfile::tempdir().expect("create temp home dir");
    Command::new(BIN)
        .args(args)
        .envs(homed(home.path()))
        .output()
        .expect("spawn cn binary")
}

// The starter application the authoring tests operate on. An AppConfig and a
// lone TextLabel, which the build expands into a runnable application by
// injecting the renderer stack.
const HELLO_APP: &str = "[\"AppConfig\",{\"name\":\"Hello\"}]\n\
     [\"TextLabel\",{\"$id\":\"hello_world\",\"content\":\"Hello, world!\"}]\n";

// An isolated project for one test: a temp directory the spawned binary runs in.
// Per process, so tests can run in parallel, and an empty project really is
// empty.
struct Project {
    dir: tempfile::TempDir,
}

impl Project {
    // A project with no application at all, so discovery finds none and each
    // subcommand takes its not-found path.
    fn empty() -> Self {
        Self {
            dir: tempfile::tempdir().expect("create temp project dir"),
        }
    }

    // A project whose `app.jsonl` holds `content`.
    fn with_app(content: &str) -> Self {
        let project = Self::empty();
        project.write("app.jsonl", content);
        project
    }

    // Write `content` to `rel` under the project.
    fn write(&self, rel: &str, content: &str) {
        let path = self.path().join(rel);
        std::fs::create_dir_all(path.parent().expect("a file has a parent")).expect("create dir");
        std::fs::write(path, content).expect("write file");
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    // The `.jsonl` files at the top of the project.
    fn apps(&self) -> Vec<PathBuf> {
        std::fs::read_dir(self.path())
            .expect("read the project")
            .map(|entry| entry.expect("read an entry").path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
            .collect()
    }

    // The file of the application `cn add` started, which it names after the
    // project's folder.
    fn started(&self) -> PathBuf {
        let mut apps = self.apps();
        assert_eq!(apps.len(), 1, "one application was expected: {apps:?}");
        apps.remove(0)
    }

    // The path of the file `with_app` wrote, for the subcommands that take an
    // explicit `--file` instead of discovering one.
    fn app_path(&self) -> String {
        self.path().join("app.jsonl").to_string_lossy().into_owned()
    }

    fn cn(&self, args: &[&str]) -> Output {
        Command::new(BIN)
            .args(args)
            .envs(per_user(self.path()))
            .current_dir(self.path())
            .output()
            .expect("spawn cn binary")
    }

    // Write a source file into the project's `assets/`, which a line names as
    // `assets/<name>`.
    fn write_asset(&self, name: &str, bytes: &[u8]) {
        let dir = self.path().join("assets");
        std::fs::create_dir_all(&dir).expect("create assets dir");
        std::fs::write(dir.join(name), bytes).expect("write asset");
    }

    // The folder a build or a run of this project writes to: the only one in
    // the stand-in home's `projects`.
    fn outputs(&self) -> PathBuf {
        let projects = self.path().join(HOME).join(".concinnity").join("projects");
        let mut found = std::fs::read_dir(&projects)
            .expect("a build made the folder")
            .map(|entry| entry.expect("entry").path());
        let outputs = found.next().expect("one project's folder");
        assert!(
            found.next().is_none(),
            "a second folder in {}",
            projects.display()
        );
        outputs
    }

    // The blob a build wrote.
    fn blob(&self) -> Vec<u8> {
        std::fs::read(self.outputs().join("data").join("0")).expect("read blob")
    }
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

// Assert success, surfacing the child's stderr on failure so a broken run is
// diagnosable from the test output alone.
fn expect_ok(out: &Output, what: &str) {
    assert!(out.status.success(), "{what} failed: {}", stderr(out));
}

#[test]
fn help_exits_zero() {
    let out = run(&["--help"]);
    assert!(out.status.success(), "--help should exit 0");
    assert!(String::from_utf8_lossy(&out.stdout).contains("Usage"));
}

// The subcommand, the long flag, and the short render the same line: they
// share one source, and nothing else proves the flags reach it.
#[test]
fn every_version_spelling_prints_the_same_line() {
    let expected = stdout(&run(&["version"]));
    assert!(
        expected.starts_with(&format!("cn {}", env!("CARGO_PKG_VERSION"))),
        "cn version printed {expected:?}"
    );
    for args in [&["--version"] as &[&str], &["-V"]] {
        let out = run(args);
        expect_ok(&out, &format!("cn {}", args.join(" ")));
        assert_eq!(
            stdout(&out),
            expected,
            "cn {} printed a different line",
            args.join(" ")
        );
    }
}

// The build stamp: a commit and its date off a checkout, the build date
// otherwise. A build that stamped neither would print the bare version.
#[test]
fn the_version_carries_a_build_stamp() {
    let line = stdout(&run(&["version"]));
    let stamp = line.trim().split_once(" (").map_or_else(
        || panic!("no build stamp in {line:?}"),
        |(_, stamp)| stamp.trim_end_matches(')').to_string(),
    );
    let date = stamp.rsplit(' ').next().expect("a stamp has a last field");
    assert_eq!(date.split('-').count(), 3, "{date} is not a date");
}

// A command argv does not know is a usage error. Nothing here spawns a window:
// the binary exits at parse.
#[test]
fn an_unknown_subcommand_is_a_usage_error() {
    let out = run(&["edtior"]);
    assert!(
        !out.status.success(),
        "an unknown subcommand should be a usage error"
    );
    assert!(stderr(&out).contains("edtior"), "{}", stderr(&out));
}

// A bare invocation without a terminal runs nothing: it prints the help, as
// `--help` does.
#[test]
fn a_bare_invocation_prints_the_help() {
    let out = run(&[]);
    let help = stderr(&out);
    // The usage line carries the binary name, which Windows spells with its
    // `.exe` suffix.
    assert!(help.contains("Usage: cn"), "{help}");
    for command in ["cook", "check", "run", "bench"] {
        assert!(help.contains(command), "{help}");
    }
    // The editor is retired: it is no command.
    assert!(
        !help.lines().any(|l| l.trim_start().starts_with("edit ")),
        "{help}"
    );
    assert!(!help.contains("[default command]"), "{help}");
}

// `-q` silences logging only: a command's own output still prints.
#[test]
fn quiet_keeps_a_commands_own_output() {
    let project = Project::with_app(HELLO_APP);
    let out = project.cn(&["-q", "check"]);
    expect_ok(&out, "cn -q check");
    assert!(stdout(&out).contains("passed"), "{}", stdout(&out));
}

// Every file under `dir` with its bytes, by path.
fn files_under(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = BTreeMap::new();
    for entry in std::fs::read_dir(dir).expect("read dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            files.extend(files_under(&path));
        } else {
            let bytes = std::fs::read(&path).expect("read file");
            files.insert(path, bytes);
        }
    }
    files
}

// A benchmark given a folder of its own keeps everything there and writes its
// report as JSON. It leaves the person's settings, saves and caches as they
// were, and does not read their settings, which here are no settings at all.
#[test]
fn a_benchmark_kept_apart_leaves_the_persons_state_alone() {
    let project = Project::with_app(
        "[\"AppConfig\",{\"name\":\"Hello\",\"headless\":true}]\n\
         [\"BenchmarkConfig\",{\"warmup_seconds\":0.02,\"phases\":[{\"name\":\"only\",\"seconds\":0.1}]}]\n",
    );
    expect_ok(&project.cn(&["cook"]), "cn cook");
    std::fs::create_dir(project.outputs().join("saves")).expect("create saves");
    std::fs::write(project.outputs().join("saves/save1"), "mine").expect("write a save");
    std::fs::write(project.outputs().join("settings"), "mine").expect("write settings");
    project.write(&format!("{HOME}/.concinnity/settings.json"), "not settings");
    let mut before = files_under(project.path());

    let args = [
        "bench",
        "--state-dir",
        "out/state",
        "--report",
        "out/r.json",
    ];
    for _run in 0..2 {
        expect_ok(&project.cn(&args), "cn bench --state-dir");
    }

    let mut after = files_under(project.path());
    let mut kept = after.split_off(&project.path().join("out"));
    after.append(&mut kept.split_off(&project.path().join("out0")));
    // The machine's one lock on its GPU is shared.
    let lock = project.path().join(HOME).join(".concinnity/gpu.lock");
    before.insert(lock, Vec::new());
    assert!(
        before == after,
        "{:?} became {:?}",
        before.keys(),
        after.keys()
    );
    assert!(kept.contains_key(&project.path().join("out/state/cook-lock.json")));
    let report = &kept[&project.path().join("out/r.json")];
    let report: Value = serde_json::from_slice(report).expect("the report is JSON");
    assert_eq!(report["measured"]["completed"], true, "{report}");
    assert_eq!(report["measured"]["phases"][0]["name"], "only");

    // A project's own folder is not taken for a run's, and a report that
    // cannot be written fails the command.
    let own = project.outputs();
    let own = own.to_str().expect("a path in UTF-8");
    for args in [
        ["bench", "--state-dir", own],
        ["bench", "--report", "assets"],
    ] {
        assert!(!project.cn(&args).status.success(), "{args:?}");
        assert!(project.outputs().join("saves/save1").is_file());
    }
}

// The home directory holds the tool's own `.concinnity`, so it is no project:
// a command that works on one refuses it, and one about the tool still runs.
// A server started there knows no project, so it opens the application beside
// it for nobody and builds nothing into the folder.
#[test]
fn the_home_directory_is_not_a_project() {
    let project = Project::with_app(HELLO_APP);
    let at_home = |args: &[&str]| {
        Command::new(BIN)
            .args(args)
            .envs(homed(project.path()))
            .current_dir(project.path())
            .output()
            .expect("spawn cn binary")
    };
    let refused = at_home(&["check"]);
    assert!(!refused.status.success());
    let why = String::from_utf8_lossy(&refused.stderr);
    assert!(why.contains("home directory"), "{why}");
    expect_ok(&at_home(&["version"]), "cn version");

    let replies = mcp_homed(
        &project,
        project.path(),
        &[],
        &[
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"session-open"}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"session-status"}}"#,
        ],
    );
    let result = &replies[&1]["result"];
    assert_eq!(result["isError"], true, "{result}");
    let text = result["content"][0]["text"].to_string();
    assert!(text.contains("name the project folder to open"), "{text}");
    assert_ne!(replies[&2]["result"]["isError"], true, "{replies:?}");
    let left: Vec<_> = std::fs::read_dir(project.path())
        .expect("the folder reads")
        .map(|entry| entry.expect("an entry").file_name())
        .filter(|name| name != "app.jsonl" && name != ".concinnity")
        .collect();
    assert!(left.is_empty(), "{left:?}");
}

// The folder in `dir` that stands in for the home directory.
const HOME: &str = ".home";

// Every per-user folder a platform names, pointed into `dir`, so a run sees no
// GPU lock, server record or settings of this machine's. Not `dir` itself,
// which a run would refuse as a project in the home directory.
fn per_user(dir: &Path) -> [(&'static str, PathBuf); 4] {
    homed(&dir.join(HOME))
}

// Drive `cn mcp --standalone` over stdin in `project`, one JSON-RPC message per
// line, and collect its replies by id. Every line it prints must be one.
fn mcp(project: &Project, args: &[&str], messages: &[&str]) -> BTreeMap<u64, Value> {
    mcp_homed(project, &project.path().join(HOME), args, messages)
}

// `mcp` with `home` the home directory.
fn mcp_homed(
    project: &Project,
    home: &Path,
    args: &[&str],
    messages: &[&str],
) -> BTreeMap<u64, Value> {
    let mut child = Command::new(BIN)
        .args(["mcp", "--standalone"])
        .args(args)
        .envs(homed(home))
        .current_dir(project.dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn cn mcp");
    let mut stdin = child.stdin.take().expect("piped stdin");
    for message in messages {
        writeln!(stdin, "{message}").expect("write one message");
    }
    drop(stdin);
    let out = child.wait_with_output().expect("cn mcp exits on EOF");
    assert!(out.status.success(), "cn mcp: {}", out.status);
    replies(&out.stdout)
}

fn replies(stdout: &[u8]) -> BTreeMap<u64, Value> {
    String::from_utf8_lossy(stdout)
        .lines()
        .map(|line| {
            let reply: Value =
                serde_json::from_str(line).expect("stdout carries only the protocol");
            (reply["id"].as_u64().expect("an id"), reply)
        })
        .collect()
}

const INITIALIZE: &str =
    r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#;

// With no session open the protocol, the tool list and the status answer, and a
// verb is a failed result naming the tool that opens a session.
#[test]
fn mcp_answers_with_no_session_open() {
    let replies = mcp(
        &Project::empty(),
        &[],
        &[
            INITIALIZE,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"ping"}}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"session-status"}}"#,
        ],
    );
    assert_eq!(replies.len(), 4, "a notification is not answered");
    assert!(replies[&1]["result"]["serverInfo"].is_object());
    let tools = replies[&2]["result"]["tools"].as_array().expect("tools");
    for name in ["session-open", "ping"] {
        assert!(tools.iter().any(|tool| tool["name"] == name), "{name}");
    }
    assert_eq!(replies[&3]["result"]["isError"], true);
    let text = |id: u64| replies[&id]["result"]["content"][0]["text"].to_string();
    assert!(text(3).contains("session-open"), "{}", text(3));
    assert!(text(4).contains("open"), "{}", text(4));
}

// A file that does not compile is logged and fails the open, and the server goes
// on to answer the next call. A project the server does not know is refused.
// The log stays off stdout.
#[test]
fn mcp_outlives_a_session_that_does_not_open() {
    let project = Project::empty();
    project.write("broken.jsonl", "[\"NoSuchAsset\",{}]\n");
    project.write("elsewhere/app.jsonl", HELLO_APP);
    let replies = mcp(
        &project,
        &[],
        &[
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"session-open","arguments":{"file":"broken.jsonl"}}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"session-open","arguments":{"file":"missing.jsonl"}}}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"session-open","arguments":{"project":"elsewhere"}}}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"session-status"}}"#,
        ],
    );
    for (id, why) in [
        (1, "validation failed"),
        (2, "missing.jsonl"),
        (3, "not a project this server knows"),
    ] {
        let result = &replies[&id]["result"];
        assert_eq!(result["isError"], true, "{result}");
        let text = result["content"][0]["text"].to_string();
        assert!(text.contains(why), "{text}");
    }
    assert_ne!(replies[&4]["result"]["isError"], true, "{}", replies[&4]);
}

// A session a server opens is what an agent looks at and plays, so it reads the
// applications' own files and the assets folder alone, as an agent does. The
// open is refused as a file that does not validate is, before anything is drawn,
// though all the file holds is valid.
#[test]
fn a_servers_session_reads_only_what_an_agent_sees() {
    let project = Project::with_app(HELLO_APP);
    let part = "[\"TextLabel\",{\"$id\":\"part\",\"content\":\"SECRET_MARK\"}]\n";
    project.write("src/part.jsonl", part);
    project.write("assets/.kept/part.jsonl", part);
    for (file, path) in [
        ("a.jsonl", "src/part.jsonl"),
        ("b.jsonl", "assets/.kept/part.jsonl"),
    ] {
        project.write(
            file,
            &format!("{HELLO_APP}[\"Include\",{{\"path\":\"{path}\"}}]\n"),
        );
    }
    let open = |file: &str| {
        format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"session-open","arguments":{{"file":"{file}"}}}}}}"#
        )
    };
    for file in ["a.jsonl", "b.jsonl"] {
        let replies = mcp(&project, &[], &[&open(file)]);
        let result = &replies[&1]["result"];
        assert_eq!(result["isError"], true, "{result}");
        let text = result["content"][0]["text"].to_string();
        assert!(text.contains("validation failed"), "{text}");
        assert!(!text.contains("SECRET_MARK"), "{text}");
    }
}

// Ends the server however its test returns.
struct Server(std::process::Child);

impl Drop for Server {
    fn drop(&mut self) {
        self.0.kill().expect("stop the server");
        self.0.wait().expect("the server ended");
    }
}

// Post `body` to `/mcp` at `address` with the extra header `fields`, and return
// the response.
fn post(address: &str, fields: &str, body: &str) -> String {
    server_support::post(address, "/mcp", fields, body).expect("a response")
}

// The token the running server recorded for its clients, in the tool's folder
// of the home directory in `dir`.
fn recorded_token(dir: &Path) -> String {
    let record = dir.join(HOME).join(".concinnity/server.json");
    let text = std::fs::read_to_string(record).expect("the record reads");
    let fields: Value = serde_json::from_str(&text).expect("the record is JSON");
    fields["token"].as_str().expect("a token").to_string()
}

// `cn serve` started with no stdin, as a script does, serves until it is stopped.
// Its MCP answers only the token it recorded, not the page's it prints; a second
// `cn serve` finds it rather than starting another and lets it open sessions in
// its own folder, and a `cn mcp` carries its client to it.
#[test]
fn a_server_serves_its_token_holders_and_is_found_by_the_next_command() {
    let project = Project::empty();
    let start = |dir: &Path, args: &[&str]| {
        Command::new(BIN)
            .args(args)
            .envs(per_user(project.dir.path()))
            .current_dir(dir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn cn serve")
    };
    let mut server = Server(start(project.dir.path(), &["serve", "--port", "0"]));
    let mut out = BufReader::new(server.0.stdout.take().expect("piped stdout")).lines();
    let printed = out.by_ref().map(|line| line.expect("an output line"));
    let (address, page_token) = served(printed).expect("the server prints its page");
    let address = address.as_str();
    let token = recorded_token(project.dir.path());
    assert_ne!(token, page_token);

    let refused = post(address, "", INITIALIZE);
    assert!(refused.starts_with("HTTP/1.1 401 "), "{refused}");
    let page_bearer = format!("Authorization: Bearer {page_token}\r\n");
    let not_mcp = post(address, &page_bearer, INITIALIZE);
    assert!(not_mcp.starts_with("HTTP/1.1 401 "), "{not_mcp}");
    let bearer = format!("Authorization: Bearer {token}\r\n");
    let answered = post(address, &bearer, INITIALIZE);
    assert!(answered.contains("serverInfo"), "{answered}");
    let foreign = post(
        address,
        &format!("{bearer}Origin: http://localhost:3000\r\n"),
        INITIALIZE,
    );
    assert!(foreign.starts_with("HTTP/1.1 403 "), "{foreign}");

    // Naming both a file and an app is refused only once the project is known.
    let levels = project.dir.path().join("levels");
    std::fs::create_dir(&levels).expect("a subfolder");
    let open_levels = json!({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": { "name": "session-open", "arguments": {
            "project": levels, "file": "a.jsonl", "app": "A",
        }},
    })
    .to_string();
    let unknown = post(address, &bearer, &open_levels);
    assert!(
        unknown.contains("not a project this server knows"),
        "{unknown}"
    );

    let again = start(&levels, &["serve"]).wait_with_output().expect("ends");
    assert!(again.status.success(), "{}", again.status);
    let port = address.rsplit_once(':').expect("a port").1;
    let running = format!("already running on port {port}");
    assert!(stdout(&again).contains(&running), "{}", stdout(&again));
    let known = post(address, &bearer, &open_levels);
    assert!(known.contains("not both"), "{known}");

    // A `cn serve` in the home directory finds the server and brings it no
    // project.
    let home = project.dir.path().join(HOME);
    let at_home = start(&home, &["serve"]).wait_with_output().expect("ends");
    assert!(at_home.status.success(), "{}", at_home.status);
    assert!(stdout(&at_home).contains(&running), "{}", stdout(&at_home));

    // A client started in another folder joins the server with it.
    let tools = project.dir.path().join("tools");
    std::fs::create_dir(&tools).expect("a subfolder");
    let mut client = Command::new(BIN)
        .arg("mcp")
        .envs(per_user(project.dir.path()))
        .current_dir(&tools)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn cn mcp");
    let mut stdin = client.stdin.take().expect("piped stdin");
    writeln!(stdin, "{INITIALIZE}").expect("sent");
    drop(stdin);
    let carried = client
        .wait_with_output()
        .expect("cn mcp ends with its client");
    assert!(carried.status.success(), "{}", carried.status);
    assert!(replies(&carried.stdout)[&1]["result"]["serverInfo"].is_object());
    let open_tools = json!({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": { "name": "session-open", "arguments": {
            "project": tools, "file": "a.jsonl", "app": "A",
        }},
    })
    .to_string();
    let joined = post(address, &bearer, &open_tools);
    assert!(joined.contains("not both"), "{joined}");
    assert!(server.0.try_wait().expect("its status").is_none());
}

// Metal validation relaunches the process before it answers, with the client's
// pipes still attached.
#[cfg(target_os = "macos")]
#[test]
fn mcp_answers_after_the_metal_validation_relaunch() {
    let replies = mcp(&Project::empty(), &["--graphics-validation"], &[INITIALIZE]);
    assert!(replies[&1]["result"]["serverInfo"].is_object());
}

// `cn list` with no --file finds the project's application, the branch
// an explicit path never reaches.
#[test]
fn list_finds_the_application_and_prints_the_asset_table() {
    let project = Project::with_app(HELLO_APP);
    let out = project.cn(&["list"]);
    expect_ok(&out, "cn list");

    let printed = stdout(&out);
    assert!(printed.contains("hello_world"), "got: {printed}");
    assert!(printed.contains("TextLabel"), "got: {printed}");
    assert!(printed.contains("2 asset(s)"), "got: {printed}");
}

// With several applications, a command that needs one lists them and asks for
// `--app`, which then picks one by its AppConfig name.
#[test]
fn several_applications_are_picked_by_name() {
    let project = Project::with_app(HELLO_APP);
    project.write(
        "arena.jsonl",
        "[\"AppConfig\",{\"name\":\"Arena\"}]\n[\"Logger\",{\"$id\":\"arena_log\"}]\n",
    );
    // Only a file directly in the project is an application.
    project.write(
        "assets/kits/deep.jsonl",
        "[\"AppConfig\",{\"name\":\"Deep\"}]\n",
    );

    let out = project.cn(&["list"]);
    assert!(!out.status.success(), "two applications need a name");
    let failure = stderr(&out);
    assert!(failure.contains("--app"), "{failure}");
    assert!(failure.contains("Hello"), "{failure}");
    assert!(failure.contains("Arena"), "{failure}");
    assert!(!failure.contains("Deep"), "{failure}");

    let out = project.cn(&["list", "--app", "Arena"]);
    expect_ok(&out, "cn list --app Arena");
    assert!(stdout(&out).contains("arena_log"), "{}", stdout(&out));

    let out = project.cn(&["list", "--app", "Nope"]);
    assert!(!out.status.success(), "an unknown application should fail");
    assert!(stderr(&out).contains("Nope"), "{}", stderr(&out));
}

// A project without an application says so rather than guessing at a file.
#[test]
fn a_project_without_an_application_is_reported() {
    let project = Project::empty();
    project.write("assets/app.jsonl", HELLO_APP);
    project.write("kit.jsonl", "[\"Logger\",{}]\n");
    let out = project.cn(&["list"]);
    assert!(!out.status.success(), "no application should fail");
    assert!(
        stderr(&out).contains("no application found"),
        "{}",
        stderr(&out)
    );
}

// The expanded listing runs the build's front half, so it reports the injected
// companions the authored file never mentions, each tagged with its pass.
#[test]
fn list_expanded_tags_injected_assets_with_their_pass() {
    let project = Project::with_app(HELLO_APP);
    let out = project.cn(&["list", "--expanded"]);
    expect_ok(&out, "cn list --expanded");

    let printed = stdout(&out);
    assert!(printed.contains("hello_world"), "got: {printed}");
    assert!(printed.contains("authored"), "got: {printed}");
    assert!(printed.contains("injected:"), "got: {printed}");
    assert!(printed.contains("after expansion"), "got: {printed}");
}

// The system listing builds the world the way the runtime would and pairs each
// scheduled system with the condition that gates it in.
#[test]
fn list_systems_names_each_system_and_its_gate() {
    let project = Project::with_app(HELLO_APP);
    let out = project.cn(&["list", "--systems"]);
    expect_ok(&out, "cn list --systems");

    let printed = stdout(&out);
    assert!(printed.contains("system(s), in order"), "got: {printed}");
    assert!(printed.contains("GraphicsSystem"), "got: {printed}");
    // The gate column names the condition that pulled the system in.
    assert!(
        printed.contains("the world runs with a window"),
        "got: {printed}"
    );
}

// An injected asset has no line in the authored file, so `cn explain` printing a
// pasteable one is the only way to override it. The window a label is drawn in
// is the companion every drawn world receives.
#[test]
fn explain_prints_an_injected_asset_as_a_pasteable_line() {
    let project = Project::with_app(HELLO_APP);
    let out = project.cn(&["explain", "Window"]);
    expect_ok(&out, "cn explain Window");

    let printed = stdout(&out);
    assert!(printed.contains("injected:companion"), "got: {printed}");
    // The application's name fills the injected window's title.
    assert!(
        printed.contains("\n[\"Window\",{\"title\":\"Hello\",\"$id\":\"Window\"}]"),
        "got: {printed}"
    );
}

#[test]
fn explain_of_an_unknown_name_fails() {
    let project = Project::with_app(HELLO_APP);
    let out = project.cn(&["explain", "no_such_asset"]);
    assert!(!out.status.success(), "an unknown name should fail");
    assert!(stderr(&out).contains("no_such_asset"), "{}", stderr(&out));
}

// `cn check` validates without cooking; with no `-f` it checks every `.jsonl`
// file under the directory it ran in.
#[test]
fn check_validates_the_files_under_the_directory() {
    let project = Project::with_app(HELLO_APP);
    let out = project.cn(&["check"]);
    expect_ok(&out, "cn check");
    assert!(stdout(&out).contains("passed"), "{}", stdout(&out));
}

// A project that names its assets folder is checked there: what is in `assets/`
// is no longer its content.
#[test]
fn a_project_that_renames_its_assets_folder_is_worked_on_there() {
    let project = Project::empty();
    project.write(".concinnity/settings.json", r#"{"assets_dir":"content"}"#);
    project.write("assets/old.jsonl", "[\"NotARealAssetType\",{}]\n");
    project.write("content/intro.txt", "Hello\n");

    let out = project.cn(&["add", "content/intro.txt"]);
    expect_ok(&out, "cn add");
    let app = project.started();
    let text = std::fs::read_to_string(&app).expect("the app");
    assert!(text.contains("Hello"), "{text}");

    let out = project.cn(&["check"]);
    expect_ok(&out, "cn check");
    let checked = app.file_name().expect("its name");
    assert!(
        stdout(&out).contains(&*checked.to_string_lossy()),
        "{}",
        stdout(&out)
    );
    let out = project.cn(&["list"]);
    expect_ok(&out, "cn list");

    // Settings that name no usable folder stop a command, which reads no
    // other folder in their place.
    project.write(".concinnity/settings.json", r#"{"assets_dir":"a/b"}"#);
    project.write("app.jsonl", HELLO_APP);
    for command in ["check", "list"] {
        let out = project.cn(&[command]);
        assert!(!out.status.success(), "cn {command}");
        assert!(stderr(&out).contains("assets_dir"), "{}", stderr(&out));
    }
    // A command about the tool itself opens no project, so it says what is
    // wrong and runs.
    let out = project.cn(&["version"]);
    expect_ok(&out, "cn version");
    assert!(stderr(&out).contains("Warning"), "{}", stderr(&out));
    assert!(stderr(&out).contains("assets_dir"), "{}", stderr(&out));
}

#[test]
fn check_reports_an_invalid_file() {
    let project = Project::with_app("[\"NotARealAssetType\",{\"$id\":\"x\"}]\n");
    let out = project.cn(&["check"]);
    assert!(!out.status.success(), "an unknown asset type should fail");
}

// A real compile, covering both ways `cn cook` resolves its file: the
// application when no --file is given, and an explicit path when one is. The
// second cook reuses the first one's cache, so only one cook is paid for.
#[test]
fn cook_compiles_the_application_and_an_explicit_file() {
    let project = Project::with_app(HELLO_APP);
    // What an earlier version left in the project.
    project.write("cook-lock.json", "{}");
    project.write("saves/slot", "mine");
    project.write("data/0", "old");

    let out = project.cn(&["cook"]);
    expect_ok(&out, "cn cook");
    // The blobs and the lock file land in the project's folder in the tool's
    // own, which names the project, and the project is left as authored.
    let outputs = project.outputs();
    assert!(outputs.join("data").join("0").exists(), "no blob written");
    assert!(
        outputs.join("cook-lock.json").exists(),
        "no lock file written"
    );
    let record = std::fs::read_to_string(outputs.join("project.json")).expect("record");
    let record: Value = serde_json::from_str(&record).expect("record parses");
    let real = project.path().canonicalize().expect("project");
    assert_eq!(record["project"], real.to_str().expect("utf-8"));
    let mut left: Vec<String> = std::fs::read_dir(project.path())
        .expect("project")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .into_string()
                .expect("utf-8")
        })
        .collect();
    left.sort();
    assert_eq!(left, [HOME, "app.jsonl", "cook-lock.json", "data"]);
    // The saves moved over, and the blobs no build reads are named once.
    assert_eq!(
        std::fs::read(outputs.join("saves/slot")).expect("saves"),
        b"mine"
    );
    assert_eq!(
        std::fs::read(project.path().join("data/0")).expect("kept"),
        b"old"
    );
    assert!(stderr(&out).contains("no longer used"), "{}", stderr(&out));

    let out = project.cn(&["cook", "-f", &project.app_path()]);
    expect_ok(&out, "cn cook -f");
    assert!(!stderr(&out).contains("no longer used"), "{}", stderr(&out));
}

// The app with a `File` read from `path`.
fn app_with_rock(path: &str) -> String {
    let path = serde_json::to_string(path).expect("a path");
    format!("{HELLO_APP}[\"File\",{{\"$id\":\"rock\",\"path\":{path},\"kind\":\"obj\"}}]\n")
}

// No cook reads a file from outside the project, by a full path, `..` or a
// link. A cook of an agent's work reads the applications' own files and the
// assets folder alone, whatever an earlier cook of the same file left cached.
#[test]
fn a_cook_reads_only_the_files_it_may() {
    let outside = tempfile::tempdir().expect("a folder outside");
    let outside = outside.path().canonicalize().expect("real");
    std::fs::write(outside.join("rock.obj"), rock_obj(0.5)).expect("write");
    let refused = |project: &Project, args: &[&str], said: &str| {
        let out = project.cn(args);
        assert!(!out.status.success(), "{args:?} read it");
        assert!(stderr(&out).contains(said), "{}", stderr(&out));
    };

    let project = Project::with_app(&app_with_rock("src/rock.obj"));
    project.write("src/rock.obj", &rock_obj(0.5));
    expect_ok(&project.cn(&["cook"]), "cn cook");
    refused(&project, &["cook", "--seen"], "may be used here");
    refused(
        &project,
        &["cook", "--seen", "-f", "app.jsonl"],
        "may be used here",
    );
    expect_ok(&project.cn(&["cook"]), "cn cook again");

    project.write("assets/rock.obj", &rock_obj(0.5));
    project.write("app.jsonl", &app_with_rock("assets/rock.obj"));
    expect_ok(&project.cn(&["cook", "--seen"]), "cn cook --seen");

    let full = outside.join("rock.obj");
    #[cfg_attr(not(unix), expect(unused_mut, reason = "the links are added on unix"))]
    let mut ways = vec![full.to_string_lossy().into_owned()];
    #[cfg(unix)]
    {
        // Up from the project's real folder, whatever the temp folder links to.
        let real = project.path().canonicalize().expect("real");
        let up = "../".repeat(real.components().count() - 1);
        ways.push(format!("{up}{}", ways[0].trim_start_matches('/')));
        std::os::unix::fs::symlink(&outside, project.path().join("assets/out")).expect("link");
        ways.push("assets/out/rock.obj".to_string());
    }
    for way in ways {
        project.write("app.jsonl", &app_with_rock(&way));
        for command in ["cook", "check"] {
            refused(&project, &[command], "content root");
        }
    }
}

// Removing a name the file does not declare reports the ones it does, so a typo
// is self-correcting.
#[test]
fn rm_of_an_unknown_name_lists_the_known_names() {
    let project = Project::with_app(HELLO_APP);
    let out = project.cn(&["rm", "not_here"]);
    assert!(!out.status.success(), "removing an absent name should fail");

    let failure = stderr(&out);
    assert!(failure.contains("not_here"), "got: {failure}");
    assert!(failure.contains("hello_world"), "got: {failure}");
}

#[test]
fn add_of_an_unresolvable_target_fails() {
    let project = Project::with_app(HELLO_APP);
    let out = project.cn(&["add", "NotARealAssetType"]);
    assert!(!out.status.success(), "an unresolvable target should fail");
    assert!(
        stderr(&out).contains("could not resolve"),
        "{}",
        stderr(&out)
    );
}

// `cn add` takes several targets in one call and only edits the file: the
// blobs are left for `run` or `cook` to write.
#[test]
fn add_edits_the_application_with_every_target_and_cooks_nothing() {
    let project = Project::with_app(HELLO_APP);
    project.write("assets/notes.txt", "hello");
    // A file outside the assets folder is refused, and nothing is copied.
    let elsewhere = Project::empty();
    elsewhere.write("notes.txt", "elsewhere");
    let outside = elsewhere.path().join("notes.txt");
    project.write("README.txt", "the repository's");
    for outside in [&*outside.to_string_lossy(), "README.txt"] {
        let out = project.cn(&["add", outside]);
        assert!(!out.status.success(), "a file outside the assets folder");
        assert!(stderr(&out).contains("assets folder"), "{}", stderr(&out));
    }
    // A path is read from the working directory, never found in the assets
    // folder instead.
    project.write("assets/only.txt", "there");
    let out = project.cn(&["add", "only.txt"]);
    assert!(!out.status.success(), "a file only the assets folder holds");
    assert!(stderr(&out).contains("no such file"), "{}", stderr(&out));
    // A target is named from the working directory, and its line from the
    // project's folder.
    // A whole entry is taken as one, whatever its text holds, and so is a
    // type name.
    let out = project.cn(&[
        "add",
        "./assets/notes.txt",
        "Window",
        r#"["Camera3D",{"position":[0.0,4.0,22.5]}]"#,
        r#"["Shader",{"$id":"water","fragment":"assets/shaders/water.hlsl"}]"#,
    ]);
    expect_ok(&out, "add");

    let app = std::fs::read_to_string(project.path().join("app.jsonl")).expect("read app");
    assert!(app.contains("\"notes\""), "{app}");
    assert!(app.contains("\"Window\""), "{app}");
    assert!(app.contains("22.5"), "{app}");
    assert!(app.contains("assets/shaders/water.hlsl"), "{app}");
    assert!(!project.path().join("data").exists(), "add wrote blobs");
}

// `-f` adds to any file, here one that is not an application.
#[test]
fn add_edits_the_file_it_is_given() {
    let project = Project::with_app(HELLO_APP);
    project.write("props/kit.jsonl", "");
    let out = project.cn(&[
        "add",
        "PointLight",
        "--id",
        "kit_log",
        "-f",
        "props/kit.jsonl",
    ]);
    expect_ok(&out, "add -f");

    let kit = std::fs::read_to_string(project.path().join("props/kit.jsonl")).expect("read kit");
    assert!(kit.contains("\"kit_log\""), "{kit}");
    let app = std::fs::read_to_string(project.path().join("app.jsonl")).expect("read app");
    assert!(!app.contains("kit_log"), "{app}");
}

// With no application, `cn add` starts one at the top of the project,
// declaring its AppConfig.
#[test]
fn add_without_an_application_starts_one() {
    let project = Project::empty();
    let out = project.cn(&["add", "PointLight"]);
    expect_ok(&out, "add into an empty project");

    let app = std::fs::read_to_string(project.started()).expect("read app");
    assert!(app.starts_with("[\"AppConfig\","), "{app}");
    assert!(app.contains("\"PointLight\""), "{app}");
}

// A target that does not resolve starts no application.
#[test]
fn add_of_an_unresolvable_target_starts_no_application() {
    let project = Project::empty();
    let out = project.cn(&["add", "NotARealAssetType"]);
    assert!(!out.status.success(), "an unresolvable target should fail");
    assert!(
        stderr(&out).contains("could not resolve"),
        "{}",
        stderr(&out)
    );
    assert_eq!(project.apps(), Vec::<PathBuf>::new());
}

// `cn docs` renders the rustdoc compiled into the binary, so it needs
// neither an application nor the engine's sources, and it only ever prints.
#[test]
fn docs_lists_and_searches_the_topics_without_writing() {
    let project = Project::empty();
    let out = project.cn(&["docs"]);
    expect_ok(&out, "cn docs");
    let list = stdout(&out);
    for row in ["\n  TextLabel ", "\n  SettingKey ", "\n  cli ", "\n  api "] {
        assert!(list.contains(row), "no {row:?} row in:\n{list}");
    }

    let out = project.cn(&["docs", "--search", "collider"]);
    expect_ok(&out, "cn docs --search");
    assert!(stdout(&out).contains("\n  Prop "), "{}", stdout(&out));

    let entries = std::fs::read_dir(project.path()).expect("read the project");
    assert_eq!(entries.count(), 0, "docs wrote into the project");
}

// Export refuses a target that is not the host before it builds anything, so
// this costs no cook.
#[test]
fn export_rejects_a_foreign_platform() {
    let project = Project::with_app(HELLO_APP);
    let foreign = if cfg!(target_os = "windows") {
        "linux"
    } else {
        "windows"
    };
    let out = project.cn(&["export", "--platform", foreign]);
    assert!(!out.status.success(), "a foreign target should fail");
    assert!(
        stderr(&out).contains("cross-platform export is not supported"),
        "{}",
        stderr(&out)
    );
}

// Export builds the application and writes the player beside its data, as a
// bundle and a zip of it. It skips the shader precompile, which
// `the_shipped_file_holds_every_planned_web_program` in concinnity-device covers.
// The project's settings say where it goes, and one that is not a project's to
// set is ignored with a warning.
#[test]
fn export_packages_the_player_beside_the_built_data() {
    let project = Project::with_app(HELLO_APP);
    project.write(
        ".concinnity/settings.json",
        r#"{"export_dir":"packed","port":9000}"#,
    );
    let out = project.cn(&["export", "--no-shaders"]);
    expect_ok(&out, "cn export");
    assert!(stderr(&out).contains("ignored port"), "{}", stderr(&out));
    let dist = project.path().join("packed");
    let (player, data) = if cfg!(target_os = "macos") {
        let contents = dist.join("Hello.app/Contents");
        (
            contents.join("MacOS/Hello"),
            contents.join("Resources/data"),
        )
    } else {
        let bundle = dist.join("Hello");
        let exe = if cfg!(windows) { "Hello.exe" } else { "Hello" };
        (bundle.join(exe), bundle.join("data"))
    };
    assert!(player.is_file(), "no player at {}", player.display());
    assert!(data.is_dir(), "no data at {}", data.display());
    assert!(!data.join("shaders").exists(), "shaders were compiled");
    let zipped = std::fs::read_dir(&dist)
        .expect("read the output directory")
        .filter_map(Result::ok)
        .any(|e| e.path().extension().is_some_and(|x| x == "zip"));
    assert!(zipped, "no zip in {}", dist.display());
}

// A link a project came with must not have an export write or delete where it
// leads. The export stops before it builds, so this costs no cook.
#[cfg(unix)]
#[test]
fn export_refuses_a_folder_linked_out_of_the_project() {
    let outside = Project::empty();
    outside.write("Hello/kept", "");
    let project = Project::with_app(HELLO_APP);
    project.write(".concinnity/settings.json", r#"{"export_dir":"out"}"#);
    std::os::unix::fs::symlink(outside.path(), project.path().join("out")).expect("link");
    let out = project.cn(&["export", "--no-shaders"]);
    assert!(!out.status.success(), "an export left the project");
    assert!(
        stderr(&out).contains("export_dir: out leads out of"),
        "{}",
        stderr(&out)
    );
    assert!(outside.path().join("Hello/kept").is_file());
}

// What a cook or a run writes may be linked out of the folder it is written to.
// Each stops before it builds.
#[cfg(unix)]
#[test]
fn a_cook_an_export_and_a_run_refuse_outputs_linked_out_of_their_folder() {
    let outside = Project::empty();
    outside.write("data/1", "mine");
    outside.write("lock", "mine");
    for (name, target) in [("data", "data"), ("cook-lock.json", "lock")] {
        let project = Project::with_app(HELLO_APP);
        expect_ok(&project.cn(&["cook"]), "cn cook");
        let linked = project.outputs().join(name);
        if linked.is_dir() {
            std::fs::remove_dir_all(&linked).expect("remove");
        } else {
            std::fs::remove_file(&linked).expect("remove");
        }
        std::os::unix::fs::symlink(outside.path().join(target), &linked).expect("link");
        for args in [&["cook"][..], &["export", "--no-shaders"], &["run"]] {
            let out = project.cn(args);
            assert!(!out.status.success(), "{args:?} with a linked {name}");
            let said = stderr(&out);
            assert!(said.contains(&format!("{name} leads out of")), "{said}");
        }
    }
    for kept in ["data/1", "lock"] {
        let text = std::fs::read(outside.path().join(kept)).expect("kept");
        assert_eq!(text, b"mine", "{kept}");
    }
}

// `install-skill claude` installs the skill in any directory, application or not, and
// a second run leaves it as it is.
#[test]
fn install_skill_claude_writes_the_skill_without_an_application() {
    let project = Project::empty();

    let out = project.cn(&["install-skill", "claude"]);
    expect_ok(&out, "cn install-skill claude");
    assert!(stdout(&out).contains("Created"), "{}", stdout(&out));
    let skill = std::fs::read_to_string(project.path().join(".claude/skills/concinnity/SKILL.md"))
        .expect("no skill written");
    assert!(skill.starts_with("---\nname: concinnity\n"), "{skill}");
    assert!(!project.path().join("app.jsonl").exists());

    let out = project.cn(&["install-skill", "claude"]);
    expect_ok(&out, "cn install-skill claude again");
    assert!(stdout(&out).contains("up to date"), "{}", stdout(&out));
}

// `install-skill codex` installs the skill in any directory, application or
// not, and a second run leaves it as it is.
#[test]
fn install_skill_codex_writes_the_skill_without_an_application() {
    let project = Project::empty();

    let out = project.cn(&["install-skill", "codex"]);
    expect_ok(&out, "cn install-skill codex");
    assert!(stdout(&out).contains("Created"), "{}", stdout(&out));
    let skill = std::fs::read_to_string(project.path().join(".agents/skills/concinnity/SKILL.md"))
        .expect("no skill written");
    assert!(skill.starts_with("---\nname: concinnity\n"), "{skill}");
    assert!(skill.contains("`cn install-skill codex`"), "{skill}");
    assert!(!project.path().join(".claude").exists());
    assert!(!project.path().join("app.jsonl").exists());

    let out = project.cn(&["install-skill", "codex"]);
    expect_ok(&out, "cn install-skill codex again");
    assert!(stdout(&out).contains("up to date"), "{}", stdout(&out));
}

// One page goes to stdout, and nothing is written.
#[test]
fn docs_prints_one_topic() {
    let project = Project::empty();
    let out = project.cn(&["docs", "appconfig"]);
    expect_ok(&out, "cn docs appconfig");
    assert!(stdout(&out).contains("\n# AppConfig\n"), "{}", stdout(&out));
    assert!(!project.path().join("docs").exists());

    let out = project.cn(&["docs", "NoSuchPage"]);
    assert!(!out.status.success(), "an unknown topic should fail");
    assert!(stderr(&out).contains("NoSuchPage"), "{}", stderr(&out));
}

// The glTF half of [`skinned_morph_glb`]. Buffer layout, in bytes: POSITION at
// 0, u16 indices at 36 (padded to 44), JOINTS_0 at 44, WEIGHTS_0 at 56, then
// the two morph targets' position deltas at 104 and 140.
const SKINNED_MORPH_GLTF: &str = r#"{
  "asset": {"version": "2.0"},
  "scene": 0,
  "scenes": [{"nodes": [0, 1]}],
  "nodes": [
    {"mesh": 0, "skin": 0},
    {"name": "root", "children": [2], "translation": [0.0, 1.0, 0.0]},
    {"name": "tip", "translation": [0.0, 0.5, 0.0]}
  ],
  "skins": [{"joints": [1, 2]}],
  "meshes": [{
    "extras": {"targetNames": ["wide", "tall"]},
    "primitives": [{
      "attributes": {"POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3},
      "indices": 1,
      "targets": [{"POSITION": 4}, {"POSITION": 5}]
    }]
  }],
  "buffers": [{"byteLength": 176}],
  "bufferViews": [
    {"buffer": 0, "byteOffset": 0, "byteLength": 36},
    {"buffer": 0, "byteOffset": 36, "byteLength": 6},
    {"buffer": 0, "byteOffset": 44, "byteLength": 12},
    {"buffer": 0, "byteOffset": 56, "byteLength": 48},
    {"buffer": 0, "byteOffset": 104, "byteLength": 36},
    {"buffer": 0, "byteOffset": 140, "byteLength": 36}
  ],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
     "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
    {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
    {"bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4"},
    {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4"},
    {"bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC3"},
    {"bufferView": 5, "componentType": 5126, "count": 3, "type": "VEC3"}
  ]
}"#;

// A minimal skinned `.glb`: one triangle bound to a two-joint skeleton ("root"
// with child "tip") and two named morph targets. Assembled here rather than
// checked in as a binary, the way the cook crate builds its own glTF fixtures.
fn skinned_morph_glb(json: &str) -> Vec<u8> {
    fn f32s(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    let mut bin = f32s(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    bin.extend([0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()));
    bin.extend([0u8; 2]);
    bin.extend([0u8; 12]);
    bin.extend(f32s(&[
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    ]));
    bin.extend(f32s(&[0.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.2, 0.0, 0.0]));
    bin.extend(f32s(&[0.0, 0.3, 0.0, 0.0, 0.3, 0.0, 0.0, 0.3, 0.0]));

    let mut json = json.as_bytes().to_vec();
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&u32::saturating_from(total).to_le_bytes());
    out.extend_from_slice(&u32::saturating_from(json.len()).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(&u32::saturating_from(bin.len()).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}

// An application over that mesh, covering both ways an imported SkinnedMesh reaches
// the blob. `body` keeps its morph targets, so the import writes them into its
// args on a miss and not on a hit; `npc` is claimed by a baking CharacterShape,
// whose proportions scale a capsule that rides the args rather than the payload.
const SKINNED_APP: &str = concat!(
    r#"["AppConfig",{"name":"Skinned"}]"#,
    "\n",
    r#"["Material",{"$id":"skin_mat","roughness":0.55,"tint":[0.85,0.62,0.5]}]"#,
    "\n",
    r#"["SkinnedMesh",{"$id":"body","source":"assets/body.glb","material":"skin_mat","position":[0,0,0],"scale":[1,1,1]}]"#,
    "\n",
    r#"["SkinnedMesh",{"$id":"npc","source":"assets/body.glb","material":"skin_mat","position":[2,0,0],"scale":[1,1,1],"capsule":{"half_height":0.9,"radius":0.35}}]"#,
    "\n",
    r#"["CharacterShape",{"$id":"npc_shape","target":"npc","bake":true,"sliders":[{"name":"wide","value":0.5}],"proportions":[{"joint":"root","scale":1.2},{"joint":"tip","length":0.25}]}]"#,
    "\n",
);

// An application whose payloads all come from generators, so it needs no source file:
// the EnvironmentMap convolutions the payload cache exists for, a generated
// texture, and a procedural mesh. `rig` is a build-only asset, so the cooked
// blob is reached through an expansion pass whose output rides on the args the
// cache keys on.
const GENERATED_APP: &str = concat!(
    r#"["AppConfig",{"name":"Generated"}]"#,
    "\n",
    r#"["EnvironmentMap",{"$id":"ibl","generator":"sky","prefilter_face_size":32,"irradiance_face_size":16,"prefilter_samples":32}]"#,
    "\n",
    r#"["Texture",{"$id":"ground_tex","generator":"checker","resolution":64}]"#,
    "\n",
    r#"["Material",{"$id":"ground_mat","albedo":"ground_tex","roughness":0.8}]"#,
    "\n",
    r#"["ProceduralMesh",{"$id":"ball","generator":"sphere","radius":1.0,"segments":16}]"#,
    "\n",
    r#"["Prop",{"$id":"ball_prop","mesh":"ball","material":"ground_mat","position":[0,1,0]}]"#,
    "\n",
    r#"["LightRig",{"$id":"rig","preset":"studio"}]"#,
    "\n",
);

// The line a build's status gives its compile step, which says how many
// payloads the build cache held.
fn compile_step(out: &Output) -> String {
    stderr(out)
        .lines()
        .find(|line| line.contains("Compile"))
        .unwrap_or_default()
        .to_string()
}

// The payload cache has to be transparent: replaying a hit must reproduce the
// bytes the miss produced, or an application cooks differently depending on whether
// the machine happens to hold a cache entry. Driving the binary twice is the
// only way to see this -- the cook crate's in-crate tests disable the payload
// cache outright, so nothing there ever observes a hit.
fn assert_warm_build_reproduces_the_cold_one(project: &Project) {
    let cold = project.cn(&["cook"]);
    expect_ok(&cold, "cold build");
    assert!(
        !compile_step(&cold).contains("cached"),
        "the first build should find an empty cache: {}",
        stderr(&cold)
    );
    let cold_blob = project.blob();

    let warm = project.cn(&["cook"]);
    expect_ok(&warm, "warm build");
    assert!(
        compile_step(&warm).contains("all cached"),
        "the second build should replay every payload: {}",
        stderr(&warm)
    );
    let warm_blob = project.blob();

    assert_eq!(
        cold_blob.len(),
        warm_blob.len(),
        "the replayed blob is a different size"
    );
    assert!(
        cold_blob == warm_blob,
        "the replayed blob differs from the compiled one"
    );
}

#[test]
fn a_warm_build_reproduces_the_cold_build_byte_for_byte() {
    let project = Project::with_app(SKINNED_APP);
    project.write_asset("body.glb", &skinned_morph_glb(SKINNED_MORPH_GLTF));
    assert_warm_build_reproduces_the_cold_one(&project);
}

#[test]
fn a_warm_build_of_generated_payloads_reproduces_the_cold_one() {
    assert_warm_build_reproduces_the_cold_one(&Project::with_app(GENERATED_APP));
}

// An app whose assets name each other by position in every way the cook bakes:
// materials naming textures, a room and a skinned mesh naming those, props. It
// also holds a mesh two shapes bake into, and a File whose path names no kind.
const REFERENCES_APP: [&str; 18] = [
    r#"["AppConfig",{"name":"References"}]"#,
    r#"["Surface",{"$id":"first","look":"wood","resolution":64}]"#,
    r#"["Surface",{"$id":"second","look":"stone","resolution":64}]"#,
    r#"["Texture",{"$id":"brick_tex","generator":"brick","resolution":32}]"#,
    r#"["Material",{"$id":"brick_mat","albedo":"brick_tex"}]"#,
    r#"["Room",{"$id":"room","size":[16,20,3.5],"texture":"brick_tex"}]"#,
    r#"["SkinnedMesh",{"$id":"body","source":"assets/body.glb","material":"brick_mat"}]"#,
    r#"["SkinnedMesh",{"$id":"npc","vertices":[{"pos":[0,0,0]},{"pos":[1,0,0]},{"pos":[0,1,0]}],"indices":[0,1,2],"skeleton":[{"name":"root","parent":-1}],"material":"second"}]"#,
    r#"["BlockType",{"$id":"stone","uv_min":[0,0],"uv_max":[1,1]}]"#,
    r#"["VoxelChunk",{"$id":"chunk","palette":["stone"],"dim":[1,1,1],"blocks":[0],"block_size":1.0}]"#,
    r#"["ProceduralMesh",{"$id":"ball","generator":"sphere","radius":1.0,"segments":16}]"#,
    r#"["Prop",{"$id":"ball_prop","mesh":"ball","material":"second"}]"#,
    r#"["Prop",{"$id":"chunk_prop","mesh":"chunk","material":"brick_mat"}]"#,
    r#"["File",{"$id":"rock","path":"assets/rock","kind":"obj"}]"#,
    r#"["Prop",{"$id":"rock_prop","mesh":"rock","material":"brick_mat"}]"#,
    r#"["SkinnedMesh",{"$id":"hero","source":"assets/body.glb","material":"brick_mat","capsule":{"half_height":0.9,"radius":0.35}}]"#,
    r#"["CharacterShape",{"$id":"tall","target":"hero","bake":true,"proportions":[{"joint":"tip","length":0.25}]}]"#,
    r#"["CharacterShape",{"$id":"broad","target":"hero","bake":true,"proportions":[{"joint":"root","scale":1.2}]}]"#,
];

// The File's contents, with its last corner at `x`.
fn rock_obj(x: f32) -> String {
    format!("v 0 0 0\nv 1 0 0\nv {x} 1 0\nf 1 2 3\n")
}

// Every reference bakes to a position in the world, which adding, removing or
// moving another asset shifts. A cook over a cache from before such an edit has
// to write what a cook with no cache does, and still replay the payloads the
// edit left alone.
#[test]
fn a_cook_after_an_edit_matches_a_clean_one_byte_for_byte() {
    let app = REFERENCES_APP.map(String::from).to_vec();
    let mut removed = app.clone();
    removed.remove(1);
    let mut added = app.clone();
    added.insert(
        1,
        r#"["Texture",{"$id":"extra_tex","generator":"checker","resolution":32}]"#.to_string(),
    );
    let mut reordered = app.clone();
    reordered.swap(1, 3);
    reordered.swap(4, 9);
    let mut edited = app.clone();
    edited[8] = r#"["BlockType",{"$id":"stone","uv_min":[0,0],"uv_max":[0.5,0.5]}]"#.to_string();
    let mut reshaped = app.clone();
    reshaped[17] = reshaped[17].replace("1.2", "1.4");
    assert_ne!(reshaped, app);
    let refiled = app.clone();

    std::thread::scope(|scope| {
        for (edit, after) in [
            ("removed", removed),
            ("added", added),
            ("reordered", reordered),
            ("edited", edited),
            ("reshaped", reshaped),
            ("refiled", refiled),
        ] {
            let before = app.join("\n");
            scope.spawn(move || {
                let project = Project::with_app(&before);
                project.write_asset("body.glb", &skinned_morph_glb(SKINNED_MORPH_GLTF));
                project.write_asset("rock", rock_obj(0.0).as_bytes());
                expect_ok(&project.cn(&["cook"]), "first cook");
                let first = project.blob();

                project.write("app.jsonl", &after.join("\n"));
                if edit == "refiled" {
                    project.write_asset("rock", rock_obj(0.5).as_bytes());
                }
                let second = project.cn(&["cook"]);
                expect_ok(&second, edit);
                assert!(
                    compile_step(&second).contains("cached"),
                    "{edit}: the second cook should replay what the edit left alone: {}",
                    stderr(&second)
                );
                let over_cache = project.blob();
                assert!(first != over_cache, "{edit}: the edit changes the world");

                std::fs::remove_dir_all(project.outputs().join("cache")).expect("drop the cache");
                let clean = project.cn(&["cook"]);
                expect_ok(&clean, edit);
                assert!(!compile_step(&clean).contains("cached"), "{edit}: clean");
                assert!(
                    over_cache == project.blob(),
                    "{edit}: the second cook differs from a clean one"
                );
            });
        }
    });
}

// The second cook replays the import's expansion from the build cache, and has
// to warn about what it leaves out all the same.
#[test]
fn every_build_names_what_a_scene_import_leaves_out() {
    let project = Project::with_app(concat!(
        r#"["AppConfig",{"name":"Imported"}]"#,
        "\n",
        r#"["SceneImport",{"$id":"body","source":"assets/body.glb"}]"#,
        "\n",
    ));
    let json =
        SKINNED_MORPH_GLTF.replacen('{', r#"{"extensionsUsed": ["KHR_materials_clearcoat"],"#, 1);
    project.write_asset("body.glb", &skinned_morph_glb(&json));
    for build in ["cold build", "warm build"] {
        let out = project.cn(&["cook"]);
        expect_ok(&out, build);
        let printed = format!("{}{}", stdout(&out), stderr(&out));
        assert!(
            printed.contains("extension KHR_materials_clearcoat is not imported"),
            "{build}: {printed}"
        );
    }
}
