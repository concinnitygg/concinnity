#[cfg(unix)]
use std::cell::RefCell;
#[cfg(unix)]
use std::collections::BTreeSet;
#[cfg(unix)]
use std::fs;
#[cfg(unix)]
use std::sync::mpsc::channel;

use concinnity_testing::TempTree;

#[cfg(unix)]
use super::agents::BUDGET;
use super::agents::RunFiles;
#[cfg(unix)]
use super::*;
#[cfg(unix)]
use crate::api::agent::claim::Claims;
#[cfg(unix)]
use crate::api::agent::journal::{self, Journal, UndoError};
#[cfg(unix)]
use crate::api::agent::plan::{Plan, Route, Task};
#[cfg(unix)]
use crate::api::agent::provider;
#[cfg(unix)]
use crate::api::agent::run::{FileChange, Fix, Question, State};
#[cfg(unix)]
use crate::api::agent::writes::{Change, Writes};
#[cfg(unix)]
use crate::project::Layout;

// The agent the first agent of a prompt, its coordinator, passes the prompt
// to; the first worker is the next.
#[cfg(unix)]
const PLANNER: u32 = 2;

// What the stand-in asks for, in place of a file to write, to pass the prompt
// to the planner and to be sent the test's plan.
#[cfg(unix)]
const ROUTE: &str = "ROUTE";
#[cfg(unix)]
const PLAN: &str = "PLAN";
// What a fixer asks for in place of a file to write, to hand its fix back,
// when this is in the store: it copies its area's index there first.
#[cfg(unix)]
const HAND_BACK: &str = "HAND_BACK";
// How the coordinator was started, in the store.
#[cfg(unix)]
const COORDINATOR: &str = "coordinator";

#[cfg(unix)]
const APP: &str = "[\"AppConfig\",{\"name\":\"arena\"}]\n";

// What the stand-in agent noted, in the store.
#[cfg(unix)]
const WOKEN: &str = "woken";
#[cfg(unix)]
const PLANNERS: &str = "planners";
#[cfg(unix)]
const TOKENS: &str = "tokens";
#[cfg(unix)]
const KEPT: &str = "kept.json";
#[cfg(unix)]
const ORDER: &str = "order";
#[cfg(unix)]
const COOKING: &str = "cooking";
// The writes the stand-in asks for as the server's tools do, and the answers, in
// the store: a file each.
#[cfg(unix)]
const ASKED: &str = "asked";
// The answer to the test's claim, in the store.
#[cfg(unix)]
const CLAIMED: &str = "claimed";

// A stand-in for Claude Code in every role, which notes each token it is
// given. As the coordinator, which alone is given the tool that passes the
// prompt on, it passes each message to the planner. As the planner, which
// alone is given the tool that plans, it notes how it was started and each
// message, is sent the test's plan, and ends each turn. As a
// worker, it first copies the prompt's kept record, then asks to write
// `line` to its area's index file, then ends
// each turn it is given, reporting `used` tokens, until its input closes.
// With `Pair::Meet`, the workers of the market and
// the lamps each wait, for a while, until both have written; with
// `Pair::Vanish`, the lamps' worker exits once a cook has begun; with
// `Pair::Hold`, each waits, for a while, once it has written. A brief
// that names no area is for a task on the application's file, which it
// adds `line` to. Each notes when it starts and ends.
#[cfg(unix)]
fn agent(project: &Path, store: &Path, line: &str, used: u64, pair: Pair) -> String {
    let result = |used: u64| {
        format!(
            r#"{{"type":"result","subtype":"success","is_error":false,"modelUsage":{{"m":{{"inputTokens":{used},"outputTokens":0}}}}}}"#
        )
    };
    format!(
            r#"#!/bin/sh
for arg in "$@"; do
  [ "$prev" = --mcp-config ] && token=$(grep -o 'Bearer [0-9a-f]*' "$arg")
  [ "$prev" = --settings ] && may=$(cat "$arg")
  prev="$arg"
done
echo "$token" >> '{tokens}'
cd '{project}'
let_write() {{
  printf '%s\n%s\n%s' "${{token#Bearer }}" "$1" "$2" > "{asked}/$$.part"
  mv "{asked}/$$.part" "{asked}/$$.ask"
  while [ ! -f "{asked}/$$.answer" ]; do sleep 0.02; done
  rm "{asked}/$$.answer"
}}
case "$may" in
*__to_planner*)
  echo "$*" >> '{coordinator_args}'
  while read message; do
    let_write {route}
    echo '{coordinator}'
  done
  exit 0;;
*__plan*)
  echo "$*" >> '{planners}'
  while read message; do
    echo "$message" >> '{woken}'
    let_write {plan}
    echo '{coordinator}'
  done
  exit 0;;
esac
cp '{history}' '{kept}' 2>/dev/null
read brief
case "$brief" in
*'`assets/areas/stalls/`'*) area=stalls;;
*'`assets/areas/market/`'*) area=market;;
*'`assets/areas/lamps/`'*) area=lamps;;
*) area=app;;
esac
echo "start $area" >> '{order}'
line=$(printf '%s' '{line}' | sed "s/AREA/$area/")
if [ $area = app ]; then
  let_write app.jsonl "$line"
else
  let_write assets/areas/$area/$area.jsonl "$line"
fi
case "$may" in *__hand_back*)
  if [ -f '{hand_back_asked}' ]; then
    cp assets/areas/$area/$area.jsonl '{hand_back_asked}'
    let_write {hand_back}
  fi;;
esac
{meet}
echo "end $area" >> '{order}'
echo '{worker}'
while read more; do echo '{worker}'; done
"#,
            order = store.join(ORDER).display(),
            project = project.display(),
            asked = store.join(ASKED).display(),
            meet = match pair {
                Pair::Apart => String::new(),
                Pair::Meet => "if [ $area != stalls ]; then\n  n=0\n  while [ $n -lt 200 ] && ! { [ -s assets/areas/market/market.jsonl ] && [ -s assets/areas/lamps/lamps.jsonl ]; }; do sleep 0.05; n=$((n+1)); done\nfi".to_string(),
                Pair::Hold => "if [ $area != stalls ]; then\n  n=0\n  while [ $n -lt 200 ]; do sleep 0.05; n=$((n+1)); done\nfi".to_string(),
                Pair::Vanish => format!(
                    "if [ $area = lamps ]; then\n  n=0\n  while [ $n -lt 200 ] && [ ! -f '{cooking}' ]; do sleep 0.05; n=$((n+1)); done\n  exit 0\nfi",
                    cooking = store.join(COOKING).display()
                ),
            },
            coordinator = result(1_000),
            worker = result(used),
            route = ROUTE,
            plan = PLAN,
            hand_back = HAND_BACK,
            hand_back_asked = store.join(HAND_BACK).display(),
            coordinator_args = store.join(COORDINATOR).display(),
            tokens = store.join(TOKENS).display(),
            planners = store.join(PLANNERS).display(),
            woken = store.join(WOKEN).display(),
            history = store.join("history/runs.json").display(),
            kept = store.join(KEPT).display(),
        )
}

// A stand-in for Codex's app server in every role, which notes each
// thread it starts and each turn. It answers the handshake, starts a
// thread, and ends each turn it is given, reporting tokens. Its
// instructions name its role: the coordinator passes the prompt to the
// planner, the planner is sent the test's plan, and a worker says what it
// built first.
#[cfg(unix)]
fn codex(store: &Path) -> String {
    format!(
        r#"#!/bin/sh
let_write() {{
  printf '%s\n%s\n%s' "${{token#Bearer }}" "$1" "$2" > "{asked}/$$.part"
  mv "{asked}/$$.part" "{asked}/$$.ask"
  while [ ! -f "{asked}/$$.answer" ]; do sleep 0.02; done
  rm "{asked}/$$.answer"
}}
role=worker
while IFS= read -r line; do
  case "$line" in
  *'"method":"initialize"'*) echo '{{"id":1,"result":{{}}}}';;
  *'"method":"config/read"'*) echo '{{"id":2,"result":{{"config":{{"mcp_servers":{{"mine":{{}}}}}}}}}}';;
  *'"method":"thread/start"'*)
    printf '%s
' "$line" >> '{threads}'
    token=$(printf '%s' "$line" | grep -o 'Bearer [0-9a-f]*')
    case "$line" in *COORDINATOR*) role=coordinator;; *PLANNER*) role=planner;; esac
    echo '{{"id":3,"result":{{"thread":{{"id":"th1"}},"model":"gpt-6.2-sol"}}}}';;
  *'"method":"turn/start"'*)
    id=$(printf '%s' "$line" | sed 's/^{{"id":\([0-9]*\),.*//')
    echo "{{"id":$id,"result":{{}}}}"
    echo "{{"method":"turn/started","params":{{"turn":{{"id":"tu$id"}}}}}}"
    echo "turn $role" >> '{order}'
    echo '{{"method":"thread/tokenUsage/updated","params":{{"tokenUsage":{{"total":{{"inputTokens":1000,"cachedInputTokens":0,"outputTokens":100}}}}}}}}'
    [ $role = coordinator ] && let_write {route}
    [ $role = planner ] && let_write {plan}
    [ $role = worker ] && let_write {index} '["PointLight",{{"$id":"market.lamp"}}]'
    [ $role = worker ] && echo '{{"method":"item/completed","params":{{"item":{{"type":"agentMessage","text":"Built it."}}}}}}'
    echo '{{"method":"turn/completed","params":{{"turn":{{"status":"completed"}}}}}}';;
  esac
done
"#,
        index = MARKET,
        threads = store.join(THREADS).display(),
        order = store.join(ORDER).display(),
        asked = store.join(ASKED).display(),
        route = ROUTE,
        plan = PLAN,
    )
}

#[cfg(unix)]
const THREADS: &str = "threads";

// The market's index file.
#[cfg(unix)]
const MARKET: &str = "assets/areas/market/market.jsonl";

// How the stand-in workers of the market and the lamps run beside each
// other.
#[cfg(unix)]
#[derive(Clone, Copy)]
enum Pair {
    Apart,
    Meet,
    Vanish,
    // Each waits, for a while, once it has written: until it is stopped.
    Hold,
}

// Make each write the stand-in agents ask for in `asked`, to a file of the
// project in `folder`, as a run's tools do, while the prompt whose agents `passes` admits is `live`.
#[cfg(unix)]
fn answer_writes(
    asked: &Path,
    folder: &Path,
    passes: &Mutex<Passes>,
    events: &Sender<RunEvent>,
    live: &std::sync::Weak<()>,
    route: &Route,
    mut leads: Vec<(Vec<Plan>, Vec<RunEvent>)>,
) {
    while live.strong_count() > 0 {
        for entry in fs::read_dir(asked).into_iter().flatten().flatten() {
            let ask = entry.path();
            if ask.extension().is_none_or(|end| end != "ask") {
                continue;
            }
            let text = fs::read_to_string(&ask).unwrap();
            let mut parts = text.splitn(3, '\n');
            let mut part = || parts.next().unwrap();
            let (token, file, line) = (part(), part(), part());
            let pass = passes.lock().unwrap().admits(token);
            let allowed = pass.and_then(|pass| match file {
                ROUTE => {
                    let (reply, answer) = channel();
                    let (agent, route) = (pass.agent, route.clone());
                    events
                        .send(RunEvent::Route {
                            agent,
                            route,
                            reply,
                        })
                        .ok()?;
                    answer
                        .recv_timeout(Duration::from_secs(10))
                        .ok()?
                        .ok()
                        .map(drop)
                }
                // Each planner is sent the test's next plan, and then what
                // the test tells the prompt after it.
                PLAN => {
                    let (plans, first) = leads.pop()?;
                    for plan in plans {
                        let (reply, answer) = channel();
                        let agent = pass.agent;
                        events.send(RunEvent::Plan { agent, plan, reply }).ok()?;
                        drop(answer.recv_timeout(Duration::from_secs(10)));
                    }
                    for event in first {
                        events.send(event).ok()?;
                    }
                    Some(())
                }
                HAND_BACK => {
                    let why = Told::HandedBack("it needs a new part".into());
                    events.send(RunEvent::Told(pass.agent, why)).ok()
                }
                _ => {
                    let (reply, answer) = channel();
                    let (agent, full) = (pass.agent, folder.join(file));
                    // It reads the file first. It adds to the application's,
                    // and writes any other whole.
                    let had = fs::read_to_string(&full).ok()?;
                    let hash = journal::hash_of(had.as_bytes());
                    let path = file.to_string();
                    events.send(RunEvent::Saw { agent, path, hash }).ok()?;
                    let had = if file == "app.jsonl" { &had } else { "" };
                    let change = Change::Whole(format!("{had}{line}\n"));
                    events
                        .send(RunEvent::Write {
                            agent,
                            full,
                            change,
                            reply,
                        })
                        .ok()?;
                    answer
                        .recv_timeout(Duration::from_secs(10))
                        .ok()?
                        .ok()
                        .map(drop)
                }
            });
            fs::remove_file(&ask).unwrap();
            let said = if allowed.is_some() {
                "allowed"
            } else {
                "refused"
            };
            let part = ask.with_extension("said");
            fs::write(&part, said).unwrap();
            fs::rename(part, ask.with_extension("answer")).unwrap();
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

// A claim a test asks for, once the first holds of the store and the
// project, for the agent of that number.
#[cfg(unix)]
type Claimer = (fn(&Path, &Path) -> bool, u32, Ask);

#[cfg(unix)]
struct Fixture {
    project: TempTree,
    store: TempTree,
    folder: PathBuf,
    token_limit: Option<u64>,
    workers: usize,
    passes: Arc<Mutex<Passes>>,
    cook: Cook,
    // When the user stops the prompt: once this holds of the store.
    stop_when: Option<fn(&Path) -> bool>,
    // A claim the test asks for.
    claim: Option<Claimer>,
    // The provider whose protocol the stand-in speaks.
    provider: &'static str,
    // The file of the application the prompt is about.
    app: Option<String>,
    // Whether the prompt asks for a new application, and the title its plan
    // gives that.
    new: bool,
    title: Option<String>,
    // Whether the plan asks for a polish task.
    polish: bool,
    // What the first task's worker asks as it starts, answered once the second
    // task is over and what was ready then has started.
    asks: Option<Question>,
    // What the coordinator does with the prompt.
    route: Route,
    // The areas of the second planner's plan, a task each: ones the first
    // plan made.
    again: &'static [&'static str],
    // Each view of the prompt as it was published.
    seen: RefCell<Vec<RunView>>,
}

#[cfg(unix)]
impl Fixture {
    // A project whose stand-in worker writes `line`, with `AREA` for its
    // area's name, and uses a thousand tokens.
    fn new(line: &str) -> Self {
        Self::spending(line, 1_000)
    }

    // As `new`, with a worker that uses `used` tokens.
    fn spending(line: &str, used: u64) -> Self {
        Self::with(line, used, Pair::Apart)
    }

    // As `new`, running two tasks at once, whose cook fails on the
    // market's ids while the market's index holds anything.
    fn failing_market(line: &str, pair: Pair) -> Self {
        let fixture = Self::with(line, 1_000, pair);
        let index = fixture.folder.join("assets/areas/market/market.jsonl");
        Self {
            workers: 2,
            cook: Arc::new(move |_, _| {
                let text = fs::read_to_string(&index).unwrap_or_default();
                if text.is_empty() {
                    Ok(())
                } else {
                    Err(CookFailed::Broken("unknown id market.lamp".into()))
                }
            }),
            ..fixture
        }
    }

    // As `new`, running two tasks at once, whose workers for the market
    // and the lamps wait for each other.
    fn meeting(line: &str) -> Self {
        Self {
            workers: 2,
            ..Self::with(line, 1_000, Pair::Meet)
        }
    }

    // As `new`, running two tasks at once, whose first cook notes that
    // it began, waits for the lamps' worker to exit, and fails on an id
    // in the lamps' area; every later cook passes.
    fn vanishing(line: &str) -> Self {
        let fixture = Self::with(line, 1_000, Pair::Vanish);
        let (passes, cooking) = (Arc::clone(&fixture.passes), fixture.store.join(COOKING));
        let cooks = std::sync::atomic::AtomicU32::new(0);
        Self {
            workers: 2,
            cook: Arc::new(move |_, _| {
                if cooks.fetch_add(1, Ordering::Relaxed) > 0 {
                    return Ok(());
                }
                fs::write(&cooking, "").unwrap();
                // The market's token is the only one left once the lamps'
                // worker has gone.
                for _ in 0..400 {
                    if passes.lock().unwrap().len() == 1 {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(CookFailed::Broken("unknown id lamps.lamp".into()))
            }),
            ..fixture
        }
    }

    fn with(line: &str, used: u64, pair: Pair) -> Self {
        use std::os::unix::fs::PermissionsExt;
        let project = TempTree::new();
        project.write("app.jsonl", APP);
        project.write("assets/notes.txt", "");
        let store = TempTree::new();
        // Where its agents work.
        let folder = project.path().canonicalize().unwrap();
        store.write(
            "work/agent.sh",
            agent(&folder, store.path(), line, used, pair),
        );
        let program = store.join("work/agent.sh");
        fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
        Self {
            project,
            store,
            folder,
            token_limit: Some(100_000),
            workers: 1,
            passes: Arc::default(),
            cook: Arc::new(|_, _| Ok(())),
            stop_when: None,
            claim: None,
            provider: "claude",
            app: None,
            new: false,
            title: None,
            polish: false,
            asks: None,
            route: Route::Planner(None),
            again: &[],
            seen: RefCell::default(),
        }
    }

    // As `new`, with a stand-in for Codex's app server in both roles,
    // whose worker writes the market's index.
    fn codex() -> Self {
        use std::os::unix::fs::PermissionsExt;
        let fixture = Self::new("");
        fixture
            .store
            .write("work/agent.sh", codex(fixture.store.path()));
        let program = fixture.store.join("work/agent.sh");
        fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
        Self {
            provider: "codex",
            ..fixture
        }
    }

    // What the stand-in noted in `file`, or nothing.
    fn noted(&self, file: &str) -> String {
        fs::read_to_string(self.store.join(file)).unwrap_or_default()
    }

    // Run a prompt whose planner plans `tasks`, each a new area.
    fn run(&self, tasks: &[&str]) -> RunView {
        self.run_after(tasks, Vec::new())
    }

    // As `run`, with each task waiting for the tasks `after` names.
    fn run_waiting(&self, tasks: &[(&str, &[usize])]) -> RunView {
        self.run_plan(tasks, Vec::new())
    }

    // As `run`, with `first` told to the prompt after the plan.
    fn run_after(&self, tasks: &[&str], first: Vec<RunEvent>) -> RunView {
        let tasks: Vec<(&str, &[usize])> = tasks.iter().map(|t| (*t, &[][..])).collect();
        self.run_plan(&tasks, first)
    }

    fn run_plan(&self, tasks: &[(&str, &[usize])], first: Vec<RunEvent>) -> RunView {
        let claims = Arc::new(Claims::default());
        let folder = self.folder.clone();
        let layout = Layout::of(&folder).unwrap();
        let scope = Scope::of(layout.clone());
        let (sender, events) = channel();
        let grant: Grant = {
            let (asks, sender) = (self.asks.clone(), sender.clone());
            let claims = Arc::clone(&claims);
            Box::new(
                move |task: &str,
                      app: Option<&str>,
                      ask: &Ask,
                      scope: &Scope,
                      writes: &mut Writes| {
                    if let Some(question) = asks.clone().filter(|_| task == "1.1") {
                        let asked = Told::Asked(question);
                        drop(sender.send(RunEvent::Told(PLANNER + 1, asked)));
                    }
                    claims.grant(app, task, ask, scope, writes)
                },
            )
        };
        let context = Context {
            program: self.store.join("work/agent.sh"),
            provider: provider::provider(self.provider).unwrap(),
            app: self.app.clone(),
            make: self.new.then(|| -> Make {
                Box::new(move |title, writes, prompt| {
                    area::start_new(&folder, title, &[], writes, prompt)
                })
            }),
            started: None,
            scope,
            tools_url: "http://127.0.0.1:1/agent".into(),
            passes: Arc::clone(&self.passes),
            token_limit: self.token_limit,
            choice: at_effort("high"),
            coordinator_choice: at_effort("low"),
            workers: self.workers,
            undo_keep_days: 0,
            coordinator_system: Box::new(|_| "COORDINATOR".to_string()),
            planner_system: Box::new(|_| "PLANNER".to_string()),
            worker_system: Box::new(|_| "WORKER".to_string()),
            writes: Writes::new(self.journal(), "1", &self.folder),
            generated: Generated::of(&self.folder),
            history: History::at(self.store.join("history")),
            files: self.store.join("work/run"),
            cook: Arc::clone(&self.cook),
            grant,
            release: {
                let sender = sender.clone();
                Box::new(move |task: &str| {
                    claims.release(task);
                    if task == "1.2" {
                        let text = "Yes".to_string();
                        drop(sender.send(RunEvent::Answer { to: None, text }));
                    }
                })
            },
            pages: |_| String::new(),
            stopping: Arc::default(),
        };
        let again: Vec<(&str, &[usize])> = self.again.iter().map(|t| (*t, &[][..])).collect();
        let planned = |tasks: &[(&str, &[usize])], there: bool| Plan {
            tasks: tasks
                .iter()
                .map(|(area, after)| {
                    // An area the project has already is claimed as it
                    // is, and any other is made.
                    // `app` stands for a task that edits the
                    // application's file.
                    let had = there || area::exists(&layout, area);
                    let (new_areas, areas, files) = if *area == "app" {
                        (Vec::new(), Vec::new(), vec!["app.jsonl".to_string()])
                    } else if had {
                        (Vec::new(), vec![area.to_string()], Vec::new())
                    } else {
                        (vec![area.to_string()], Vec::new(), Vec::new())
                    };
                    Task {
                        title: area.to_string(),
                        brief: format!("build the {area}"),
                        new_areas,
                        areas,
                        files,
                        after: after.to_vec(),
                        ..Task::default()
                    }
                })
                .collect(),
            title: self.title.clone(),
            answer: None,
            polish: self.polish,
            ..Plan::default()
        };
        let plan = planned(tasks, false);
        // Sent back once, for want of a title.
        let plans = if self.new && self.title.is_none() {
            vec![plan.clone(), plan]
        } else {
            vec![plan]
        };
        if let Some(when) = self.stop_when {
            let (sender, folder) = (sender.clone(), self.store.path().to_path_buf());
            std::thread::spawn(move || {
                for _ in 0..400 {
                    if when(&folder) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                drop(sender.send(RunEvent::Stop));
            });
        }
        if let Some((when, agent, ask)) = self.claim.clone() {
            let sender = sender.clone();
            let (store, folder) = (self.store.path().to_path_buf(), self.folder.clone());
            std::thread::spawn(move || {
                for _ in 0..400 {
                    if when(&store, &folder) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                let (reply, answer) = channel();
                drop(sender.send(RunEvent::Claim { agent, ask, reply }));
                let answered = answer.recv_timeout(Duration::from_secs(10));
                drop(fs::write(store.join(CLAIMED), format!("{answered:?}")));
            });
        }
        let prompt = Prompt::new("1".into(), String::new(), "a market".into(), 1).for_new(self.new);
        let asked = self.store.join(ASKED);
        fs::create_dir_all(&asked).unwrap();
        let running = Arc::new(());
        let (passes, live) = (Arc::clone(&self.passes), Arc::downgrade(&running));
        let events_in = sender.clone();
        let mut leads = vec![(plans, first)];
        if !again.is_empty() {
            leads.insert(0, (vec![planned(&again, true)], Vec::new()));
        }
        let (route, folder) = (self.route.clone(), self.folder.clone());
        std::thread::spawn(move || {
            answer_writes(&asked, &folder, &passes, &events_in, &live, &route, leads);
        });
        let view = drive(prompt, context, &events, &sender, &|view| {
            self.seen.borrow_mut().push(view.clone());
        });
        drop(running);
        view
    }

    fn journal(&self) -> Journal {
        Journal::at(self.store.join("journal"))
    }

    // Undo the prompt: what the project then has in it.
    fn undo(&self) -> Result<Vec<String>, UndoError> {
        self.journal().undo("1", &self.folder)
    }

    // What the project's file at `path` holds.
    fn text(&self, path: &str) -> String {
        fs::read_to_string(self.folder.join(path)).unwrap()
    }

    // Whether the project is as it began.
    fn untouched(&self) -> bool {
        fs::read_to_string(self.folder.join("app.jsonl")).unwrap() == APP
            && !self.folder.join("assets/areas").exists()
    }
}

#[cfg(unix)]
fn paths(files: &[FileChange]) -> Vec<String> {
    files.iter().map(|file| file.path.clone()).collect()
}

#[cfg(unix)]
fn states(view: &RunView) -> Vec<State> {
    view.tasks.iter().map(|t| t.state).collect()
}

#[cfg(unix)]
#[test]
fn a_prompt_in_a_new_project_starts_its_application_and_undoes_it() {
    let fixture = Fixture {
        workers: 2,
        ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
    };
    fs::remove_file(fixture.folder.join("app.jsonl")).unwrap();
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    let app = area::application(&fixture.folder, None).unwrap().path;
    let file = app.file_name().unwrap().to_str().unwrap();
    let text = fs::read_to_string(&app).unwrap();
    assert!(text.starts_with("[\"AppConfig\""), "{text}");
    for area in ["market", "lamps"] {
        assert!(
            text.contains(&format!("assets/areas/{area}/{area}.jsonl")),
            "{text}"
        );
    }
    let added = view.files.iter().find(|f| f.path == file).unwrap();
    assert_eq!(added.change, crate::api::agent::run::Change::Added);
    fixture.undo().unwrap();
    assert!(!app.exists() && !fixture.folder.join("assets/areas").exists());
}

#[cfg(unix)]
#[test]
fn a_new_area_joins_the_application_the_prompt_is_about_and_stays_when_it_fails() {
    const BENCH: &str = "[\"AppConfig\",{\"name\":\"bench\"}]\n";
    let about = |line: &str| {
        let fixture = Fixture {
            app: Some("bench.jsonl".into()),
            ..Fixture::new(line)
        };
        fixture.project.write("bench.jsonl", BENCH);
        fixture
    };
    let fixture = about(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert_eq!(
        paths(&view.files),
        ["assets/areas/market/market.jsonl", "bench.jsonl"]
    );
    // The application's own file is not one an agent made.
    let made = |fixture: &Fixture| Generated::of(fixture.project.path()).files().unwrap();
    let listed: Vec<_> = made(&fixture)
        .into_iter()
        .map(|(path, made)| (path, made.app))
        .collect();
    let market = "assets/areas/market/market.jsonl".to_string();
    assert_eq!(listed, [(market, Some("bench.jsonl".to_string()))]);
    let bench = fs::read_to_string(fixture.folder.join("bench.jsonl")).unwrap();
    assert_eq!(
        bench,
        format!("{BENCH}[\"Include\",{{\"path\":\"assets/areas/market/market.jsonl\"}}]\n")
    );
    assert_eq!(
        fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap(),
        APP
    );
    let fixture = about(r#"["NotARealAssetType",{}]"#);
    let view = fixture.run(&["market"]);
    assert_eq!(states(&view), [State::Failed]);
    assert_eq!(fixture.text("bench.jsonl"), bench);
    assert_eq!(fixture.text(MARKET), "[\"NotARealAssetType\",{}]\n");
    assert_eq!(paths(&view.files), [MARKET, "bench.jsonl"]);
    assert!(view.undoable && made(&fixture).contains_key(MARKET));
    fixture.undo().unwrap();
    assert!(fixture.untouched());
    assert_eq!(fixture.text("bench.jsonl"), BENCH);
}

#[cfg(unix)]
#[test]
fn an_application_started_for_a_prompt_goes_when_the_prompt_keeps_nothing() {
    let started = |line: &str| Fixture {
        new: true,
        title: Some("Night Market".into()),
        ..Fixture::new(line)
    };
    // Its tokens run out before its first task.
    let fixture = Fixture {
        token_limit: Some(11_500),
        ..started("")
    };
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Failed);
    assert_eq!(view.app.as_deref(), Some("night-market.jsonl"));
    assert!(!view.undoable);
    assert!(!fixture.folder.join("night-market.jsonl").exists());
    assert!(fixture.folder.join("app.jsonl").exists());
    let fixture = started(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert!(view.undoable);
    let app = fs::read_to_string(fixture.folder.join("night-market.jsonl")).unwrap();
    let lines: Vec<&str> = app.lines().collect();
    assert_eq!(
        lines,
        [
            r#"["AppConfig",{"name":"Night Market"}]"#,
            r#"["Include",{"path":"assets/areas/market/market.jsonl"}]"#
        ]
    );
    // It had no file until its plan was in.
    let seen = fixture.seen.borrow();
    assert!(seen[0].new && seen[0].app.is_none(), "{:?}", seen[0]);
    // The project's other application is as it was.
    let other = fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap();
    assert_eq!(other, APP);
}

#[cfg(unix)]
#[test]
fn a_new_application_with_no_title_is_named_from_the_request() {
    let fixture = Fixture {
        new: true,
        ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
    };
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert_eq!(view.app.as_deref(), Some("a-market.jsonl"));
}

// What the user turned down, or only asked about, makes no application.
#[cfg(unix)]
#[test]
fn a_prompt_for_a_new_application_that_plans_no_task_makes_no_file() {
    let fixture = Fixture {
        new: true,
        ..Fixture::new("")
    };
    let view = fixture.run(&[]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert!(view.new && view.app.is_none() && view.new_app.is_none());
    assert_eq!(fs::read_dir(&fixture.folder).unwrap().count(), 2);
}

#[cfg(unix)]
#[test]
fn a_planner_that_plans_nothing_fails_the_prompt_with_what_it_said() {
    let fixture = Fixture::new(r#"["NotARealAssetType",{}]"#);
    let program = fixture.store.join("work/agent.sh");
    let said = r#"{"type":"assistant","message":{"content":[{"type":"text","text":"Pick a style first."}]}}"#;
    let script = fs::read_to_string(&program).unwrap().replacen(
        "    echo \"$message\" >> ",
        &format!("    echo '{said}'\n    echo \"$message\" >> "),
        1,
    );
    fs::write(&program, script).unwrap();
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Failed);
    assert_eq!(view.error.as_deref(), Some("Pick a style first."));
}

#[cfg(unix)]
#[test]
fn a_prompt_runs_its_planned_tasks_in_turn_and_undoes_as_one() {
    let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    let tasks: Vec<(String, State)> = view.tasks.iter().map(|t| (t.id.clone(), t.state)).collect();
    assert_eq!(
        tasks,
        [
            ("1.1".to_string(), State::Done),
            ("1.2".to_string(), State::Done)
        ]
    );
    assert_eq!(
        paths(&view.tasks[1].files),
        ["app.jsonl", "assets/areas/lamps/lamps.jsonl"]
    );
    assert_eq!(
        paths(&view.files),
        [MARKET, "app.jsonl", "assets/areas/lamps/lamps.jsonl"]
    );
    assert!(view.undoable);
    // One planner, which planned and was never woken.
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 1);
    assert_eq!(fixture.noted(WOKEN).lines().count(), 1);
    fixture.undo().unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn a_plan_that_asks_for_it_ends_with_a_polish_task_holding_the_others_areas() {
    let fixture = Fixture {
        polish: true,
        ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
    };
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert_eq!(states(&view), [State::Done; 3]);
    let polish = &view.tasks[2];
    assert_eq!(
        (polish.id.as_str(), polish.title.as_str()),
        ("1.3", "Polish")
    );
    assert!(polish.polish);
    let held: Vec<&str> = polish.claim.areas.iter().map(String::as_str).collect();
    assert_eq!(held, ["assets/areas/lamps", "assets/areas/market"]);
    // It ran once the others had ended, and wrote where they had.
    assert_eq!(
        fixture.noted(ORDER).lines().collect::<Vec<_>>()[4..],
        ["start market", "end market"]
    );
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 1);
    fixture.undo().unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn a_file_changed_between_two_tasks_that_wrote_it_is_not_undone() {
    let fixture = Fixture {
        polish: true,
        ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
    };
    // Each worker that starts once the market is written adds a line to
    // it, as the user saving it would, which the polish task writes over.
    let program = fixture.store.join("work/agent.sh");
    let mine = r#"["PointLight",{"$id":"market.mine"}]"#;
    let script = fs::read_to_string(&program).unwrap().replacen(
            "read brief\n",
            &format!(
                "read brief\n[ -s assets/areas/market/market.jsonl ] && echo '{mine}' >> assets/areas/market/market.jsonl\n"
            ),
            1,
        );
    fs::write(&program, script).unwrap();
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert_eq!(states(&view), [State::Done; 3]);
    let refused = Err(UndoError::Changed(vec![MARKET.to_string()]));
    assert_eq!(fixture.undo(), refused);
}

#[cfg(unix)]
#[test]
fn a_polish_task_that_fails_or_runs_out_of_tokens_leaves_the_prompt_done() {
    // Its cook fails, and each cook after it.
    let cooks = std::sync::atomic::AtomicU32::new(0);
    let fixture = Fixture {
        polish: true,
        cook: Arc::new(move |_, _| {
            if cooks.fetch_add(1, Ordering::Relaxed) < 2 {
                Ok(())
            } else {
                Err(CookFailed::Broken("the polish broke it".into()))
            }
        }),
        ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
    };
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert_eq!(states(&view), [State::Done, State::Done, State::Failed]);
    let why = view.tasks[2].error.as_deref().unwrap_or_default();
    assert!(why.contains("the polish broke it"), "{why}");
    assert_eq!(view.elsewhere, ["The cook failed: the polish broke it"]);
    assert_eq!(view.elsewhere_count, 1);
    assert!(
        view.summary
            .is_some_and(|summary| !summary.contains("Polish"))
    );
    // No planner planned around it.
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 1);

    // Too few tokens are left to start one: the prompt is done without it.
    let fixture = Fixture {
        polish: true,
        token_limit: Some(12_000),
        ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
    };
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert_eq!(states(&view), [State::Done]);

    // The limit is reached while it runs: it alone ends.
    let fixture = Fixture {
        polish: true,
        token_limit: Some(23_500),
        ..Fixture::spending(r#"["PointLight",{"$id":"AREA.lamp"}]"#, 11_000)
    };
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert_eq!(states(&view), [State::Done, State::Failed]);
    assert_eq!(view.tasks[1].error.as_deref(), Some(BUDGET));
    assert_eq!(view.elsewhere_count, 0);
}

#[cfg(unix)]
#[test]
fn what_a_polish_task_broke_shows_on_the_prompt_that_is_done() {
    // It fails its check, or the token limit ends it.
    for (used, limit) in [(1_000, 100_000), (11_000, 23_500)] {
        let fixture = Fixture {
            polish: true,
            token_limit: Some(limit),
            ..Fixture::spending(r#"["PointLight",{"$id":"AREA.lamp"}]"#, used)
        };
        // The second worker, which is the polish task's, writes this instead.
        let program = fixture.store.join("work/agent.sh");
        let broken = format!(
            "[ \"$(grep -c start '{}')\" = 2 ] && line='[\"NotARealAssetType\",{{}}]'\nif [ $area = app ]; then",
            fixture.store.join(ORDER).display()
        );
        let script = fs::read_to_string(&program).unwrap();
        let script = script.replacen("if [ $area = app ]; then", &broken, 1);
        fs::write(&program, script).unwrap();
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        assert_eq!(states(&view), [State::Done, State::Failed]);
        assert!(fixture.text(MARKET).contains("NotARealAssetType"));
        assert_eq!(view.elsewhere_count, 1, "{:?}", view.elsewhere);
        assert!(
            view.elsewhere[0].starts_with(MARKET),
            "{:?}",
            view.elsewhere
        );
    }
}

// A cook that fails while the market is as the polish task left it: once its
// worker, the second, has run.
#[cfg(unix)]
fn polish_breaks_the_cook(fixture: Fixture, then: &str) -> Fixture {
    let program = fixture.store.join("work/agent.sh");
    let order = fixture.store.join(ORDER);
    let second = format!("[ \"$(grep -c start '{}')\" = 2 ]", order.display());
    let script = fs::read_to_string(&program).unwrap();
    let script = script.replacen(
        "if [ $area = app ]; then",
        &format!("{second} && line='[\"PointLight\",{{\"$id\":\"market.bad\"}}]'\nif [ $area = app ]; then"),
        1,
    );
    let script = script.replacen(
        "case \"$may\" in *__hand_back*)",
        &format!("{second} && {then}\ncase \"$may\" in *__hand_back*)"),
        1,
    );
    fs::write(&program, script).unwrap();
    let market = fixture.folder.join(MARKET);
    Fixture {
        polish: true,
        cook: Arc::new(move |_, _| {
            let text = fs::read_to_string(&market).unwrap_or_default();
            if text.contains("market.bad") {
                Err(CookFailed::Broken("market.bad does not cook".into()))
            } else {
                Ok(())
            }
        }),
        ..fixture
    }
}

// Neither its worker that dies nor the token limit lets the polish task's own
// check run.
#[cfg(unix)]
#[test]
fn a_polish_task_cut_off_before_its_check_shows_what_the_cook_says() {
    let line = r#"["PointLight",{"$id":"AREA.lamp"}]"#;
    let limited = Fixture {
        token_limit: Some(23_500),
        ..Fixture::spending(line, 11_000)
    };
    for fixture in [
        polish_breaks_the_cook(Fixture::new(line), "exit 1"),
        polish_breaks_the_cook(limited, ":"),
    ] {
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        assert_eq!(states(&view), [State::Done, State::Failed]);
        assert_eq!(
            view.elsewhere,
            ["The cook failed: market.bad does not cook"]
        );
        assert_eq!(fixture.noted(PLANNERS).lines().count(), 1);
        // It was not shown as over before it was looked at.
        let seen = fixture.seen.borrow();
        let mut over = seen.iter().filter(|view| view.state.is_over());
        assert!(over.all(|view| view.elsewhere_count == 1));
    }
}

// Stopped while the project is looked at last: the cook ends, and nothing is
// said of the project. Until then the prompt is kept as one not ended.
#[cfg(unix)]
#[test]
fn a_stop_ends_the_last_look_at_the_project() {
    let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let fixture = polish_breaks_the_cook(fixture, "exit 1");
    let (cook, store) = (
        Arc::clone(&fixture.cook),
        fixture.store.path().to_path_buf(),
    );
    let fixture = Fixture {
        cook: Arc::new(move |root, stop| {
            let cooked = cook(root, stop);
            if cooked.is_err() {
                let kept = History::at(store.join("history")).unended();
                fs::write(store.join(COOKING), kept.len().to_string()).unwrap();
                while !stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            cooked
        }),
        stop_when: Some(|store| store.join(COOKING).exists()),
        ..fixture
    };
    let view = fixture.run(&["market"]);
    assert_eq!(fixture.noted(COOKING), "1");
    assert_eq!(view.state, State::Done, "its tasks were done");
    assert_eq!((view.elsewhere_count, view.elsewhere.len()), (0, 0));
    assert!(fixture.text(MARKET).contains("market.bad"));
}

// The first task's check finds a problem from before the prompt. The polish then
// writes, and is stopped: what that check found is not said of what it left.
#[cfg(unix)]
#[test]
fn a_stopped_polish_shows_nothing_an_earlier_check_found() {
    let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let old = "[\"Include\",{\"path\":\"assets/old.jsonl\"}]\n";
    fixture.project.write("app.jsonl", format!("{APP}{old}"));
    fixture
        .project
        .write("assets/old.jsonl", "[\"NotARealAssetType\",{}]\n");
    let waits = format!(
        "touch '{}' && sleep 5",
        fixture.store.join(COOKING).display()
    );
    let fixture = Fixture {
        stop_when: Some(|store| store.join(COOKING).exists()),
        ..polish_breaks_the_cook(fixture, &waits)
    };
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Stopped);
    assert_eq!(states(&view), [State::Done, State::Stopped]);
    assert_eq!(view.tasks[0].elsewhere_count, 1);
    assert_eq!(view.elsewhere_count, 0, "{:?}", view.elsewhere);
}

// The user stops the polish once it mended what its cook failed on: that cook
// says nothing of the project as it was left.
#[cfg(unix)]
#[test]
fn a_stopped_polish_shows_no_cook_error_from_before() {
    let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    // Told that the cook failed, the polish's worker mends it and waits.
    let fixture = polish_breaks_the_cook(fixture, ":");
    let program = fixture.store.join("work/agent.sh");
    let mended = fixture.store.join(COOKING);
    let script = fs::read_to_string(&program).unwrap();
    let last = script.rfind("while read more; do").unwrap();
    let after = format!(
        "read more || exit 0\nlet_write assets/areas/$area/$area.jsonl '[\"PointLight\",{{\"$id\":\"market.good\"}}]'\ntouch '{}'\nsleep 5\n",
        mended.display()
    );
    fs::write(&program, format!("{}{after}", &script[..last])).unwrap();
    let fixture = Fixture {
        stop_when: Some(|store| store.join(COOKING).exists()),
        ..fixture
    };
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Stopped);
    assert_eq!(states(&view), [State::Done, State::Stopped]);
    assert_eq!(view.tasks[1].failed_checks.len(), 1);
    assert_eq!(view.elsewhere_count, 0, "{:?}", view.elsewhere);
}

#[cfg(unix)]
#[test]
fn each_agent_has_a_token_of_its_own_which_goes_when_it_ends() {
    let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    let tokens: BTreeSet<String> = fixture.noted(TOKENS).lines().map(String::from).collect();
    // The coordinator's, the planner's and each worker's.
    assert_eq!(tokens.len(), 4, "{tokens:?}");
    let passes = fixture.passes.lock().unwrap();
    assert!(tokens.iter().all(|token| {
        let token = token.trim_start_matches("Bearer ");
        passes.admits(token).is_none()
    }));
}

#[cfg(unix)]
#[test]
fn the_prompt_is_kept_after_each_task_and_reads_back_cut_short() {
    let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    // The second worker found the first task kept, and its own begun.
    let kept: Vec<RunView> = serde_json::from_str(&fixture.noted(KEPT)).unwrap();
    let kept = kept.into_iter().next().unwrap();
    assert_eq!(kept.state, State::Working);
    assert_eq!(kept.tasks[0].state, State::Done);
    assert!(kept.undoable);
    // What a check found before is not said of the project as it was left.
    let kept = RunView {
        elsewhere: vec!["The cook failed".into()],
        elsewhere_count: 1,
        ..kept
    };
    let read = kept.cut_short();
    assert_eq!((read.elsewhere.len(), read.elsewhere_count), (0, 0));
    assert_eq!(read.state, State::Failed);
    assert_eq!(states(&read), [State::Done, State::Failed]);
    assert!(read.undoable);
}

#[cfg(unix)]
#[test]
fn a_failed_tasks_changes_stay_and_the_next_planner_is_told_of_them() {
    let fixture = Fixture::new(r#"["NotARealAssetType",{}]"#);
    let asked = Question {
        question: "Which style?".into(),
        choices: Vec::new(),
        issue: false,
    };
    let view = fixture.run_after(
        &["market", "lamps"],
        vec![
            RunEvent::Told(PLANNER, Told::Asked(asked)),
            RunEvent::Answer {
                to: None,
                text: "Gothic".into(),
            },
        ],
    );
    assert_eq!(view.state, State::Failed);
    assert_eq!(
        view.error.as_deref(),
        Some("the planner ended its turn without a plan")
    );
    assert_eq!(states(&view), [State::Failed, State::Skipped]);
    assert_eq!(view.answers.len(), 1, "kept for later prompts");
    let woken = fixture.noted(WOKEN);
    // The second planner is told the request, the answer the first
    // was given, what failed and changed, the problems left, and the task
    // not run with what it writes.
    let replan = woken.lines().last().unwrap();
    for told in [
        "a market",
        "- Which style? Gothic",
        "- market: the check",
        "Changed: assets/areas/market/market.jsonl, app.jsonl.",
        "assets/areas/market/market.jsonl:1: ",
        "- lamps: build the lamps",
        "Writes: assets/areas/lamps (new).",
    ] {
        assert!(replan.contains(told), "{told} in {replan}");
    }
    assert_eq!(fixture.text(MARKET), "[\"NotARealAssetType\",{}]\n");
    assert_eq!(paths(&view.tasks[0].files), [MARKET, "app.jsonl"]);
    assert_eq!(view.files, view.tasks[0].files);
    assert!(view.undoable);
    fixture.undo().unwrap();
    assert!(fixture.untouched());
}

// The stand-in ends its turn after the answer with no plan of its own, so
// nothing but the plan sent before the issue could start a task.
#[cfg(unix)]
#[test]
fn a_plan_sent_before_an_issue_starts_no_task() {
    let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let issue = Question {
        question: "I can't build that. Build this?".into(),
        choices: Vec::new(),
        issue: true,
    };
    let view = fixture.run_after(
        &["market"],
        vec![
            RunEvent::Told(PLANNER, Told::Asked(issue)),
            RunEvent::Answer {
                to: None,
                text: "Yes".into(),
            },
        ],
    );
    assert_eq!(view.state, State::Failed);
    assert_eq!(view.answers.len(), 1);
    assert!(view.tasks.is_empty());
    assert!(fixture.untouched());
}

// The market's worker raises an issue, and the lamps' is done before it is
// answered, which leaves a worker free for the stalls.
#[cfg(unix)]
#[test]
fn an_issue_a_worker_raises_holds_back_the_tasks_that_are_ready() {
    let raising = |issue| Fixture {
        workers: 2,
        asks: Some(Question {
            question: "I can't build that. Build this?".into(),
            choices: Vec::new(),
            issue,
        }),
        ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
    };
    // Whether the stalls started while the market's question was open.
    let started = |fixture: &Fixture| {
        let view = fixture.run(&["market", "lamps", "stalls"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        assert_eq!(states(&view), [State::Done; 3]);
        let seen = fixture.seen.borrow();
        let open = |view: &&RunView| view.tasks.first().is_some_and(|t| t.asked.is_some());
        assert!(seen.iter().any(|view| open(&view)));
        seen.iter()
            .filter(open)
            .any(|view| view.tasks[2].state != State::Pending)
    };
    assert!(!started(&raising(true)));
    assert!(
        started(&raising(false)),
        "any other question holds back none"
    );
}

#[cfg(unix)]
#[test]
fn without_a_token_limit_no_spend_ends_a_prompt() {
    let fixture = Fixture {
        token_limit: None,
        ..Fixture::spending(r#"["PointLight",{"$id":"AREA.lamp"}]"#, 200_000)
    };
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(view.state, State::Done);
    assert_eq!(states(&view), [State::Done, State::Done]);
}

#[cfg(unix)]
#[test]
fn a_task_that_reaches_the_token_limit_leaves_its_changes_and_ends_the_prompt() {
    let fixture = Fixture {
        cook: Arc::new(|_, _| Err(CookFailed::Broken("no such mesh".into()))),
        ..Fixture::spending(r#"["PointLight",{"$id":"AREA.lamp"}]"#, 200_000)
    };
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(view.state, State::Failed);
    assert_eq!(view.error.as_deref(), Some(BUDGET));
    // The project was looked at as it was left.
    assert_eq!(view.elsewhere, ["The cook failed: no such mesh"]);
    assert_eq!(states(&view), [State::Failed, State::Skipped]);
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 1);
    assert!(fixture.text(MARKET).contains("market.lamp"));
    assert!(view.undoable);
    fixture.undo().unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn tasks_with_nothing_between_them_run_at_once_and_one_that_waits_starts_after() {
    let fixture = Fixture::meeting(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let view = fixture.run_waiting(&[("market", &[]), ("lamps", &[]), ("stalls", &[1])]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert_eq!(states(&view), [State::Done; 3]);
    let order = fixture.noted(ORDER);
    let at = |line: &str| order.lines().position(|l| l == line).expect(line);
    // The lamps started before the market ended, and the stalls only after.
    assert!(at("start lamps") < at("end market"), "{order}");
    assert!(at("end market") < at("start stalls"), "{order}");
    // Each wrote its own, and the prompt undoes as one.
    assert_eq!(
        paths(&view.files)
            .into_iter()
            .filter(|p| p.starts_with("assets/areas/"))
            .count(),
        3
    );
    fixture.undo().unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn a_task_beside_one_that_fails_is_done_and_both_leave_their_changes() {
    let line = r#"["PointLight",{"$id":"AREA.lamp"}]"#;
    let fixture = Fixture::failing_market(line, Pair::Meet);
    let view = fixture.run(&["market", "lamps"]);
    // The market's cook kept failing, which the lamps' task is not kept
    // from its end by.
    assert_eq!(
        states(&view),
        [State::Failed, State::Done],
        "{:?}",
        view.tasks
    );
    assert!(view.tasks[1].elsewhere_count > 0, "{:?}", view.tasks[1]);
    // Its record keeps each cook that failed, the other task's too.
    let kept = &view.tasks[0].failed_checks;
    assert!(kept.len() >= 3, "{kept:?}");
    assert!(kept[0].starts_with("The cook failed: "), "{kept:?}");
    let app = fixture.text("app.jsonl");
    for area in ["market", "lamps"] {
        let index = format!("assets/areas/{area}/{area}.jsonl");
        assert!(app.contains(&index), "{app}");
        assert!(fixture.text(&index).contains(area));
    }
    let woken = fixture.noted(WOKEN);
    let replan = woken.lines().last().unwrap();
    assert!(replan.contains("unknown id market.lamp"), "{replan}");
    fixture.undo().unwrap();
    assert!(fixture.untouched());
}

// The second plan's task takes the failed one's area, and its cook runs.
#[cfg(unix)]
#[test]
fn a_later_task_mends_what_a_failed_one_left_and_the_cook_runs() {
    let cooks = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let counted = Arc::clone(&cooks);
    let fixture = Fixture {
        again: &["market"],
        cook: Arc::new(move |_, _| {
            if counted.fetch_add(1, Ordering::Relaxed) < 3 {
                Err(CookFailed::Broken("unknown id market.lamp".into()))
            } else {
                Ok(())
            }
        }),
        ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
    };
    let view = fixture.run(&["market"]);
    assert_eq!(
        states(&view),
        [State::Failed, State::Done],
        "{:?}",
        view.tasks
    );
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert_eq!(cooks.load(Ordering::Relaxed), 4);
    assert_eq!(view.tasks[1].elsewhere_count, 0);
    fixture.undo().unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn an_applications_file_changed_while_a_failed_task_ran_stays_and_is_not_undone() {
    let fixture = Fixture::new(r#"["NotARealAssetType",{}]"#);
    // The worker adds a line to the application's file as it starts, as
    // the user saving it would.
    let program = fixture.store.join("work/agent.sh");
    let mine = r#"["PointLight",{"$id":"mine"}]"#;
    let script = fs::read_to_string(&program).unwrap().replacen(
        "read brief\n",
        &format!("read brief\necho '{mine}' >> app.jsonl\n"),
        1,
    );
    fs::write(&program, script).unwrap();
    let view = fixture.run(&["market"]);
    assert_eq!(states(&view), [State::Failed]);
    let refused = Err(UndoError::Changed(vec!["app.jsonl".to_string()]));
    assert_eq!(fixture.undo(), refused);
    assert!(fixture.text("app.jsonl").ends_with(&format!("{mine}\n")));
    assert!(fixture.text(MARKET).contains("NotARealAssetType"));
}

#[cfg(unix)]
#[test]
fn an_area_claimed_partway_through_a_task_is_undone_with_it() {
    let fixture = Fixture {
        // The market's task asks for a second area once it has started,
        // and is stopped once that was answered.
        claim: Some((
            |store, _| {
                fs::read_to_string(store.join(ORDER)).is_ok_and(|o| o.contains("start market"))
            },
            PLANNER + 1,
            Ask {
                new_areas: vec!["yard".to_string()],
                ..Ask::default()
            },
        )),
        stop_when: Some(|store| store.join(CLAIMED).exists()),
        ..Fixture::with(r#"["PointLight",{"$id":"AREA.lamp"}]"#, 1_000, Pair::Hold)
    };
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Stopped);
    let claimed = fixture.noted(CLAIMED);
    assert!(claimed.starts_with("Ok(Ok("), "{claimed}");
    assert!(fixture.folder.join("assets/areas/yard/yard.jsonl").exists());
    fixture.undo().unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn a_stop_with_two_tasks_running_ends_both_and_leaves_no_agent() {
    let fixture = Fixture {
        // Once both have started; neither ends before it is stopped.
        stop_when: Some(|store| {
            let order = fs::read_to_string(store.join(ORDER)).unwrap_or_default();
            order.contains("start market") && order.contains("start lamps")
        }),
        workers: 2,
        ..Fixture::with(r#"["PointLight",{"$id":"AREA.lamp"}]"#, 1_000, Pair::Hold)
    };
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(view.state, State::Stopped);
    assert_eq!(states(&view), [State::Stopped; 2], "{:?}", view.tasks);
    // Neither got as far as its end, and no agent keeps a token.
    assert!(!fixture.noted(ORDER).contains("end "));
    assert_eq!(fixture.passes.lock().unwrap().len(), 0);
    // What both wrote is the prompt's, and undoes as one.
    fixture.undo().unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn a_codex_task_runs_end_to_end_over_its_app_server() {
    let fixture = Fixture::codex();
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Done, "{:?}", view.tasks);
    assert_eq!(view.tasks[0].summary.as_deref(), Some("Built it."));
    // Its tokens are counted.
    assert!(view.tasks[0].spend.tokens > 0, "{:?}", view.tasks[0].spend);
    // Each agent's thread reached the server with its own token, in the
    // thread's settings, with the user's own servers turned off.
    let threads = fixture.noted(THREADS);
    assert_eq!(threads.lines().count(), 3, "{threads}");
    for thread in threads.lines() {
        let start: serde_json::Value = serde_json::from_str(thread).unwrap();
        let servers = &start["params"]["config"]["mcp_servers"];
        let bearer = servers["concinnity"]["http_headers"]["Authorization"]
            .as_str()
            .unwrap();
        assert!(bearer.starts_with("Bearer "), "{bearer}");
        assert_eq!(servers["mine"]["enabled"], false);
    }
    assert_eq!(fixture.passes.lock().unwrap().len(), 0);
}

#[cfg(unix)]
#[test]
fn problems_already_in_two_running_tasks_areas_make_neither_wait() {
    let fixture = Fixture::meeting(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let mut app = fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap();
    for area in ["market", "lamps"] {
        let dir = fixture.folder.join(format!("assets/areas/{area}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(format!("{area}.jsonl")), "").unwrap();
        app = format!("{app}[\"Include\",{{\"path\":\"assets/areas/{area}/old.jsonl\"}}]\n");
        fs::write(dir.join("old.jsonl"), "[\"NoSuchType\",{}]\n").unwrap();
    }
    fs::write(fixture.folder.join("app.jsonl"), app).unwrap();
    let view = fixture.run(&["market", "lamps"]);
    // Each check finds the other's old problem; neither waits on it, and
    // neither is cooked while it is there.
    assert_eq!(states(&view), [State::Done; 2], "{:?}", view.tasks);
    assert_eq!(view.state, State::Done);
    assert!(
        view.tasks.iter().all(|t| t.elsewhere_count > 0),
        "{:?}",
        view.tasks
    );
}

#[cfg(unix)]
#[test]
fn a_task_that_leaves_its_new_area_empty_is_not_done() {
    let fixture = Fixture::new("");
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Failed);
    let error = view.tasks[0].error.as_deref().unwrap();
    assert!(
        error.contains("still empty: assets/areas/market/market.jsonl"),
        "{error}"
    );
    fixture.undo().unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn a_check_waiting_on_a_task_that_ended_meanwhile_is_checked_again() {
    let fixture = Fixture::vanishing(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let view = fixture.run(&["market", "lamps"]);
    // The market's cook failed on the lamps' id while the lamps' worker
    // exited; it was checked again rather than left waiting, and passed.
    assert_eq!(states(&view), [State::Done, State::Failed]);
    assert_eq!(view.state, State::Failed);
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 2);
}

#[test]
fn a_runs_files_go_when_it_ends_and_a_left_one_goes_before_it_starts() {
    let store = TempTree::new();
    store.write("run/mcp.json", "stale");
    let dir = store.join("run");
    let files = RunFiles::at(&dir);
    assert!(!dir.exists());
    store.write("run/mcp.json", "{}");
    drop(files);
    assert!(!dir.exists());
}

#[cfg(unix)]
#[test]
fn a_reply_ends_the_prompt_with_no_planner_and_no_task() {
    let fixture = Fixture {
        route: Route::Reply("Space jumps.".into()),
        ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
    };
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert_eq!(view.summary.as_deref(), Some("Space jumps."));
    assert!(view.tasks.is_empty() && view.planner.is_none());
    assert!(fixture.noted(PLANNERS).is_empty());
    assert!(fixture.untouched());
}

// A fix of the market, which the project has already.
#[cfg(unix)]
fn fixing(line: &str) -> Fixture {
    let market = Task {
        title: "Brighter lamp".into(),
        brief: "build the market".into(),
        areas: vec!["market".into()],
        ..Task::default()
    };
    let fixture = Fixture {
        route: Route::Fix(market),
        ..Fixture::new(line)
    };
    fixture
        .project
        .write("assets/areas/market/market.jsonl", "[]\n");
    fixture
}

#[cfg(unix)]
#[test]
fn a_small_fix_runs_one_worker_on_what_is_there_with_no_planner() {
    let fixture = fixing(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let view = fixture.run(&["lamps"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert_eq!(states(&view), [State::Done]);
    let fix = &view.tasks[0];
    assert!(fix.fix == Some(Fix::Sent) && fix.took > 0, "{fix:?}");
    assert_eq!(paths(&view.files), ["assets/areas/market/market.jsonl"]);
    assert!(view.planner.is_none());
    assert!(fixture.noted(PLANNERS).is_empty());
}

// An error the project had before the prompt, left in the file the fix wrote, is
// sent back until its retries are gone, and each plan after it once more.
#[cfg(unix)]
#[test]
fn an_old_problem_in_the_file_a_task_wrote_fails_it_and_never_loops() {
    let line = r#"["NotARealAssetType",{}]"#;
    let fixture = Fixture {
        again: &["market"],
        ..fixing(line)
    };
    fixture.project.write(MARKET, format!("{line}\n"));
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Failed);
    assert_eq!(states(&view), [State::Failed; 3], "{:?}", view.tasks);
    for task in &view.tasks {
        assert_eq!(task.failed_checks.len(), 3, "{task:?}");
    }
}

#[cfg(unix)]
#[test]
fn a_fix_that_asks_for_a_new_area_is_handed_to_the_planner_with_its_changes() {
    let fixture = Fixture {
        // The fix's worker asks for a new area once it has written.
        claim: Some((
            |store, folder| {
                fs::read_to_string(store.join(ORDER)).is_ok_and(|o| o.contains("start market"))
                    && fs::metadata(folder.join("assets/areas/market/market.jsonl"))
                        .is_ok_and(|m| m.len() > 3)
            },
            PLANNER,
            Ask {
                new_areas: vec!["yard".to_string()],
                ..Ask::default()
            },
        )),
        ..fixing(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
    };
    // It waits for the answer before it ends.
    let program = fixture.store.join("work/agent.sh");
    let wait = format!(
        "[ $area = market ] && while [ ! -f '{}' ]; do sleep 0.05; done\necho \"end $area\"",
        fixture.store.join(CLAIMED).display()
    );
    let script = fs::read_to_string(&program)
        .unwrap()
        .replacen("echo \"end $area\"", &wait, 1);
    fs::write(&program, script).unwrap();
    let view = fixture.run(&["lamps"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    let claimed = fixture.noted(CLAIMED);
    assert!(
        claimed.contains("the planner plans the request"),
        "{claimed}"
    );
    assert_eq!(states(&view), [State::Failed, State::Done]);
    let (fix, lamps) = (&view.tasks[0], &view.tasks[1]);
    assert_eq!(fix.fix, Some(Fix::Handed));
    assert!(lamps.fix.is_none() && lamps.plan == 2, "{lamps:?}");
    let error = fix.error.as_deref().unwrap();
    assert!(error.contains("asked for the new area yard"), "{error}");
    // What it wrote stays, and the planner was told.
    assert!(fixture.text(MARKET).contains("market.lamp"));
    assert!(!fixture.folder.join("assets/areas/yard").exists());
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 1);
    let told = fixture.noted(WOKEN);
    assert!(told.contains("Brighter lamp"), "{told}");
    assert!(told.contains(&format!("Changed: {MARKET}.")), "{told}");
    assert!(view.planner.is_some());
}

#[cfg(unix)]
#[test]
fn the_coordinator_runs_at_its_own_effort_and_the_planner_at_the_picked_one() {
    let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    let coordinator = fixture.noted(COORDINATOR);
    assert!(coordinator.contains("--effort low"), "{coordinator}");
    let planner = fixture.noted(PLANNERS);
    assert!(planner.contains("--effort high"), "{planner}");
}

// The fixer writes, then calls `hand_back`, and the planner then only
// answers: that is its first plan, so the prompt is done with the answer.
#[cfg(unix)]
#[test]
fn a_fix_handed_back_by_its_worker_leaves_the_planner_its_first_plan() {
    let fixture = fixing(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    fixture.store.write(HAND_BACK, "");
    let view = fixture.run(&[]);
    assert_eq!(view.state, State::Done, "{:?}", view.error);
    assert_eq!(states(&view), [State::Failed]);
    let fix = &view.tasks[0];
    assert_eq!(fix.fix, Some(Fix::Handed));
    // It had written the market's file, which stays so.
    assert!(fixture.noted(HAND_BACK).contains("market.lamp"));
    let error = fix.error.as_deref().unwrap();
    assert!(error.contains("it needs a new part"), "{error}");
    assert!(fixture.text(MARKET).contains("market.lamp"));
    assert!(view.undoable);
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 1);
}

// A choice of the program's own model at `effort`.
#[cfg(unix)]
fn at_effort(effort: &str) -> Choice {
    serde_json::from_value(serde_json::json!({ "effort": effort })).unwrap()
}

// A fix that fails on its own is the prompt's first plan: the planner after
// it plans again, so one that only answers fails the prompt.
#[cfg(unix)]
#[test]
fn a_fix_that_fails_on_its_own_leaves_the_planner_to_plan_again() {
    let fixture = fixing(r#"["NotARealAssetType",{}]"#);
    let view = fixture.run(&[]);
    assert_eq!(view.state, State::Failed);
    assert_eq!(states(&view), [State::Failed]);
    assert_eq!(view.tasks[0].fix, Some(Fix::Sent));
    assert!(fixture.text(MARKET).contains("NotARealAssetType"));
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 1);
}
