#[cfg(unix)]
use std::cell::RefCell;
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
use crate::api::agent::journal::{Open, UndoError};
#[cfg(unix)]
use crate::api::agent::plan::{Plan, Route, Task};
#[cfg(unix)]
use crate::api::agent::provider;
#[cfg(unix)]
use crate::api::agent::run::{FileChange, Fix, Question, State};
#[cfg(unix)]
use crate::api::console::apps::taken;
#[cfg(unix)]
use crate::api::feed::now;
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

// What was noted beside the task on the application's file once the
// market's had ended.
#[cfg(unix)]
const BESIDE: &str = "beside";

// The open tasks' records as the latest grant found them, and as the
// test's claim left them, in the store.
#[cfg(unix)]
const OPENING: &str = "opening";
#[cfg(unix)]
const OPENED: &str = "opened";

// The records of the tasks open in the journal in `store`, as kept.
#[cfg(unix)]
fn open_records(store: &Path) -> String {
    let mut records: Vec<String> = fs::read_dir(store.join("journal/open"))
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|e| e == "json"))
        .filter_map(|path| fs::read_to_string(path).ok())
        .collect();
    records.sort();
    records.join("\n")
}

// A stand-in for Claude Code in every role, which notes each token it is
// given. As the coordinator, which alone is given the tool that passes the
// prompt on, it passes each message to the planner. As the planner, which
// alone is given the tool that plans, it notes how it was started and each
// message, is sent the test's plan, and ends each turn. As a
// worker, it first copies the prompt's kept record, then asks to write
// its area's index file and writes `line` there once allowed, then ends
// each turn it is given, reporting `used` tokens, until its input closes.
// With `lose`, it then deletes the journal's copies, so what it wrote
// cannot be put back. With `Pair::Meet`, the workers of the market and
// the lamps each wait, for a while, until both have written; with
// `Pair::Vanish`, the lamps' worker exits once a cook has begun; with
// `Pair::Hold`, each waits, for a while, once it has written. A brief
// that names no area is for a task on the application's file, which it
// adds `line` to. Each notes when it starts and ends.
#[cfg(unix)]
fn agent(project: &Path, store: &Path, line: &str, used: u64, lose: bool, pair: Pair) -> String {
    let ask = |area: &str| {
        let file = if area == "app" {
            project.join("app.jsonl")
        } else {
            project.join(format!("assets/areas/{area}/{area}.jsonl"))
        };
        format!("let_write '{}'", file.display())
    };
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
  printf '%s\n%s' "${{token#Bearer }}" "$1" > "{asked}/$$.part"
  mv "{asked}/$$.part" "{asked}/$$.ask"
  while [ ! -f "{asked}/$$.answer" ]; do sleep 0.02; done
  answer=$(cat "{asked}/$$.answer")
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
case $area in
stalls) {stalls};;
market) {market};;
lamps) {lamps};;
app) {app};;
esac
case "$answer" in allowed)
  if [ $area = app ]; then
    printf '%s\n' '{line}' | sed "s/AREA/$area/" >> app.jsonl
  else
    printf '%s\n' '{line}' | sed "s/AREA/$area/" > assets/areas/$area/$area.jsonl
  fi;;
esac
case "$may" in *__hand_back*)
  if [ -f '{hand_back_asked}' ]; then
    cp assets/areas/$area/$area.jsonl '{hand_back_asked}'
    let_write {hand_back}
  fi;;
esac
{lose}
{meet}
echo "end $area" >> '{order}'
echo '{worker}'
while read more; do echo '{worker}'; done
"#,
            market = ask("market"),
            stalls = ask("stalls"),
            lamps = ask("lamps"),
            app = ask("app"),
            order = store.join(ORDER).display(),
            project = project.display(),
            asked = store.join(ASKED).display(),
            meet = match pair {
                Pair::Apart => String::new(),
                Pair::Meet => "if [ $area != stalls ]; then\n  n=0\n  while [ $n -lt 200 ] && ! { [ -s assets/areas/market/market.jsonl ] && [ -s assets/areas/lamps/lamps.jsonl ]; }; do sleep 0.05; n=$((n+1)); done\nfi".to_string(),
                Pair::Hold => "if [ $area != stalls ]; then\n  n=0\n  while [ $n -lt 200 ]; do sleep 0.05; n=$((n+1)); done\nfi".to_string(),
                Pair::Outlast => format!(
                    "if [ $area = app ]; then\n  n=0\n  while [ $n -lt 200 ] && ! grep -q 'end market' '{order}'; do sleep 0.05; n=$((n+1)); done\n  while [ $n -lt 400 ] && [ -s assets/areas/market/market.jsonl ]; do sleep 0.05; n=$((n+1)); done\n  cat '{open}'/*.{beside} > '{noted}' 2>/dev/null\nfi",
                    order = store.join(ORDER).display(),
                    open = store.join("journal/open").display(),
                    beside = "beside",
                    noted = store.join(BESIDE).display(),
                ),
                Pair::Claimed => format!(
                    "n=0\nif [ $area = app ]; then\n  while [ $n -lt 200 ] && ! grep -q 'end market' '{order}'; do sleep 0.05; n=$((n+1)); done\n  while [ $n -lt 400 ] && [ -s assets/areas/market/market.jsonl ]; do sleep 0.05; n=$((n+1)); done\nfi\nif [ $area = stalls ]; then\n  while [ $n -lt 400 ] && {{ [ -d assets/areas/market ] || ! grep -q 'end market' '{order}'; }}; do sleep 0.05; n=$((n+1)); done\nfi\nif [ $area != market ]; then\n  while [ $n -lt 600 ] && [ ! -f '{claimed}' ]; do sleep 0.05; n=$((n+1)); done\nfi\nif [ $area = stalls ]; then\n  {app}\n  case \"$answer\" in allowed) printf '%s\\n' '{line}' | sed s/AREA/app/ >> app.jsonl;; esac\nfi",
                    order = store.join(ORDER).display(),
                    claimed = store.join(CLAIMED).display(),
                    app = ask("app"),
                    line = line,
                ),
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
            lose = if lose {
                format!("rm -rf '{}'", store.join("journal/blobs").display())
            } else {
                String::new()
            },
        )
}

// A stand-in for Codex's app server in every role, which notes each
// thread it starts and each turn. It answers the handshake, starts a
// thread, and ends each turn it is given, reporting tokens. Its
// instructions name its role: the coordinator passes the prompt to the
// planner, the planner is sent the test's plan, and a worker says what it
// built first.
#[cfg(unix)]
fn codex(project: &Path, store: &Path) -> String {
    format!(
        r#"#!/bin/sh
let_write() {{
  printf '%s\n%s' "${{token#Bearer }}" "$1" > "{asked}/$$.part"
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
    [ $role = worker ] && echo '["PointLight",{{"$id":"market.lamp"}}]' > '{index}'
    [ $role = worker ] && echo '{{"method":"item/completed","params":{{"item":{{"type":"agentMessage","text":"Built it."}}}}}}'
    echo '{{"method":"turn/completed","params":{{"turn":{{"status":"completed"}}}}}}';;
  esac
done
"#,
        index = project.join("assets/areas/market/market.jsonl").display(),
        threads = store.join(THREADS).display(),
        order = store.join(ORDER).display(),
        asked = store.join(ASKED).display(),
        route = ROUTE,
        plan = PLAN,
    )
}

#[cfg(unix)]
const THREADS: &str = "threads";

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
    // The one that edits the application's file waits, for a while, until
    // the market's agent has written its index and the index is empty
    // again, as a failed task's put-back leaves it while that file is
    // held.
    Outlast,
    // As `Outlast`, and then the one on the application's file waits, for
    // a while, until the test's claim was answered. The stalls' worker
    // waits until the market's area is gone and that claim was answered,
    // then asks to write the application's file and adds `line` to it,
    // for the app.
    Claimed,
}

// Answer each write the stand-in agents ask for in `asked` as a run's tools do,
// while the prompt whose agents `passes` admits is `live`.
#[cfg(unix)]
fn answer_writes(
    asked: &Path,
    passes: &Mutex<Passes>,
    events: &Sender<RunEvent>,
    live: &std::sync::Weak<()>,
    route: &Route,
    mut leads: Option<(Vec<Plan>, Vec<RunEvent>)>,
) {
    while live.strong_count() > 0 {
        for entry in fs::read_dir(asked).into_iter().flatten().flatten() {
            let ask = entry.path();
            if ask.extension().is_none_or(|end| end != "ask") {
                continue;
            }
            let text = fs::read_to_string(&ask).unwrap();
            let (token, file) = text.split_once('\n').unwrap();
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
                // The test's plan goes to the first planner alone, and then
                // what the test tells the prompt after it.
                PLAN => {
                    let (plans, first) = leads.take()?;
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
                    let (agent, full) = (pass.agent, PathBuf::from(file));
                    events.send(RunEvent::Write { agent, full, reply }).ok()?;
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
        Self::with(line, used, false, Pair::Apart)
    }

    // As `new`, with a worker that leaves nothing to put its changes
    // back from.
    fn losing(line: &str) -> Self {
        Self::with(line, 1_000, true, Pair::Apart)
    }

    // As `new`, running two tasks at once, whose cook fails on the
    // market's ids while the market's index holds anything.
    fn failing_market(line: &str, pair: Pair) -> Self {
        let fixture = Self::with(line, 1_000, false, pair);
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
            ..Self::with(line, 1_000, false, Pair::Meet)
        }
    }

    // As `new`, running two tasks at once, whose first cook notes that
    // it began, waits for the lamps' worker to exit, and fails on an id
    // in the lamps' area; every later cook passes.
    fn vanishing(line: &str) -> Self {
        let fixture = Self::with(line, 1_000, false, Pair::Vanish);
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

    fn with(line: &str, used: u64, lose: bool, pair: Pair) -> Self {
        use std::os::unix::fs::PermissionsExt;
        let project = TempTree::new();
        project.write("app.jsonl", APP);
        project.write("assets/notes.txt", "");
        let store = TempTree::new();
        // Where its agents work.
        let folder = project.path().canonicalize().unwrap();
        store.write(
            "work/agent.sh",
            agent(&folder, store.path(), line, used, lose, pair),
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
            seen: RefCell::default(),
        }
    }

    // As `new`, with a stand-in for Codex's app server in both roles,
    // whose worker writes the market's index.
    fn codex() -> Self {
        use std::os::unix::fs::PermissionsExt;
        let fixture = Self::new("");
        fixture.store.write(
            "work/agent.sh",
            codex(&fixture.folder, fixture.store.path()),
        );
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
            let store = self.store.path().to_path_buf();
            Box::new(
                move |task: &str, app: Option<&str>, ask: &Ask, scope: &Scope| {
                    drop(fs::write(store.join(OPENING), open_records(&store)));
                    if let Some(question) = asks.clone().filter(|_| task == "1.1") {
                        let asked = Told::Asked(question);
                        drop(sender.send(RunEvent::Told(PLANNER + 1, asked)));
                    }
                    claims.grant(app, task, ask, scope)
                },
            )
        };
        let context = Context {
            program: self.store.join("work/agent.sh"),
            provider: provider::provider(self.provider).unwrap(),
            app: self.app.clone(),
            make: self.new.then(|| -> Make {
                Box::new(move |title, note| area::start_new(&folder, title, &[], note))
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
            journal: Journal::at(self.store.join("journal")),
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
        let plan = Plan {
            tasks: tasks
                .iter()
                .map(|(area, after)| {
                    // An area the project has already is claimed as it
                    // is, and any other is made.
                    // `app` stands for a task that edits the
                    // application's file.
                    let had = area::exists(&layout, area);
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
                drop(fs::write(store.join(OPENED), open_records(&store)));
                drop(fs::write(store.join(CLAIMED), format!("{answered:?}")));
            });
        }
        let prompt = Prompt::new("1".into(), String::new(), "a market".into(), 1).for_new(self.new);
        let asked = self.store.join(ASKED);
        fs::create_dir_all(&asked).unwrap();
        let running = Arc::new(());
        let (passes, live) = (Arc::clone(&self.passes), Arc::downgrade(&running));
        let events_in = sender.clone();
        let (route, leads) = (self.route.clone(), Some((plans, first)));
        std::thread::spawn(move || {
            answer_writes(&asked, &passes, &events_in, &live, &route, leads);
        });
        let view = drive(prompt, context, &events, &sender, &|view| {
            self.seen.borrow_mut().push(view.clone());
        });
        drop(running);
        view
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
    Journal::at(fixture.store.join("journal"))
        .undo("1", &fixture.folder)
        .unwrap();
    assert!(!app.exists() && !fixture.folder.join("assets/areas").exists());
}

#[cfg(unix)]
#[test]
fn a_new_area_joins_the_application_the_prompt_is_about_and_leaves_it_when_it_fails() {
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
    assert!(fixture.untouched());
    assert!(made(&fixture).is_empty());
    assert_eq!(
        fs::read_to_string(fixture.folder.join("bench.jsonl")).unwrap(),
        BENCH
    );
}

#[cfg(unix)]
#[test]
fn an_application_started_for_a_prompt_goes_when_the_prompt_keeps_nothing() {
    let started = |line: &str| Fixture {
        new: true,
        title: Some("Night Market".into()),
        ..Fixture::new(line)
    };
    let fixture = started(r#"["NotARealAssetType",{}]"#);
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
        [
            "app.jsonl",
            "assets/areas/market/market.jsonl",
            "assets/areas/lamps/lamps.jsonl"
        ]
    );
    assert!(view.undoable);
    // One planner, which planned and was never woken.
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 1);
    assert_eq!(fixture.noted(WOKEN).lines().count(), 1);
    Journal::at(fixture.store.join("journal"))
        .undo("1", &fixture.folder)
        .unwrap();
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
    Journal::at(fixture.store.join("journal"))
        .undo("1", &fixture.folder)
        .unwrap();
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
    let journal = Journal::at(fixture.store.join("journal"));
    let market = "assets/areas/market/market.jsonl".to_string();
    assert_eq!(
        journal.undo("1", &fixture.folder),
        Err(UndoError::Changed(vec![market]))
    );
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
    // What the prompt says of the project is from the task a check ran on.
    assert!(view.tasks[0].checked && !view.tasks[1].checked);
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
    let read = kept.cut_short();
    assert_eq!(read.state, State::Failed);
    assert_eq!(states(&read), [State::Done, State::Failed]);
    assert!(read.undoable);
}

#[cfg(unix)]
#[test]
fn a_failed_task_is_put_back_before_the_planner_plans_again() {
    let fixture = Fixture::new(r#"["NotARealAssetType",{}]"#);
    // Taken before the prompt, and after its task began.
    let project = &*fixture.folder;
    for at in [5, now() + 3_600_000] {
        taken::keep(project, "app.jsonl", at);
    }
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
    let error = view.tasks[0].error.as_deref().unwrap();
    assert!(error.ends_with("; its changes were put back"), "{error}");
    let woken = fixture.noted(WOKEN);
    // The second planner is told the request, the answer the first
    // was given, what failed, and the task not run with what it writes.
    let replan = woken.lines().last().unwrap();
    for told in [
        "a market",
        "- Which style? Gothic",
        "- market: the check",
        "- lamps: build the lamps",
        "Writes: assets/areas/lamps (new).",
    ] {
        assert!(replan.contains(told), "{told} in {replan}");
    }
    assert!(fixture.untouched());
    assert_eq!(taken::all(project, "app.jsonl"), [5]);
    assert!(view.files.is_empty());
    assert!(!view.undoable);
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
fn a_failed_task_whose_changes_stay_names_them_to_the_next_planner() {
    let fixture = Fixture::losing(r#"["NotARealAssetType",{}]"#);
    // An area there already, whose index the task changes; a new area's
    // files go whatever is lost.
    let market = fixture.folder.join("assets/areas/market");
    fs::create_dir_all(&market).unwrap();
    fs::write(market.join("market.jsonl"), "[]\n").unwrap();
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Failed);
    let error = view.tasks[0].error.as_deref().unwrap();
    assert!(error.contains("; its changes stay, as "), "{error}");
    let replan = fixture.noted(WOKEN);
    let replan = replan.lines().last().unwrap();
    for told in [
        "- market: the check still fails",
        "Its changes stay, as they could not be put back: assets/areas/market/market.jsonl.",
    ] {
        assert!(replan.contains(told), "{told} in {replan}");
    }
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
fn a_task_that_reaches_the_token_limit_is_put_back_and_the_prompt_fails_unplanned() {
    let fixture = Fixture::spending(r#"["PointLight",{"$id":"AREA.lamp"}]"#, 200_000);
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(view.state, State::Failed);
    assert_eq!(view.error.as_deref(), Some(BUDGET));
    assert_eq!(states(&view), [State::Failed, State::Skipped]);
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 1);
    assert!(fixture.untouched());
    assert!(!view.undoable);
}

#[cfg(unix)]
#[test]
fn a_task_whose_project_cannot_be_noted_ends_and_is_planned_again() {
    use std::os::unix::fs::PermissionsExt;
    let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
    fixture.project.write("assets/locked.jsonl", "");
    let locked = fixture.folder.join("assets/locked.jsonl");
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
    let view = fixture.run(&["market"]);
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o644)).unwrap();
    assert_eq!(view.state, State::Failed);
    assert_eq!(states(&view), [State::Failed]);
    let error = view.tasks[0].error.as_deref().unwrap();
    assert!(
        error.starts_with("the project could not be noted"),
        "{error}"
    );
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 2);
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
    Journal::at(fixture.store.join("journal"))
        .undo("1", &fixture.folder)
        .unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn a_failed_task_takes_only_its_own_areas_out_of_the_applications_file() {
    let fixture = Fixture::failing_market(r#"["PointLight",{"$id":"AREA.lamp"}]"#, Pair::Outlast);
    let view = fixture.run(&["market", "app"]);
    // The market's cook kept failing, so it was put back, while the other
    // task edited the application's file beside it and held it until
    // then.
    assert_eq!(
        states(&view),
        [State::Failed, State::Done],
        "{:?}",
        view.tasks
    );
    let app = fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap();
    assert!(!app.contains("assets/areas/market/"), "{app}");
    assert!(
        app.contains("app.lamp"),
        "the other task's edit stays: {app}"
    );
    assert!(!fixture.folder.join("assets/areas/market").exists());
    // Its record keeps each cook that failed: the first and its retries.
    let kept = &view.tasks[0].failed_checks;
    assert_eq!(kept.len(), 3, "{kept:?}");
    assert!(kept[0].starts_with("The cook failed: "), "{kept:?}");
    // What the market's task changed as it ended was noted beside the
    // one still running, for a server that stops before that one ends.
    let beside = fixture.noted(BESIDE);
    for path in ["app.jsonl", "assets/areas/market/market.jsonl"] {
        assert!(beside.contains(&format!("{path:?}")), "{beside}");
    }
    // Taking its lines out is the prompt's too, which still undoes.
    Journal::at(fixture.store.join("journal"))
        .undo("1", &fixture.folder)
        .unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn a_failed_tasks_area_leaves_an_applications_file_changed_while_it_ran() {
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
    let error = view.tasks[0].error.as_deref().unwrap();
    assert!(error.ends_with("; its changes were put back"), "{error}");
    assert_eq!(
        fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap(),
        format!("{APP}{mine}\n")
    );
    assert!(!fixture.folder.join("assets/areas/market").exists());
}

#[cfg(unix)]
#[test]
fn an_area_being_taken_away_cannot_be_claimed() {
    let fixture = Fixture {
        // While the market's area waits to go, the other task claims it.
        claim: Some((
            |store, folder| {
                fs::read_to_string(store.join(ORDER)).is_ok_and(|o| o.contains("end market"))
                    && fs::metadata(folder.join("assets/areas/market/market.jsonl"))
                        .is_ok_and(|m| m.len() == 0)
            },
            PLANNER + 2,
            Ask {
                areas: vec!["market".to_string()],
                ..Ask::default()
            },
        )),
        ..Fixture::failing_market(r#"["PointLight",{"$id":"AREA.lamp"}]"#, Pair::Claimed)
    };
    let view = fixture.run(&["market", "app"]);
    assert_eq!(
        states(&view),
        [State::Failed, State::Done],
        "{:?}",
        view.tasks
    );
    let claimed = fixture.noted(CLAIMED);
    assert!(claimed.contains("being taken away"), "{claimed}");
    assert!(!fixture.folder.join("assets/areas/market").exists());
    Journal::at(fixture.store.join("journal"))
        .undo("1", &fixture.folder)
        .unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn a_task_that_claims_the_applications_file_after_a_failed_area_went_undoes_without_it() {
    let fixture = Fixture {
        // Once the market's area is gone, the stalls' task, which began
        // while it was there, claims the application's file and edits it.
        claim: Some((
            |store, folder| {
                fs::read_to_string(store.join(ORDER)).is_ok_and(|o| o.contains("end market"))
                    && !folder.join("assets/areas/market").exists()
            },
            PLANNER + 2,
            Ask {
                files: vec!["app.jsonl".to_string()],
                ..Ask::default()
            },
        )),
        ..Fixture::failing_market(r#"["PointLight",{"$id":"AREA.lamp"}]"#, Pair::Claimed)
    };
    // The stalls are there already, so that task leaves the
    // application's file alone until it claims it.
    let joined = format!("{APP}[\"Include\",{{\"path\":\"assets/areas/stalls/stalls.jsonl\"}}]\n");
    fixture.project.write("app.jsonl", &joined);
    fixture
        .project
        .write("assets/areas/stalls/stalls.jsonl", "");
    let view = fixture.run(&["market", "stalls"]);
    assert_eq!(
        states(&view),
        [State::Failed, State::Done],
        "{:?}",
        view.tasks
    );
    let claimed = fixture.noted(CLAIMED);
    assert!(claimed.starts_with("Ok(Ok("), "{claimed}");
    let app = fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap();
    assert!(
        app.contains("app.lamp") && !app.contains("assets/areas/market/"),
        "{app}"
    );
    // The undo puts the file back as the prompt found it, without the
    // market's line that the stalls' task began with.
    Journal::at(fixture.store.join("journal"))
        .undo("1", &fixture.folder)
        .unwrap();
    let app = fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap();
    assert_eq!(app, joined);
    assert!(!fixture.folder.join("assets/areas/market").exists());
}

#[cfg(unix)]
#[test]
fn a_prompt_whose_first_new_area_failed_undoes_with_the_other_kept() {
    let fixture = Fixture::failing_market(r#"["PointLight",{"$id":"AREA.lamp"}]"#, Pair::Apart);
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(
        states(&view),
        [State::Failed, State::Done],
        "{:?}",
        view.tasks
    );
    let app = fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap();
    assert!(!app.contains("assets/areas/market/"), "{app}");
    assert!(app.contains("assets/areas/lamps/"), "{app}");
    // The undo takes the lamps away too, and joins no area that is gone.
    Journal::at(fixture.store.join("journal"))
        .undo("1", &fixture.folder)
        .unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn a_claim_partway_through_a_task_is_kept_with_its_open_record() {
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
        ..Fixture::with(
            r#"["PointLight",{"$id":"AREA.lamp"}]"#,
            1_000,
            false,
            Pair::Hold,
        )
    };
    let view = fixture.run(&["market"]);
    assert_eq!(view.state, State::Stopped);
    let claimed = fixture.noted(CLAIMED);
    assert!(claimed.starts_with("Ok(Ok("), "{claimed}");
    // Before the grant made the area, the record said it would be made.
    let opening: Open = serde_json::from_str(&fixture.noted(OPENING)).unwrap();
    assert_eq!(opening.made, ["market", "yard"]);
    assert!(!opening.wrote.iter().any(|path| path.contains("yard")));
    // After it, what the grant wrote for it as well.
    let opened: Open = serde_json::from_str(&fixture.noted(OPENED)).unwrap();
    assert_eq!(opened.made, ["market", "yard"]);
    let yard = "assets/areas/yard/yard.jsonl".to_string();
    assert!(opened.wrote.contains(&yard), "{:?}", opened.wrote);
    Journal::at(fixture.store.join("journal"))
        .undo("1", &fixture.folder)
        .unwrap();
    assert!(fixture.untouched());
}

#[cfg(unix)]
#[test]
fn a_claim_that_is_refused_leaves_the_open_record_as_it_was() {
    let fixture = Fixture {
        // The market's task asks for its own area as a new one, which is
        // there already.
        claim: Some((
            |store, _| {
                fs::read_to_string(store.join(ORDER)).is_ok_and(|o| o.contains("start market"))
            },
            PLANNER + 1,
            Ask {
                new_areas: vec!["market".to_string()],
                ..Ask::default()
            },
        )),
        stop_when: Some(|store| store.join(CLAIMED).exists()),
        ..Fixture::with(
            r#"["PointLight",{"$id":"AREA.lamp"}]"#,
            1_000,
            false,
            Pair::Hold,
        )
    };
    fixture.run(&["market"]);
    let claimed = fixture.noted(CLAIMED);
    assert!(claimed.starts_with("Ok(Err("), "{claimed}");
    let opened: Open = serde_json::from_str(&fixture.noted(OPENED)).unwrap();
    assert_eq!(opened.made, ["market"]);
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
        ..Fixture::with(
            r#"["PointLight",{"$id":"AREA.lamp"}]"#,
            1_000,
            false,
            Pair::Hold,
        )
    };
    let view = fixture.run(&["market", "lamps"]);
    assert_eq!(view.state, State::Stopped);
    assert_eq!(states(&view), [State::Stopped; 2], "{:?}", view.tasks);
    // Neither got as far as its end, and no agent keeps a token.
    assert!(!fixture.noted(ORDER).contains("end "));
    assert_eq!(fixture.passes.lock().unwrap().len(), 0);
    // What both wrote is the prompt's, and undoes as one.
    Journal::at(fixture.store.join("journal"))
        .undo("1", &fixture.folder)
        .unwrap();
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

#[cfg(unix)]
#[test]
fn a_fix_that_asks_for_a_new_area_is_put_back_and_handed_to_the_planner() {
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
    // What it wrote was put back before the planner began, which was told.
    assert_eq!(
        fs::read_to_string(fixture.folder.join("assets/areas/market/market.jsonl")).unwrap(),
        "[]\n"
    );
    assert!(!fixture.folder.join("assets/areas/yard").exists());
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 1);
    let told = fixture.noted(WOKEN);
    assert!(told.contains("Brighter lamp"), "{told}");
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
    // It had written the market's file, which was put back.
    assert!(fixture.noted(HAND_BACK).contains("market.lamp"));
    let error = fix.error.as_deref().unwrap();
    assert!(error.contains("it needs a new part"), "{error}");
    assert_eq!(
        fs::read_to_string(fixture.folder.join("assets/areas/market/market.jsonl")).unwrap(),
        "[]\n"
    );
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
    assert_eq!(
        fs::read_to_string(fixture.folder.join("assets/areas/market/market.jsonl")).unwrap(),
        "[]\n"
    );
    assert_eq!(fixture.noted(PLANNERS).lines().count(), 1);
}
