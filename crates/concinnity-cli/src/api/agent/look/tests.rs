use std::io::Cursor;

use concinnity_testing::{TempTree, fixtures};
use serde_json::Map;

use super::*;
use crate::api::transport::server::{Executor, Reply};
use crate::api::transport::tools::call_result;

const TASK: &str = "1.1";

/// A host whose sessions draw nothing but solid pictures, twice a look's
/// size, and which notes each call made of it.
#[derive(Clone, Default)]
pub(in crate::api::agent) struct FakeHost {
    host: Arc<Mutex<Host>>,
    // Whether its calls are a look's.
    looks: bool,
}

#[derive(Default)]
struct Host {
    // The open session's status.
    open: Option<Value>,
    calls: Vec<String>,
    // Whether nothing that is framed draws.
    blank: bool,
    // What the user does once a look frames its work.
    framing: Option<Box<dyn FnOnce() + Send>>,
}

impl FakeHost {
    pub(in crate::api::agent) fn sessions(&self) -> Sessions {
        let look = Self {
            looks: true,
            ..self.clone()
        };
        Sessions::new(self.clone(), look)
    }

    // Someone else's session on the project's file `world`.
    fn playing(&self, world: &Path) {
        self.host().open = Some(json!({ "open": true, "world": world, "play": true }));
    }

    /// Whether a session is open.
    pub(in crate::api::agent) fn is_open(&self) -> bool {
        self.host().open.is_some()
    }

    /// The calls made so far, by name, but for the asks after the session.
    pub(in crate::api::agent) fn take_calls(&self) -> Vec<String> {
        let mut calls = std::mem::take(&mut self.host().calls);
        calls.retain(|name| name != "session-status");
        calls
    }

    fn host(&self) -> MutexGuard<'_, Host> {
        self.host.lock().unwrap()
    }

    fn answer(&self, name: &str, arguments: &Map<String, Value>) -> Result<Value, String> {
        let mut host = self.host();
        host.calls.push(name.to_string());
        match name {
            "session-status" => Ok(host.open.clone().unwrap_or(json!({ "open": false }))),
            "session-open" if host.open.is_some() => Err("a session is already open".into()),
            "session-open" => {
                let world = Path::new(arguments["project"].as_str().unwrap())
                    .join(arguments["file"].as_str().unwrap());
                assert!(world.is_file(), "{} is there", world.display());
                let play = arguments.get("play") == Some(&json!(true));
                host.open =
                    Some(json!({ "open": true, "world": world, "play": play, "look": self.looks }));
                Ok(json!({}))
            }
            "session-close" => Ok(host.open.take().map_or(json!({}), |_| json!({}))),
            _ if host.open.is_none() => Err("no session is open".into()),
            "camera-frame" if host.blank => Err("nothing drawn".into()),
            "camera-frame" => Ok(json!({ "framed": arguments["names"] })),
            "camera-get" => Ok(json!({ "position": [1.0, 2.0, 3.0], "yaw": 0.5, "pitch": 0.0 })),
            "state" => Ok(json!({ "reloading": false })),
            "screenshot" => {
                let png = fixtures::png::solid(WIDTH * 2, HEIGHT * 2, [40, 80, 120, 255]);
                std::fs::write(arguments["path"].as_str().unwrap(), png).unwrap();
                Ok(json!({}))
            }
            _ => Ok(json!({})),
        }
    }
}

impl Executor for FakeHost {
    fn call(&self, name: &str, arguments: Map<String, Value>, reply: Reply) {
        let user = (name == "camera-frame")
            .then(|| self.host().framing.take())
            .flatten();
        if let Some(user) = user {
            user();
        }
        let answer = self.answer(name, &arguments);
        reply.send(call_result(answer));
    }
}

struct Fixture {
    project: TempTree,
    host: FakeHost,
    looks: Looks,
    stopping: AtomicBool,
}

impl Fixture {
    fn new() -> Self {
        let project = TempTree::new();
        project.write(
            "assets/app.jsonl",
            "[\"AppConfig\",{\"name\":\"arena\"}]\n[\"Include\",{\"path\":\"areas/market/market.jsonl\"}]\n",
        );
        project.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\"}]\n",
        );
        Self {
            project,
            host: FakeHost::default(),
            looks: Looks::default(),
            stopping: AtomicBool::new(false),
        }
    }

    fn look_for(&self, wait: Duration, views: &[View]) -> Result<Look, String> {
        self.look_as(TASK, "market", wait, views)
    }

    // A look of `task`, which holds `area`.
    fn look_as(
        &self,
        task: &str,
        area: &str,
        wait: Duration,
        views: &[View],
    ) -> Result<Look, String> {
        let claim = Claim {
            areas: [area.to_string()].into(),
            ..Claim::default()
        };
        Looker {
            sessions: &self.host.sessions(),
            looks: &self.looks,
            root: self.project.path(),
            app: None,
            task,
            stopping: &self.stopping,
            wait,
        }
        .look(&claim, views)
    }

    fn look(&self) -> Result<Look, String> {
        self.look_for(Duration::ZERO, &View::USUAL)
    }

    fn stage(&self) -> PathBuf {
        crate::project::previews_of(self.project.path()).join("market.jsonl")
    }
}

#[test]
fn a_look_draws_the_stage_in_a_session_the_task_closes() {
    let fixture = Fixture::new();
    let look = fixture.look().unwrap();
    assert!(
        look.text.contains("market.stall") && look.text.contains("front, three-quarter"),
        "{}",
        look.text
    );
    assert_eq!(look.pictures.len(), 2);
    let picture = png::Decoder::new(Cursor::new(&look.pictures[0]))
        .read_info()
        .unwrap();
    assert_eq!(
        (picture.info().width, picture.info().height),
        (WIDTH, HEIGHT)
    );
    assert!(fixture.host.is_open(), "kept for the next look");
    fixture.looks.release("1.2", &fixture.host.sessions());
    assert!(fixture.host.is_open(), "another task's end closes nothing");
    fixture.looks.release(TASK, &fixture.host.sessions());
    assert!(!fixture.host.is_open());
}

#[test]
fn tasks_running_at_once_take_turns_at_the_session_and_keep_their_own_counts() {
    let fixture = Fixture::new();
    fixture.project.write(
        "assets/app.jsonl",
        "[\"AppConfig\",{\"name\":\"arena\"}]\n[\"Include\",{\"path\":\"areas/market/market.jsonl\"}]\n[\"Include\",{\"path\":\"areas/lamps/lamps.jsonl\"}]\n",
    );
    fixture.project.write(
        "assets/areas/lamps/lamps.jsonl",
        "[\"Prop\",{\"$id\":\"lamps.post\"}]\n",
    );
    let lamps = |fixture: &Fixture| fixture.look_as("1.2", "lamps", Duration::ZERO, &View::USUAL);
    fixture.look().unwrap();
    // The market's session is the server's own, so the lamps' look takes it.
    let look = lamps(&fixture).unwrap();
    assert!(look.text.contains("lamps.post"), "{}", look.text);
    for _ in 1..LOOKS {
        fixture.look().unwrap();
    }
    assert!(fixture.look().unwrap_err().contains("3 looks"));
    lamps(&fixture).unwrap();
    // Each task's end closes only the session it holds now.
    fixture.looks.release(TASK, &fixture.host.sessions());
    assert!(fixture.host.is_open());
    fixture.looks.release("1.2", &fixture.host.sessions());
    assert!(!fixture.host.is_open());
}

#[test]
fn a_task_gets_three_looks_each_at_the_files_as_they_are() {
    let fixture = Fixture::new();
    for _ in 0..LOOKS {
        fixture.host.take_calls();
        fixture.look().unwrap();
        assert!(
            fixture
                .host
                .take_calls()
                .contains(&"session-open".to_string())
        );
    }
    let refused = fixture.look().unwrap_err();
    assert!(refused.contains("3 looks"), "{refused}");
    assert!(fixture.host.take_calls().is_empty());
}

#[test]
fn the_users_own_preview_is_looked_through_and_left_open() {
    let fixture = Fixture::new();
    std::fs::create_dir_all(fixture.stage().parent().unwrap()).unwrap();
    std::fs::write(fixture.stage(), "").unwrap();
    fixture.host.playing(&fixture.stage());
    fixture.look().unwrap();
    let calls = fixture.host.take_calls();
    assert!(!calls.contains(&"session-open".to_string()), "{calls:?}");
    assert_eq!(calls.last().unwrap(), "camera-set", "their view is back");
    fixture.looks.release(TASK, &fixture.host.sessions());
    assert!(fixture.host.is_open());
}

#[test]
fn a_look_waits_for_another_session_then_gives_up() {
    let fixture = Fixture::new();
    fixture
        .host
        .playing(&fixture.project.join("assets/app.jsonl"));
    assert_eq!(fixture.look().unwrap_err(), PLAYING);
    assert!(fixture.host.is_open());
    std::thread::scope(|scope| {
        let looking = scope.spawn(|| fixture.look_for(Duration::from_secs(60), &[View::Top]));
        // The look has seen the session before it closes.
        fixture.host.take_calls();
        while !fixture
            .host
            .host()
            .calls
            .contains(&"session-status".to_string())
        {
            std::thread::yield_now();
        }
        fixture.host.host().open = None;
        assert_eq!(looking.join().unwrap().unwrap().pictures.len(), 1);
    });
    fixture.stopping.store(true, Ordering::Relaxed);
    assert_eq!(fixture.look().unwrap_err(), STOPPED);
}

#[test]
fn a_task_with_nothing_to_frame_sees_the_view_as_it_stands() {
    let fixture = Fixture::new();
    fixture.host.host().blank = true;
    let look = fixture.look().unwrap();
    assert!(look.text.contains("no shape of its own"), "{}", look.text);
    assert_eq!(look.pictures.len(), 1);
}

// The user's preview takes the session while a look draws in it.
#[test]
fn a_look_the_users_preview_cuts_short_is_not_counted() {
    let fixture = Fixture::new();
    for _ in 0..=LOOKS {
        let (looks, host) = (fixture.looks.clone(), fixture.host.clone());
        let stage = fixture.stage();
        fixture.host.host().framing = Some(Box::new(move || {
            looks.give_way(&host.sessions()).unwrap();
            host.playing(&stage);
        }));
        assert_eq!(fixture.look().unwrap_err(), CUT);
        assert!(fixture.host.is_open(), "the preview is the user's");
        assert!(
            !fixture
                .host
                .take_calls()
                .contains(&"screenshot".to_string())
        );
        fixture.host.host().open = None;
    }
    for _ in 0..LOOKS {
        fixture.look().unwrap();
    }
    assert!(fixture.look().unwrap_err().contains("3 looks"));
}
