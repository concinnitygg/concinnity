use std::io::Cursor;
use std::sync::atomic::AtomicU32;

use concinnity_testing::{TempTree, fixtures};
use serde_json::Map;

use super::*;
use crate::api::transport::server::{Executor, Reply};
use crate::api::transport::tools::call_result;
use crate::api::verbs::play::RESTARTED;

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
    // Whether each picture was asked for with the UI in it.
    shots: Vec<bool>,
    // The looks of the task that ends once a picture is drawn.
    ends: Option<Looks>,
    // Whether a save starts the application again in every play.
    restarts: bool,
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
                host.shots.push(arguments["ui"] == true);
                Ok(json!({}))
            }
            "play" if host.restarts => Err(RESTARTED.to_string()),
            "play" => {
                for picture in arguments["pictures"].as_array().unwrap() {
                    let png = fixtures::png::solid(WIDTH * 2, HEIGHT * 2, [40, 80, 120, 255]);
                    std::fs::write(picture["path"].as_str().unwrap(), png).unwrap();
                }
                Ok(json!({ "samples": [{ "at": 0.0 }], "asked": arguments.get("inputs") }))
            }
            _ => Ok(json!({})),
        }
    }
}

impl Executor for FakeHost {
    fn call(&self, name: &str, arguments: Map<String, Value>, reply: Reply) {
        let answer = self.answer(name, &arguments);
        let ends = (name == "screenshot").then(|| self.host().ends.take());
        if let Some(looks) = ends.flatten() {
            looks.release(TASK, &self.sessions());
        }
        reply.send(call_result(answer));
    }
}

struct Fixture {
    project: TempTree,
    host: FakeHost,
    looks: Looks,
    // Whether its looks are a polish task's.
    whole: bool,
    stopping: AtomicBool,
}

impl Fixture {
    fn new() -> Self {
        let project = TempTree::new();
        project.write(
            "assets/app.jsonl",
            "[\"AppConfig\",{\"name\":\"arena\"}]\n[\"Camera3D\",{\"$id\":\"eye\"}]\n[\"Include\",{\"path\":\"areas/market/market.jsonl\"}]\n",
        );
        project.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\"}]\n",
        );
        Self {
            project,
            host: FakeHost::default(),
            looks: Looks::default(),
            whole: false,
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
        self.with(task, wait, |looker| looker.look(&claim, views))
    }

    fn play(&self, wait: Duration, asked: Value) -> Result<Look, String> {
        let play = serde_json::from_value(asked).unwrap();
        self.with(TASK, wait, |looker| looker.play(&Claim::default(), play))
    }

    fn with<T>(&self, task: &str, wait: Duration, see: impl FnOnce(&Looker<'_>) -> T) -> T {
        see(&Looker {
            sessions: &self.host.sessions(),
            looks: &self.looks,
            root: self.project.path(),
            app: None,
            task,
            whole: self.whole,
            stopping: &self.stopping,
            wait,
        })
    }

    fn look(&self) -> Result<Look, String> {
        self.look_for(Duration::ZERO, &[])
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
fn a_session_open_on_the_stage_is_looked_through_and_left_open() {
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

#[test]
fn the_opening_view_is_the_whole_application_before_anything_is_framed() {
    let fixture = Fixture::new();
    let look = fixture
        .look_for(Duration::ZERO, &[View::Opening, View::Top])
        .unwrap();
    assert_eq!(
        look.text,
        format!("{OPENING} Framed market.stall {BARE}, from: top.")
    );
    assert_eq!(look.pictures.len(), 2);
    // A menu the application opens on is in the opening picture alone.
    assert_eq!(fixture.host.host().shots, [true, false]);
    let calls = fixture.host.take_calls();
    let shot = calls.iter().position(|call| call == "screenshot").unwrap();
    let framed = calls
        .iter()
        .position(|call| call == "camera-frame")
        .unwrap();
    assert!(shot < framed, "{calls:?}");
    assert!(
        !fixture.stage().exists(),
        "the application is opened as it is"
    );
    // In a session the user has open on it, it is where they are.
    fixture.looks.release(TASK, &fixture.host.sessions());
    fixture
        .host
        .playing(&fixture.project.join("assets/app.jsonl"));
    let look = fixture.look_for(Duration::ZERO, &[View::Opening]).unwrap();
    assert_eq!(look.text, OPENING_SHARED);
    // One that declares no camera is not said to be seen through its own.
    fixture.project.write(
        "assets/app.jsonl",
        "[\"AppConfig\",{\"name\":\"arena\"}]\n[\"Include\",{\"path\":\"areas/market/market.jsonl\"}]\n",
    );
    let look = fixture.look_for(Duration::ZERO, &[View::Opening]).unwrap();
    assert_eq!(look.text, NO_CAMERA);
}

#[test]
fn a_polish_tasks_look_is_the_opening_view_unless_it_names_others() {
    let fixture = Fixture {
        whole: true,
        ..Fixture::new()
    };
    let look = fixture.look_for(Duration::ZERO, &[]).unwrap();
    assert_eq!(look.text, OPENING);
    assert_eq!(look.pictures.len(), 1);
    let look = fixture.look_for(Duration::ZERO, &[View::Front]).unwrap();
    assert!(
        look.text.contains("in the whole application"),
        "{}",
        look.text
    );
    // Nothing to frame leaves the opening picture as the one shown.
    fixture.host.host().blank = true;
    let look = fixture
        .look_for(Duration::ZERO, &[View::Opening, View::Front])
        .unwrap();
    assert_eq!(look.pictures.len(), 1);
    assert!(
        look.text.starts_with(OPENING) && look.text.ends_with("has none."),
        "{}",
        look.text
    );
}

#[test]
fn a_look_that_opens_the_whole_application_keeps_how_it_starts_as_its_picture() {
    let fixture = Fixture::new();
    // Whether a picture was kept, taken away so the next look's is told from it.
    let kept = |fixture: &Fixture| {
        let list = std::fs::read_dir(fixture.project.join(".concinnity/thumbnails"));
        let picture = list
            .into_iter()
            .flatten()
            .flatten()
            .map(|file| file.path())
            .find(|file| file.extension().is_some_and(|kind| kind == "png"));
        picture.is_some_and(|picture| std::fs::remove_file(picture).is_ok())
    };
    fixture.look().unwrap();
    assert!(!kept(&fixture), "a stage is not the application");
    fixture.look_for(Duration::ZERO, &[View::Opening]).unwrap();
    assert!(kept(&fixture));
    // One that frames its work alone passes the opening view on the way.
    fixture.host.take_calls();
    let whole = Fixture {
        whole: true,
        ..fixture
    };
    let look = whole.look_for(Duration::ZERO, &[View::Front]).unwrap();
    assert_eq!(look.pictures.len(), 1);
    assert!(kept(&whole));
    let calls = whole.host.take_calls();
    let shot = calls.iter().position(|call| call == "screenshot").unwrap();
    let framed = calls
        .iter()
        .position(|call| call == "camera-frame")
        .unwrap();
    assert!(shot < framed, "{calls:?}");
}

#[test]
fn a_look_in_someone_elses_session_keeps_no_picture() {
    let fixture = Fixture::new();
    fixture
        .host
        .playing(&fixture.project.join("assets/app.jsonl"));
    fixture.look_for(Duration::ZERO, &[View::Opening]).unwrap();
    assert!(!fixture.project.join(".concinnity/thumbnails").exists());
}

// What the task changed is put back once it has ended, so a picture of it kept
// after that would stay on the card.
#[test]
fn a_look_whose_task_ends_as_it_draws_keeps_no_picture() {
    let fixture = Fixture::new();
    fixture.host.host().ends = Some(fixture.looks.clone());
    let ended = fixture.look_for(Duration::ZERO, &[View::Opening]);
    assert_eq!(ended.unwrap_err(), OVER);
    assert!(!fixture.project.join(".concinnity/thumbnails").exists());
    assert!(!fixture.host.is_open());
}

// A play opens the whole application afresh, even right after a look, and
// answers with what it read and a picture for each moment.
#[test]
fn a_play_starts_the_whole_application_afresh() {
    let fixture = Fixture::new();
    fixture.look_for(Duration::ZERO, &[View::Opening]).unwrap();
    fixture.host.take_calls();
    let asked = json!({
        "seconds": 2.0, "inputs": [{ "key": "Space" }], "pictures": [0.5, 2.0],
    });
    let played = fixture.play(Duration::ZERO, asked).unwrap();
    assert_eq!(
        fixture.host.take_calls(),
        ["session-close", "session-open", "play"]
    );
    let read: Value = serde_json::from_str(&played.text).unwrap();
    assert_eq!(read["asked"], json!([{ "key": "Space" }]));
    assert_eq!(read["pictures"], json!([0.5, 2.0]));
    assert_eq!(played.pictures.len(), 2);
    let world = fixture.project.path().join("assets/app.jsonl");
    assert!(on(fixture.host.host().open.as_ref().unwrap(), &world));

    fixture.looks.release(TASK, &fixture.host.sessions());
    assert!(!fixture.host.is_open());
}

// A look shares the session the user has open; a play would press its keys.
#[test]
fn a_play_never_takes_the_users_session() {
    let fixture = Fixture::new();
    fixture
        .host
        .playing(&fixture.project.path().join("assets/app.jsonl"));
    let refused = fixture.play(Duration::ZERO, json!({ "seconds": 1.0 }));
    assert_eq!(refused, Err(PLAYING.to_string()));
    assert!(fixture.host.take_calls().is_empty());
}

#[test]
fn a_task_has_its_plays_beside_its_looks() {
    let fixture = Fixture::new();
    let play = || fixture.play(Duration::ZERO, json!({ "seconds": 1.0 }));
    let refused = (0..20).find_map(|_| play().err()).unwrap();
    assert!(refused.starts_with("a task gets 8 plays"), "{refused}");
    assert!(fixture.look().is_ok());
}

// Plays asked for at once wait for each other, and none slips past the count.
#[test]
fn plays_asked_for_at_once_keep_to_the_count() {
    let fixture = Fixture::new();
    let ran = AtomicU32::new(0);
    std::thread::scope(|scope| {
        for _ in 0..20 {
            scope.spawn(|| {
                let played = fixture.play(Duration::ZERO, json!({ "seconds": 1.0 }));
                ran.fetch_add(u32::from(played.is_ok()), Ordering::Relaxed);
            });
        }
    });
    assert_eq!(ran.into_inner(), 8);
}

// Only what others stop is given back: the user's own session, and a save that
// starts the application again.
#[test]
fn a_play_that_others_stop_is_given_back() {
    let fixture = Fixture::new();
    let play = || fixture.play(Duration::ZERO, json!({ "seconds": 1.0 }));
    fixture.host.playing(Path::new("elsewhere.jsonl"));
    for _ in 0..20 {
        assert_eq!(play(), Err(PLAYING.to_string()));
    }
    fixture.host.host().open = None;
    fixture.host.host().restarts = true;
    for _ in 0..20 {
        assert_eq!(play(), Err(RESTARTED.to_string()));
    }
    fixture.host.host().restarts = false;
    assert!(play().is_ok());

    std::fs::remove_file(fixture.project.path().join("assets/app.jsonl")).unwrap();
    let refused = (0..20)
        .map(|_| play().unwrap_err())
        .find(|e| e.starts_with("a task gets 8 plays"));
    assert!(refused.is_some(), "one that does not open is counted");
}
