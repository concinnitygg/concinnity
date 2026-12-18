//! A worker's look at its own work: the task's stage drawn in a session of
//! its own, or in one the user has open on it, framed from a few sides and
//! sent back as pictures. A session a look opened stays for the task's next
//! look and closes with the task, or when another task's look needs the
//! session; one anybody else opened is never closed. Tasks running at once
//! look one at a time.

use std::collections::HashSet;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use concinnity_engine::bake::texture::downscale_rgba;
use concinnity_host::scratch::Scratch;
use serde_json::{Value, json};

use super::claim::Claim;
use super::sessions::Sessions;
use super::stage::{self, Stage};

/// How many looks one task gets.
pub(super) const LOOKS: u32 = 3;

/// How long a look waits for another session to close.
pub(super) const WAIT: Duration = Duration::from_mins(1);

/// The size of the pictures, which is the window's.
const WIDTH: u32 = 768;
const HEIGHT: u32 = 432;

// How often a look that waits asks whether the session has closed.
const POLL: Duration = Duration::from_millis(500);

// Frames drawn before a picture, for the exposure, the temporal passes and
// anything still loading to settle.
const SETTLE: u64 = 32;

// Frames drawn at once, and how often, while a save reaches a session.
const RELOAD_FRAMES: u64 = 4;
const RELOAD_TRIES: u32 = 100;

// How many names of what is framed are listed.
const NAMED: usize = 12;

const PLAYING: &str = "the user is playing; carry on without looking";
const STOPPED: &str = "the prompt is stopping";
const OVER: &str = "the task has ended";
const CUT: &str = "the user opened a preview, which ended this look; it does not count toward your looks, so carry on and look again later";

/// A side to look at the work from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::api) enum View {
    Front,
    ThreeQuarter,
    Top,
}

impl View {
    /// Every view, in the order a look takes them.
    pub(super) const ALL: [Self; 3] = [Self::Front, Self::ThreeQuarter, Self::Top];

    /// The views a look takes when it names none.
    pub(super) const USUAL: [Self; 2] = [Self::Front, Self::ThreeQuarter];

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Front => "front",
            Self::ThreeQuarter => "three-quarter",
            Self::Top => "top",
        }
    }

    // The yaw and pitch it looks along.
    fn angles(self) -> (f32, f32) {
        match self {
            Self::Front => (0.0, -0.15),
            Self::ThreeQuarter => (0.75, -0.45),
            Self::Top => (0.0, -1.5),
        }
    }
}

/// What a look saw: its pictures as PNG files, and what they show.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::api) struct Look {
    pub(super) text: String,
    pub(super) pictures: Vec<Vec<u8>>,
}

/// The looks each running task has taken, and the session one opened.
#[derive(Clone, Default)]
pub(super) struct Looks(Arc<Shared>);

#[derive(Default)]
struct Shared {
    tasks: Mutex<Vec<Looking>>,
    // Held through a look, so looks take turns at the one session.
    turn: Mutex<()>,
}

struct Looking {
    task: String,
    taken: u32,
    // The world of the session a look opened, while it is open.
    opened: Option<PathBuf>,
    // Whether the user's preview took the place of the look under way.
    cut: bool,
}

impl Looks {
    /// Task `task` is over: close the session its looks opened, without
    /// waiting for it.
    pub(super) fn release(&self, task: &str, sessions: &Sessions) {
        let ended = {
            let mut tasks = self.lock();
            let at = tasks.iter().position(|looking| looking.task == task);
            at.map(|at| tasks.remove(at))
        };
        if let Some(world) = ended.and_then(|looking| looking.opened) {
            let close = sessions.clone();
            sessions.send("session-status", json!({}), move |status| {
                if status.is_ok_and(|status| on(&status, &world) && status["look"] == true) {
                    close.send("session-close", json!({}), drop);
                }
            });
        }
    }

    /// Close the session a look opened, if one is open, so the user can open
    /// one.
    pub(super) fn give_way(&self, sessions: &Sessions) -> Result<(), String> {
        let status = sessions.ask("session-status", json!({}))?;
        if status["open"] != true || status["look"] != true {
            return Ok(());
        }
        for looking in self.lock().iter_mut().filter(|l| l.opened.is_some()) {
            looking.opened = None;
            looking.cut = true;
        }
        sessions.ask("session-close", json!({})).map(drop)
    }

    // Start a look of `task`, unless it has had them all.
    fn begin(&self, task: &str) -> Result<(), String> {
        let mut tasks = self.lock();
        let at = if let Some(at) = tasks.iter().position(|l| l.task == task) {
            at
        } else {
            tasks.push(Looking {
                task: task.to_string(),
                taken: 0,
                opened: None,
                cut: false,
            });
            tasks.len() - 1
        };
        let looking = &mut tasks[at];
        if looking.taken >= LOOKS {
            return Err(format!(
                "a task gets {LOOKS} looks, and this one has had them; finish from what you saw"
            ));
        }
        looking.cut = false;
        Ok(())
    }

    // Run `change` on `task`'s looks, unless it has ended.
    fn of<T>(&self, task: &str, change: impl FnOnce(&mut Looking) -> T) -> Option<T> {
        self.lock()
            .iter_mut()
            .find(|looking| looking.task == task)
            .map(change)
    }

    // Whether the session `status` describes is one another task than `task`
    // opened for its looks, which it then no longer holds.
    fn take_from_others(&self, task: &str, status: &Value) -> bool {
        if status["look"] != true {
            return false;
        }
        self.lock()
            .iter_mut()
            .filter(|looking| looking.task != task)
            .find(|looking| {
                looking
                    .opened
                    .as_deref()
                    .is_some_and(|world| on(status, world))
            })
            .is_some_and(|looking| looking.opened.take().is_some())
    }

    // Wait for the looks' turn at the session.
    fn turn(&self) -> MutexGuard<'_, ()> {
        self.0.turn.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock(&self) -> MutexGuard<'_, Vec<Looking>> {
        self.0.tasks.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

// How a look holds the session it draws in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Held {
    // It was opened for this task's looks, on the files as they are now.
    Own,
    // Someone else has it open on the stage.
    Shared,
}

/// One task's look.
pub(super) struct Looker<'a> {
    pub(super) sessions: &'a Sessions,
    pub(super) looks: &'a Looks,
    /// The project.
    pub(super) root: &'a Path,
    pub(super) task: &'a str,
    /// Set once the prompt is stopping.
    pub(super) stopping: &'a AtomicBool,
    /// How long it waits for another session to close.
    pub(super) wait: Duration,
}

impl Looker<'_> {
    /// Look at what the task holding `claim` has made, from `views`.
    ///
    /// # Errors
    ///
    /// When the task has had its looks, its stage does not open, or someone
    /// plays something else for longer than a look waits.
    pub(super) fn look(&self, claim: &Claim, views: &[View]) -> Result<Look, String> {
        self.looks.begin(self.task)?;
        let _turn = self.looks.turn();
        let stage = stage::prepare(self.root, claim)?;
        let held = self.hold(&stage).map_err(|e| self.unless_cut(e))?;
        let look = match held {
            Held::Own => self.draw(&stage, views),
            Held::Shared => self.draw_shared(&stage, views),
        };
        // One the user's preview cut short is not the task's to pay for.
        if look.is_err() && self.cut() {
            return Err(CUT.to_string());
        }
        self.looks
            .of(self.task, |looking| looking.taken += 1)
            .ok_or(OVER)?;
        look
    }

    // Why a look failed: the user's preview if it took the session, else `why`.
    fn unless_cut(&self, why: String) -> String {
        if self.cut() { CUT.to_string() } else { why }
    }

    // Whether the user's preview took the session this look drew in.
    fn cut(&self) -> bool {
        self.looks.of(self.task, |looking| looking.cut) == Some(true)
    }

    // Draw `stage` in the session someone else has open on it.
    fn draw_shared(&self, stage: &Stage, views: &[View]) -> Result<Look, String> {
        self.settle_saves()?;
        // Whoever opened it gets the view they had back.
        let before = self.sessions.ask("camera-get", json!({}));
        let look = self.draw(stage, views);
        if let Ok(pose) = before {
            let back = json!({
                "position": pose["position"], "yaw": pose["yaw"], "pitch": pose["pitch"],
            });
            if let Err(e) = self.sessions.ask("camera-set", back) {
                tracing::warn!("the preview's camera could not be put back: {e}");
            }
        }
        look
    }

    // Get hold of a session on `stage`: the one open on it, or a new one once
    // no other is open.
    fn hold(&self, stage: &Stage) -> Result<Held, String> {
        let world = self.root.join(&stage.file);
        let deadline = Instant::now() + self.wait;
        loop {
            if self.stopping.load(Ordering::Relaxed) {
                return Err(STOPPED.to_string());
            }
            let status = self.sessions.ask("session-status", json!({}))?;
            let opened = self
                .looks
                .of(self.task, |looking| looking.opened.take())
                .ok_or(OVER)?;
            let own = opened.filter(|opened| on(&status, opened) && status["look"] == true);
            // Its own, or one another task's looks opened, which only a look
            // uses and which is not in use while this look has the turn.
            if own.is_some() || self.looks.take_from_others(self.task, &status) {
                // A new world is drawn from the files as they are, and one
                // that no longer loads says why.
                self.sessions.ask("session-close", json!({}))?;
                return self.open(stage, &world);
            }
            if status["open"] != true {
                match self.open(stage, &world) {
                    Ok(held) => return Ok(held),
                    // Someone else got in first: theirs is waited for.
                    Err(e) => {
                        let now = self.sessions.ask("session-status", json!({}))?;
                        if now["open"] != true {
                            return Err(e);
                        }
                    }
                }
            } else if on(&status, &world) {
                return Ok(Held::Shared);
            }
            if Instant::now() >= deadline {
                return Err(PLAYING.to_string());
            }
            std::thread::sleep(POLL.min(self.wait));
        }
    }

    // Open `stage` to draw only when asked, for the task's looks.
    fn open(&self, stage: &Stage, world: &Path) -> Result<Held, String> {
        let asked = json!({
            "project": self.root,
            "file": stage.file,
            "width": WIDTH,
            "height": HEIGHT,
            "window_mode": "windowed",
        });
        self.sessions
            .open_look(asked)
            .map_err(|e| format!("the preview did not open: {e}"))?;
        let noted = self.looks.of(self.task, |looking| {
            looking.opened = Some(world.to_path_buf());
        });
        if noted.is_none() {
            // The task ended while it opened, so nothing else closes it.
            self.sessions.ask("session-close", json!({}))?;
            return Err(OVER.to_string());
        }
        Ok(Held::Own)
    }

    // Bring a session that was open already up to the files as they are.
    fn settle_saves(&self) -> Result<(), String> {
        self.sessions.ask("reload-assets", json!({}))?;
        for _ in 0..RELOAD_TRIES {
            self.step(RELOAD_FRAMES)?;
            if self.sessions.ask("state", json!({}))?["reloading"] != true {
                break;
            }
        }
        Ok(())
    }

    fn step(&self, frames: u64) -> Result<(), String> {
        self.sessions
            .ask("session-step", json!({ "frames": frames }))
            .map(drop)
    }

    // A picture from each of `views`, or the stage as it stands when nothing
    // of the task's draws.
    fn draw(&self, stage: &Stage, views: &[View]) -> Result<Look, String> {
        let mut pictures = Vec::new();
        let mut framed = Vec::new();
        for view in views {
            self.uncut()?;
            let (yaw, pitch) = view.angles();
            let asked = json!({ "names": stage.names, "yaw": yaw, "pitch": pitch });
            match self.sessions.ask("camera-frame", asked) {
                Ok(reply) => framed = strings(&reply["framed"]),
                Err(why) => {
                    return Ok(Look {
                        text: format!(
                            "What your task holds has no shape of its own to frame ({why}), as a light or a setting has none; this is the view as it stands."
                        ),
                        pictures: vec![self.picture()?],
                    });
                }
            }
            pictures.push(self.picture()?);
        }
        let from: Vec<&str> = views.iter().map(|view| view.name()).collect();
        let place = if stage.alone {
            "on a stage with a floor and a sky of its own"
        } else {
            "in the whole application"
        };
        Ok(Look {
            text: format!(
                "Framed {} {place}, from: {}.",
                listed(&framed),
                from.join(", ")
            ),
            pictures,
        })
    }

    // Nothing more is asked of the session once it is the user's.
    fn uncut(&self) -> Result<(), String> {
        if self.cut() {
            return Err(CUT.to_string());
        }
        Ok(())
    }

    // The next frame, as a PNG no larger than a look's.
    fn picture(&self) -> Result<Vec<u8>, String> {
        self.uncut()?;
        self.step(SETTLE)?;
        let file = Scratch::file("look.png");
        self.sessions
            .ask("screenshot", json!({ "path": file.path() }))?;
        let shot = std::fs::read(file.path())
            .map_err(|e| format!("the picture could not be read: {e}"))?;
        shrink(&shot)
    }
}

// Whether `status` is of a session open on `world`.
fn on(status: &Value, world: &Path) -> bool {
    let real = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    status["open"] == true
        && status["world"]
            .as_str()
            .is_some_and(|open| real(Path::new(open)) == real(world))
}

fn strings(list: &Value) -> Vec<String> {
    let items = list.as_array().into_iter().flatten();
    items
        .filter_map(|v| Some(v.as_str()?.to_string()))
        .collect()
}

// The first of `names`, each once, and how many more there are.
fn listed(names: &[String]) -> String {
    let mut seen = HashSet::new();
    let names: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|name| seen.insert(*name))
        .collect();
    let shown = names[..names.len().min(NAMED)].join(", ");
    match names.len().saturating_sub(NAMED) {
        0 => shown,
        more => format!("{shown} and {more} more"),
    }
}

// The PNG `bytes`, no wider than a look's pictures: a window on a dense
// display draws more pixels than it was asked for.
fn shrink(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let bad = |e: &dyn std::fmt::Display| format!("the picture could not be read: {e}");
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::ALPHA | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| bad(&e))?;
    let size = reader.output_buffer_size().ok_or_else(|| bad(&"size"))?;
    let mut pixels = vec![0; size];
    let info = reader.next_frame(&mut pixels).map_err(|e| bad(&e))?;
    if info.width.max(info.height) <= WIDTH || info.color_type != png::ColorType::Rgba {
        return Ok(bytes.to_vec());
    }
    let (width, height, pixels) = downscale_rgba(info.width, info.height, pixels, WIDTH);
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .and_then(|mut writer| writer.write_image_data(&pixels))
        .map_err(|e| bad(&e))?;
    Ok(out)
}

#[cfg(test)]
pub(super) mod tests;
