//! A worker's look at its own work: the task's stage drawn in a session of
//! its own, or in one the user has open on it, framed from a few sides and
//! sent back as pictures. A look that asks for the opening view, and every
//! look of a prompt's polish task, draws the whole application instead, first
//! as it starts, through its own camera, and then framed without its HUD and
//! screens, so a menu it opens on does not cover its world. A session a look
//! opened stays for the task's next look and closes with the task, or when
//! another task's look needs the session; one anybody else opened is never
//! closed. Tasks running at once look one at a time. Whenever a look opens the
//! whole application, how it starts is kept as the picture on its card.
//!
//!   play  a worker's play of the whole application

mod play;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use concinnity_host::scratch::Scratch;
use serde_json::{Value, json};

use super::claim::Claim;
use super::sessions::Sessions;
use super::stage::{self, Stage};
use crate::api::console::apps;
use crate::api::picture;
use crate::project::Layout;

pub(in crate::api) use play::Play;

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

const PLAYING: &str = "the user is playing; carry on without it";
const STOPPED: &str = "the prompt is stopping";
const OVER: &str = "the task has ended";

// What the opening view shows, in a session opened for the look and in one
// the user has open.
const OPENING: &str = "The whole application as it starts, through its own camera.";
const OPENING_SHARED: &str =
    "The whole application through its own camera, where the user has it now.";

// What the opening view says of an application that declares no camera.
const NO_CAMERA: &str = "The whole application, which declares no Camera3D: its world is drawn from a view nobody chose, not through a camera of its own.";

// What the framed views of the whole application leave out.
const BARE: &str = "in the whole application, drawn without its HUD and screens, which only the opening view shows";

/// A side to look at the work from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::api) enum View {
    /// The whole application as it starts, through its own camera.
    Opening,
    Front,
    ThreeQuarter,
    Top,
}

impl View {
    /// Every view, in the order a look takes them.
    pub(super) const ALL: [Self; 4] = [Self::Opening, Self::Front, Self::ThreeQuarter, Self::Top];

    /// The views a look at a stage takes when it names none.
    pub(super) const USUAL: [Self; 2] = [Self::Front, Self::ThreeQuarter];

    /// The view a look at the whole application takes when it names none.
    pub(super) const WHOLE: [Self; 1] = [Self::Opening];

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Opening => "opening",
            Self::Front => "front",
            Self::ThreeQuarter => "three-quarter",
            Self::Top => "top",
        }
    }

    // The yaw and pitch it frames the work along, none for the view that
    // leaves the camera where the application put it.
    fn angles(self) -> Option<(f32, f32)> {
        match self {
            Self::Opening => None,
            Self::Front => Some((0.0, -0.15)),
            Self::ThreeQuarter => Some((0.75, -0.45)),
            Self::Top => Some((0.0, -1.5)),
        }
    }
}

/// What a look saw: its pictures as PNG files, and what they show.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::api) struct Look {
    pub(super) text: String,
    pub(super) pictures: Vec<Vec<u8>>,
}

/// The looks and plays each running task has taken, and the session one opened.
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
    played: u32,
    // The world of the session a look opened, while it is open.
    opened: Option<PathBuf>,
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

    // Start a look or a play of `task`, unless `spent` says why it has had them
    // all.
    fn begin(
        &self,
        task: &str,
        spent: impl FnOnce(&Looking) -> Option<String>,
    ) -> Result<(), String> {
        let mut tasks = self.lock();
        if let Some(looking) = tasks.iter().find(|l| l.task == task) {
            return spent(looking).map_or(Ok(()), Err);
        }
        tasks.push(Looking {
            task: task.to_string(),
            taken: 0,
            played: 0,
            opened: None,
        });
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
    pub(super) at: &'a Layout,
    /// The file of the application its prompt is about, when it names one.
    pub(super) app: Option<&'a str>,
    pub(super) task: &'a str,
    /// Whether its looks are at the whole application, as the polish task's
    /// are, whatever views they name.
    pub(super) whole: bool,
    /// Set once the prompt is stopping.
    pub(super) stopping: &'a AtomicBool,
    /// How long it waits for another session to close.
    pub(super) wait: Duration,
}

impl Looker<'_> {
    /// Look at what the task holding `claim` has made, from `views`, or
    /// from the usual ones when it names none.
    ///
    /// # Errors
    ///
    /// When the task has had its looks, its stage does not open, or someone
    /// plays something else for longer than a look waits.
    pub(super) fn look(&self, claim: &Claim, views: &[View]) -> Result<Look, String> {
        self.looks.begin(self.task, |looking| {
            (looking.taken >= LOOKS).then(|| {
                format!(
                    "a task gets {LOOKS} looks, and this one has had them; finish from what you saw"
                )
            })
        })?;
        let _turn = self.looks.turn();
        let whole = self.whole || views.contains(&View::Opening);
        let usual: &[View] = if whole { &View::WHOLE } else { &View::USUAL };
        let views = if views.is_empty() { usual } else { views };
        let stage = stage::prepare(self.at, self.app, claim, whole)?;
        let held = self.hold(&stage, true)?;
        let look = match held {
            Held::Own => self.draw(&stage, held, views),
            Held::Shared => self.draw_shared(&stage, views),
        };
        self.looks
            .of(self.task, |looking| looking.taken += 1)
            .ok_or(OVER)?;
        look
    }

    // Draw `stage` in the session someone else has open on it.
    fn draw_shared(&self, stage: &Stage, views: &[View]) -> Result<Look, String> {
        self.settle_saves()?;
        // Whoever opened it gets the view they had back.
        let before = self.sessions.ask("camera-get", json!({}));
        let look = self.draw(stage, Held::Shared, views);
        if let Ok(pose) = before {
            let back = json!({
                "position": pose["position"], "yaw": pose["yaw"], "pitch": pose["pitch"],
            });
            if let Err(e) = self.sessions.ask("camera-set", back) {
                tracing::warn!(
                    "the camera of the session a look shared could not be put back: {e}"
                );
            }
        }
        look
    }

    // Get hold of a session on `stage`: when it `shares`, the one someone else
    // has open on it, or a new one once no other is open.
    fn hold(&self, stage: &Stage, shares: bool) -> Result<Held, String> {
        let world = self.at.root().join(&stage.file);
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
            } else if shares && on(&status, &world) {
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
            "project": self.at.root(),
            "file": stage.file,
            "width": WIDTH,
            "height": HEIGHT,
            "window_mode": "windowed",
            // The world steps the same time a frame however fast it draws.
            "vsync": false,
        });
        self.sessions
            .open_look(asked)
            .map_err(|e| format!("it did not open: {e}"))?;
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

    // A picture from each of `views`, the opening one first, or the stage as
    // it stands when nothing of the task's draws.
    fn draw(&self, stage: &Stage, held: Held, views: &[View]) -> Result<Look, String> {
        // Only a session opened for this look is where the application starts.
        let opening = if held == Held::Own && !stage.alone {
            Some(self.card(stage)?)
        } else {
            None
        };
        let mut pictures = Vec::new();
        let mut text = Vec::new();
        let mut framed = Vec::new();
        let mut from = Vec::new();
        for view in views {
            let Some((yaw, pitch)) = view.angles() else {
                text.push(match held {
                    _ if !stage.camera => NO_CAMERA.to_string(),
                    Held::Own => OPENING.to_string(),
                    Held::Shared => OPENING_SHARED.to_string(),
                });
                pictures.push(match &opening {
                    Some(opening) => opening.clone(),
                    None => self.picture(true)?,
                });
                continue;
            };
            let asked = json!({ "names": stage.names, "yaw": yaw, "pitch": pitch });
            match self.sessions.ask("camera-frame", asked) {
                Ok(reply) => framed = strings(&reply["framed"]),
                Err(why) => {
                    let shown = if pictures.is_empty() {
                        pictures.push(self.picture(true)?);
                        "; this is the view as it stands"
                    } else {
                        ""
                    };
                    text.push(format!(
                        "What your task holds has no shape of its own to frame ({why}), as a light or a setting has none{shown}."
                    ));
                    break;
                }
            }
            from.push(view.name());
            // A screen the application opens on would cover its world.
            pictures.push(self.picture(stage.alone)?);
        }
        if !from.is_empty() {
            let place = if stage.alone {
                "on a stage with a floor and a sky of its own"
            } else {
                BARE
            };
            text.push(format!(
                "Framed {} {place}, from: {}.",
                listed(&framed),
                from.join(", ")
            ));
        }
        Ok(Look {
            text: text.join(" "),
            pictures,
        })
    }

    // The application `stage` opens, as it starts, kept as its card's picture.
    // One that cannot be kept is still the look's. It is kept while the task's
    // end waits, or not at all once it has ended, so none is left behind by a
    // task whose changes are put back after.
    fn card(&self, stage: &Stage) -> Result<Vec<u8>, String> {
        let shot = self.shot(true)?;
        let keep = |_: &mut Looking| apps::keep_look(self.at.root(), &stage.file, &shot);
        if let Err(e) = self.looks.of(self.task, keep).ok_or(OVER)? {
            tracing::warn!("a look was not kept as a picture: {e}");
        }
        picture::shrink(&shot, WIDTH)
    }

    // The next frame, as a PNG no larger than a look's, with the HUD and the
    // screens in it when `ui`.
    fn picture(&self, ui: bool) -> Result<Vec<u8>, String> {
        picture::shrink(&self.shot(ui)?, WIDTH)
    }

    // As [`Self::picture`], as large as the session's window drew it.
    fn shot(&self, ui: bool) -> Result<Vec<u8>, String> {
        self.step(SETTLE)?;
        let file = Scratch::file("look.png");
        self.sessions
            .ask("screenshot", json!({ "path": file.path(), "ui": ui }))?;
        std::fs::read(file.path()).map_err(|e| format!("the picture could not be read: {e}"))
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

#[cfg(test)]
pub(super) mod tests;
