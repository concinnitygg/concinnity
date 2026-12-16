//! An application cooked on a worker while a window on this thread shows its
//! progress, then opened in that window.

use std::io;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use concinnity_cook::authoring::world::WorldJsonlAsset;
use concinnity_engine::launch::LaunchRequest;
use concinnity_host::store::paths::StateTree;
use concinnity_host::thread::asset_id;
use concinnity_runtime::{LoadingWindow, Runtime};

use crate::run::RunSource;
use crate::status::{Reporter, Status};

// Why an open ended when its window was closed before the world opened in it.
const CLOSED: &str = "the window was closed before the world opened";

const TITLE: &str = "Concinnity";

// The shortest a frame of the screen takes, so a window that does not wait on
// the display still draws at a modest rate.
const FRAME: Duration = Duration::from_millis(16);

/// Cook `source` while a window shows how far along it is, then build its
/// runtime with the window handed to it. With no window to show, it cooks as
/// an open without one does.
pub(super) fn load(
    source: &RunSource,
    launch: LaunchRequest,
    tree: &StateTree,
    status: &Reporter,
) -> io::Result<Runtime> {
    // The window's shaders warm from the project's cache, as the world's do once
    // it starts.
    concinnity_host::store::cache::anchor(tree.runtime_cache_path());
    let Some(window) = LoadingWindow::open(TITLE) else {
        return source.load(launch, tree, status);
    };
    let progress = Progress::new("Preparing");
    let reporter = status.also(progress.sink());
    let (mut window, cooked) = match cook_showing(window, &progress, || source.cook(&reporter)) {
        Outcome::Cooked { screen, result } => (screen, result),
        Outcome::Closed => return Err(io::Error::other(CLOSED)),
    };
    let built = cooked.and_then(|built_from| open(&mut window, built_from, launch, tree));
    match built {
        Ok(mut runtime) => {
            if window.hand_to(&mut runtime) {
                Ok(runtime)
            } else {
                Err(io::Error::other(CLOSED))
            }
        }
        Err(e) => {
            // Told first, since the window then waits for the player to
            // dismiss it.
            let message = e.to_string();
            status.failed(&message);
            window.fail(&message);
            Err(e)
        }
    }
}

// Open the world the cook wrote, with the entries it cooked. Loading it blocks
// this thread, so `screen` says so first.
fn open(
    screen: &mut impl Screen,
    built_from: Option<Vec<WorldJsonlAsset>>,
    launch: LaunchRequest,
    tree: &StateTree,
) -> io::Result<Runtime> {
    screen.draw("Starting", Some(1.0));
    crate::run::cooked(launch, tree, built_from)
}

// What the cook is drawn on.
trait Screen {
    // Draw one frame of `line` over `progress`; `false` once it is closed.
    fn draw(&mut self, line: &str, progress: Option<f32>) -> bool;
}

impl Screen for LoadingWindow {
    fn draw(&mut self, line: &str, progress: Option<f32>) -> bool {
        Self::draw(self, line, progress)
    }
}

// How a cook drawn on a screen ended.
enum Outcome<S, T> {
    // The cook ended with the screen still open.
    Cooked { screen: S, result: io::Result<T> },
    // The screen was closed first. It was dropped at once, and the cook then
    // ran to its end with its result discarded.
    Closed,
}

// The cook's latest line and how far along it is, shared between the worker
// that reports it and the thread that draws it.
#[derive(Clone)]
struct Progress(Arc<Mutex<(String, Option<f32>)>>);

impl Progress {
    fn new(line: &str) -> Self {
        Self(Arc::new(Mutex::new((line.to_string(), None))))
    }

    fn sink(&self) -> impl Fn(&Status<'_>) + Send + Sync + 'static {
        let shared = Arc::clone(&self.0);
        move |status| {
            let mut latest = shared.lock().unwrap_or_else(PoisonError::into_inner);
            latest.0.clear();
            latest.0.push_str(status.line);
            latest.1 = status.progress;
        }
    }

    // Copy the latest line into `line`, returning how far along it is.
    fn read_into(&self, line: &mut String) -> Option<f32> {
        let latest = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        line.clear();
        line.push_str(&latest.0);
        latest.1
    }
}

// Run `cook` on a worker, drawing `progress` on `screen` each frame until it
// ends. A cook that ends with the screen open leaves this thread resolving the
// names it interned, as a cook run here would.
fn cook_showing<S: Screen, T: Send>(
    mut screen: S,
    progress: &Progress,
    cook: impl FnOnce() -> io::Result<T> + Send,
) -> Outcome<S, T> {
    std::thread::scope(|scope| {
        let (wake, finished) = mpsc::channel::<()>();
        let worker = scope.spawn(move || {
            let cooked = (cook(), asset_id::current_tables());
            // Dropped however the cook ends, which wakes the drawing thread.
            drop(wake);
            cooked
        });
        let mut line = String::new();
        loop {
            let started = Instant::now();
            let fraction = progress.read_into(&mut line);
            if !screen.draw(&line, fraction) {
                drop(screen);
                // The cook still runs to its end; what it made is discarded.
                drop(join(worker));
                return Outcome::Closed;
            }
            let wait = FRAME.saturating_sub(started.elapsed());
            if finished.recv_timeout(wait) == Err(RecvTimeoutError::Disconnected) {
                break;
            }
        }
        let (result, tables) = join(worker);
        asset_id::adopt_tables(tables);
        Outcome::Cooked { screen, result }
    })
}

// Wait for the worker, passing on its panic.
fn join<T>(worker: std::thread::ScopedJoinHandle<'_, T>) -> T {
    match worker.join() {
        Ok(value) => value,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::hot_reload::BuiltFrom;

    // A screen that keeps every frame drawn, closes after `open_for` frames,
    // and says when it is dropped.
    struct Fake {
        frames: Vec<(String, Option<f32>)>,
        open_for: usize,
        dropped: Option<mpsc::Sender<()>>,
        // Told each line it draws.
        drew: Option<mpsc::Sender<String>>,
    }

    impl Fake {
        fn open_for(open_for: usize) -> Self {
            Self {
                frames: Vec::new(),
                open_for,
                dropped: None,
                drew: None,
            }
        }
    }

    impl Screen for Fake {
        fn draw(&mut self, line: &str, progress: Option<f32>) -> bool {
            if self.frames.len() >= self.open_for {
                return false;
            }
            self.frames.push((line.to_string(), progress));
            if let Some(drew) = &self.drew {
                drew.send(line.to_string()).ok();
            }
            true
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            if let Some(dropped) = self.dropped.take() {
                dropped.send(()).ok();
            }
        }
    }

    const WAIT: Duration = Duration::from_secs(30);

    #[test]
    fn a_cook_that_ends_hands_back_the_screen_and_its_result() {
        let progress = Progress::new("Preparing");
        let Outcome::Cooked { screen, result } =
            cook_showing(Fake::open_for(usize::MAX), &progress, || Ok(()))
        else {
            panic!("the screen stayed open");
        };
        assert!(result.is_ok());
        assert_eq!(screen.frames[0], ("Preparing".to_string(), None));
    }

    // The names the cook interned resolve here afterward, as they would had
    // the cook run on this thread.
    #[test]
    fn a_cooks_names_resolve_on_the_calling_thread() {
        let progress = Progress::new("Preparing");
        let outcome = cook_showing(Fake::open_for(usize::MAX), &progress, || {
            asset_id::begin_build();
            asset_id::intern_all(&["terrain", "sky"]);
            Ok(())
        });
        assert!(matches!(outcome, Outcome::Cooked { .. }));
        let sky = asset_id::lookup("sky").expect("the cook's name");
        assert_eq!(asset_id::name_of(sky).as_deref(), Some("sky"));
    }

    #[test]
    fn a_failed_cook_hands_back_its_error() {
        let progress = Progress::new("Preparing");
        let outcome = cook_showing(Fake::open_for(usize::MAX), &progress, || {
            Err::<(), _>(io::Error::other("no such mesh"))
        });
        let Outcome::Cooked { result, .. } = outcome else {
            panic!("the screen stayed open");
        };
        assert_eq!(result.unwrap_err().to_string(), "no such mesh");
    }

    // The screen draws what the cook last reported.
    #[test]
    fn the_screen_shows_the_cooks_latest_line() {
        let progress = Progress::new("Preparing");
        let reporter = Reporter::none().also(progress.sink());
        let (drew, drawn) = mpsc::channel();
        let mut screen = Fake::open_for(usize::MAX);
        screen.drew = Some(drew);
        let reporter = &reporter;
        let outcome = cook_showing(screen, &progress, move || {
            reporter.running("Compiling 1/2", Some(0.5));
            let shown = drawn.iter().any(|line| line == "Compiling 1/2");
            assert!(shown);
            Ok(())
        });
        let Outcome::Cooked { screen, result } = outcome else {
            panic!("the screen stayed open");
        };
        assert!(result.is_ok());
        assert!(
            screen
                .frames
                .contains(&("Compiling 1/2".to_string(), Some(0.5)))
        );
    }

    // Closing the screen drops it at once, and the open still waits for the
    // cook, so no cook outlives it.
    #[test]
    fn a_closed_screen_closes_at_once_and_waits_for_the_cook() {
        let progress = Progress::new("Preparing");
        let (dropped, screen_gone) = mpsc::channel();
        let mut screen = Fake::open_for(0);
        screen.dropped = Some(dropped);
        let finished = AtomicBool::new(false);
        let ended = &finished;
        let outcome = cook_showing(screen, &progress, move || {
            let gone = screen_gone.recv_timeout(WAIT).is_ok();
            ended.store(true, Ordering::SeqCst);
            assert!(gone, "the screen closed before the cook ended");
            Err::<(), _>(io::Error::other("discarded"))
        });
        assert!(matches!(outcome, Outcome::Closed));
        assert!(finished.load(Ordering::SeqCst));
    }

    #[test]
    #[should_panic(expected = "cook panicked")]
    fn a_cooks_panic_is_passed_on() {
        let progress = Progress::new("Preparing");
        let _ = cook_showing(
            Fake::open_for(usize::MAX),
            &progress,
            || -> io::Result<()> { panic!("cook panicked") },
        );
    }

    // The world a loading window opens carries the entries its cook built it
    // from, so the session's first save is diffed rather than restarting it.
    #[test]
    fn the_opened_world_carries_what_the_cook_built_it_from() {
        crate::test_support::isolate_state_dir();
        let tree = crate::project::require().unwrap();
        std::fs::write(
            tree.content_root().join("app.jsonl"),
            "[\"AppConfig\",{\"name\":\"tale\"}]\n[\"PhysicsConfig\",{\"$id\":\"phys\"}]\n",
        )
        .unwrap();
        let target = crate::command::Target {
            file: None,
            app: None,
        };
        let source = RunSource::find(target, &tree).unwrap();
        assert!(matches!(source, RunSource::CookFirst(_)));
        let built_from = source.cook(&Reporter::none()).unwrap();
        let mut screen = Fake::open_for(usize::MAX);
        let runtime = open(&mut screen, built_from, LaunchRequest::default(), &tree).unwrap();

        let built_from = runtime.world().resource::<BuiltFrom>().expect("tracked");
        assert!(built_from.0.iter().any(|asset| asset.id == "phys"));
        assert_eq!(screen.frames.last().map(|f| f.0.as_str()), Some("Starting"));
    }
}
