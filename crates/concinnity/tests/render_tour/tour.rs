//! The tour's cases, each one part of the pass over the session's verbs.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use concinnity::dev::Driver;
use concinnity_engine::settings::levels::GRAPHICS_QUALITY;
use concinnity_engine::settings::{self, QualityPreset, SettingKey};
use concinnity_testing::TempTree;
use concinnity_testing::suite::{CaseResult, Suite};
use serde_json::{Value, json};

use crate::files::{self, Version};
use crate::verbs::{args, choices, reads_only, takes_no_arguments};

// Frames drawn after each step.
const STEP_FRAMES: u64 = 3;
// How long a requested reload may take to land.
const RELOAD: Duration = Duration::from_secs(120);
// Window sizes the tour resizes through, ending at the world's own.
const WINDOW_SIZES: [(u32, u32); 3] = [(480, 320), (960, 540), (640, 360)];
// How far a captured frame's aspect may stray from its window's, for a display
// scale that rounds a side.
const ASPECT_TOLERANCE: f64 = 0.01;
// The window mode the tour starts and ends in.
const WINDOWED: &str = "windowed";
// Window modes the tour leaves out on this host. macOS's exclusive fullscreen
// moves the window to its own Space and can switch the display mode, taking
// over the host's whole display mid-test.
const UNPRESENTED: &[&str] = if cfg!(target_os = "macos") {
    &["fullscreen"]
} else {
    &[]
};
// How `quality-set` refuses a setting disabled in this run.
const DISABLED: &str = "is disabled in this run";
// Verbs the tour calls in its own cases, or not at all.
const STEPPED: [&str; 10] = [
    "quality-set",
    "window-size",
    "window-mode",
    "view-set",
    "show-set",
    "screenshot",
    "screenshot-burst",
    "reload-shaders",
    "reload-assets",
    "shutdown",
];

/// The session the cases drive, and what its verbs offer.
pub(crate) struct Tour<'a> {
    driver: &'a Driver,
    project: &'a TempTree,
    shots: PathBuf,
    verbs: Vec<Value>,
    // Set once the app stops drawing, after which every case is skipped.
    stopped: AtomicBool,
}

impl<'a> Tour<'a> {
    pub(crate) fn new(driver: &'a Driver, project: &'a TempTree) -> Self {
        Self {
            driver,
            project,
            shots: project.dir("shots"),
            verbs: driver.verbs(),
            stopped: AtomicBool::new(false),
        }
    }

    fn verb(&self, name: &str) -> Option<&Value> {
        self.verbs.iter().find(|v| v["name"] == name)
    }

    fn choices(&self, name: &str, param: &str) -> Vec<String> {
        self.verb(name).map_or_else(Vec::new, |v| choices(v, param))
    }
}

/// Every case, in the order the tour runs them: each stepped verb's pass, one
/// case for each remaining verb that takes no arguments, a last frame, and the
/// shutdown.
pub(crate) fn cases<'a>(tour: &Tour<'a>) -> Suite<'static, Tour<'a>> {
    let mut suite = Suite::new();
    suite
        .read("serves_every_stepped_verb", serves_every_stepped_verb)
        .write("steps_every_quality_setting", |tour| {
            Steps::of(tour).quality()
        })
        .write("shows_every_view_mode", |tour| Steps::of(tour).view_modes())
        .write("toggles_every_show_flag", |tour| {
            Steps::of(tour).show_flags()
        })
        .write("presents_every_window_mode", |tour| {
            Steps::of(tour).window_modes()
        })
        .write("resizes_the_window", |tour| Steps::of(tour).window_sizes())
        .write("reloads_shaders", |tour| {
            Steps::of(tour).run(|s| s.step("reload-shaders", &json!({})))
        })
        .write("reloads_assets", |tour| {
            Steps::of(tour).run(|s| s.reload("reload"))
        })
        .write("reloads_edited_assets", |tour| {
            Steps::of(tour).run(|s| {
                files::write(s.tour.project, Version::Edited);
                s.reload("reload-edited");
            })
        })
        .write("captures_a_screenshot_burst", |tour| {
            Steps::of(tour).run(|s| {
                let dir = s.tour.shots.to_string_lossy().into_owned();
                s.step("screenshot-burst", &json!({"dir": dir, "count": 4}));
            })
        });
    for verb in &tour.verbs {
        let Some(name) = verb["name"].as_str().map(str::to_owned) else {
            continue;
        };
        if STEPPED.contains(&name.as_str()) || !takes_no_arguments(verb) {
            continue;
        }
        let case = format!("calls_{}", name.replace('-', "_"));
        if reads_only(verb) {
            suite.read(case, move |tour| {
                Steps::of(tour).run(|s| s.call(&name, &json!({})))
            });
        } else {
            suite.write(case, move |tour| {
                Steps::of(tour).run(|s| s.step(&name, &json!({})))
            });
        }
    }
    suite
        .write("captures_the_last_frame", |tour| {
            Steps::of(tour).run(|s| {
                s.screenshot("end");
            })
        })
        .write("shuts_down", |tour| {
            Steps::of(tour).run(|s| {
                s.call("shutdown", &json!({}));
                if let Err(e) = s.tour.driver.until_stopped() {
                    s.failures.push(e);
                }
            })
        });
    suite
}

fn serves_every_stepped_verb(tour: &Tour<'_>) -> CaseResult {
    let mut failures: Vec<String> = STEPPED
        .iter()
        .filter(|name| tour.verb(name).is_none())
        .map(|name| format!("the app serves no `{name}` verb"))
        .collect();
    for (name, param) in [
        ("quality-set", "setting"),
        ("view-set", "mode"),
        ("show-set", "flag"),
        ("window-mode", "mode"),
    ] {
        if tour.choices(name, param).is_empty() {
            failures.push(format!("{name} lists no `{param}` choices"));
        }
    }
    verdict(&failures)
}

// Check that the PNG at `path` has the shape of a `width` by `height` window,
// whatever the display's scale.
fn has_aspect(path: &Path, width: u32, height: u32) -> Result<(), String> {
    let png = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let side = |at: usize| {
        png.get(at..at + 4)
            .and_then(|b| b.try_into().ok())
            .map(u32::from_be_bytes)
    };
    // The IHDR chunk leads every PNG, its width and height at bytes 16 and 20.
    let (Some(w), Some(h)) = (side(16), side(20)) else {
        return Err(format!("{} is no PNG", path.display()));
    };
    let shape = |w: u32, h: u32| f64::from(w) / f64::from(h.max(1));
    if (shape(w, h) / shape(width, height) - 1.0).abs() > ASPECT_TOLERANCE {
        return Err(format!("the window drew a {w}x{h} frame"));
    }
    Ok(())
}

fn verdict(failures: &[String]) -> CaseResult {
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}

// One case's steps, collecting what failed rather than stopping at it.
struct Steps<'t, 'a> {
    tour: &'t Tour<'a>,
    failures: Vec<String>,
}

impl<'t, 'a> Steps<'t, 'a> {
    fn of(tour: &'t Tour<'a>) -> Self {
        Self {
            tour,
            failures: Vec::new(),
        }
    }

    fn stopped(&self) -> bool {
        self.tour.stopped.load(Ordering::Relaxed)
    }

    // Run `steps`, unless an earlier case found the app stopped.
    fn run(mut self, steps: impl FnOnce(&mut Self)) -> CaseResult {
        if self.stopped() {
            return Err("skipped: the app stopped drawing in an earlier case".into());
        }
        steps(&mut self);
        verdict(&self.failures)
    }

    // Step each setting a full cycle of its options, so it ends where it
    // started. The preset, first in the list, then goes on from its default to
    // ultra, so the rest of the tour draws with every feature the host allows;
    // the toggle and knob steps after it leave it `Custom` under that ceiling.
    fn quality(self) -> CaseResult {
        let names = self.tour.choices("quality-set", "setting");
        self.run(|s| {
            s.screenshot("start");
            for name in &names {
                let Some(key) = SettingKey::parse(name) else {
                    s.failures
                        .push(format!("quality-set offers unknown '{name}'"));
                    continue;
                };
                let mut steps = settings::options(key).map_or(0, <[&str]>::len);
                if key == SettingKey::GraphicsQuality {
                    steps += GRAPHICS_QUALITY.index_of(QualityPreset::Ultra)
                        - GRAPHICS_QUALITY.index_of(QualityPreset::Auto);
                }
                s.step_setting(name, steps);
                if key == SettingKey::GraphicsQuality {
                    s.expect_preset(QualityPreset::Ultra);
                }
                s.screenshot(&format!("quality-{name}"));
            }
        })
    }

    fn view_modes(self) -> CaseResult {
        let modes = self.tour.choices("view-set", "mode");
        self.run(|s| {
            for mode in &modes {
                s.step("view-set", &args(&[("mode", mode)]));
            }
            s.step("view-set", &args(&[("mode", "lit")]));
        })
    }

    // Off first, so the rest of the tour draws with every pass and overlay on.
    fn show_flags(self) -> CaseResult {
        let flags = self.tour.choices("show-set", "flag");
        self.run(|s| {
            for state in ["off", "on"] {
                for flag in &flags {
                    s.step("show-set", &args(&[("flag", flag), ("state", state)]));
                }
                s.screenshot(&format!("shown-{state}"));
            }
        })
    }

    // Windowed last, so the sizes after it apply to a desktop window.
    fn window_modes(self) -> CaseResult {
        let modes = self.tour.choices("window-mode", "mode");
        self.run(|s| {
            let presented = modes
                .iter()
                .map(String::as_str)
                .filter(|m| *m != WINDOWED && !UNPRESENTED.contains(m));
            for mode in presented.chain([WINDOWED]) {
                s.step("window-mode", &args(&[("mode", mode)]));
                s.screenshot(&format!("mode-{mode}"));
            }
        })
    }

    fn window_sizes(self) -> CaseResult {
        self.run(|s| {
            for (width, height) in WINDOW_SIZES {
                s.step("window-size", &json!({"width": width, "height": height}));
                let shot = s.screenshot(&format!("size-{width}x{height}"));
                if !s.stopped()
                    && let Err(e) = has_aspect(&shot, width, height)
                {
                    s.failures
                        .push(format!("window-size {width}x{height}: {e}"));
                }
            }
        })
    }

    fn expect_preset(&mut self, want: QualityPreset) {
        match self.tour.driver.call("state", json!({})) {
            Ok(state) if state["quality_preset"] == want.name() => {}
            Ok(state) => self.failures.push(format!(
                "the preset is {} after stepping to {}",
                state["quality_preset"],
                want.name()
            )),
            Err(e) => self.failures.push(e),
        }
    }

    // A setting this device cannot provide is refused, and skipped.
    fn step_setting(&mut self, name: &str, steps: usize) {
        if self.stopped() || steps == 0 {
            return;
        }
        let setting = args(&[("setting", name)]);
        match self.tour.driver.call("quality-set", setting.clone()) {
            Err(e) if e.contains(DISABLED) => return,
            Err(e) => self.failures.push(format!("quality-set {setting}: {e}")),
            Ok(_) => {}
        }
        self.settle("quality-set");
        for _ in 1..steps {
            self.step("quality-set", &setting);
        }
    }

    // Reload every asset from disk, wait for the reload to land, and capture
    // the result.
    fn reload(&mut self, shot: &str) {
        self.step("reload-assets", &json!({}));
        if !self.stopped()
            && let Err(e) = self.until_reloaded()
        {
            self.failures.push(e);
        }
        self.screenshot(shot);
    }

    // Draw a frame at a time until no requested reload is still to land.
    fn until_reloaded(&self) -> Result<(), String> {
        let deadline = Instant::now() + RELOAD;
        loop {
            let state = self.tour.driver.call("state", json!({}))?;
            match state["reloading"].as_bool() {
                Some(false) => return Ok(()),
                Some(true) => {}
                None => return Err(format!("state reports no `reloading` flag: {state}")),
            }
            if Instant::now() >= deadline {
                return Err(format!("a reload was still landing after {RELOAD:?}"));
            }
            self.tour.driver.frames(1)?;
        }
    }

    fn screenshot(&mut self, name: &str) -> PathBuf {
        let path = self.tour.shots.join(format!("{name}.png"));
        self.step("screenshot", &json!({"path": path.to_string_lossy()}));
        path
    }

    // Call a verb, recording a refusal.
    fn call(&mut self, name: &str, arguments: &Value) {
        if let Err(e) = self.tour.driver.call(name, arguments.clone()) {
            self.failures.push(format!("{name} {arguments}: {e}"));
        }
    }

    // Call a verb, then let frames draw with its change.
    fn step(&mut self, name: &str, arguments: &Value) {
        if self.stopped() {
            return;
        }
        self.call(name, arguments);
        self.settle(name);
    }

    fn settle(&mut self, after: &str) {
        if let Err(e) = self.tour.driver.frames(STEP_FRAMES) {
            self.failures.push(format!("after {after}: {e}"));
            self.tour.stopped.store(true, Ordering::Relaxed);
        }
    }
}
