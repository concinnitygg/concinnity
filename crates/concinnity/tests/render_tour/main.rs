//! End to end: the built `concinnity` binary's editor over a world that turns
//! on every optional render feature, driven through its debug verbs. Each
//! quality toggle and knob is stepped through a full cycle of its options,
//! every view mode is shown, every show flag is turned off and back on, the
//! window is presented in each mode the host allows and resized, shaders and
//! assets are reloaded before and after their files change, every verb that
//! needs no arguments is called, and frames are captured along the way. The
//! verbs and their choices come from the app's own `tools/list`, so a new one
//! joins the tour as it is added.
//!
//! The editor runs in its own process, in a temp project holding the world, so
//! it starts from default settings and the ones it persists stay there. Under
//! `cargo llvm-cov` the profile it writes on exit is merged, so the renderer
//! it drives counts toward coverage. Any error the app logs along the way,
//! the graphics validation layer's included, fails the tour. A host that can
//! open no window or renderer skips the test.

mod app;
mod files;
mod world;

use concinnity_engine::settings::levels::GRAPHICS_QUALITY;
use concinnity_engine::settings::{self, QualityPreset, SettingKey};
use concinnity_testing::TempTree;
use serde_json::{Value, json};

use app::{App, Startup, args, choices, logged_errors, takes_no_arguments};
use files::Version;

// Frames drawn before the tour starts, and between its steps.
const WARMUP_FRAMES: u64 = 30;
const STEP_FRAMES: u64 = 3;
// Window sizes the tour resizes through, ending at the world's own.
const WINDOW_SIZES: [(u32, u32); 3] = [(800, 600), (1600, 900), (1280, 720)];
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
// Distinct logged errors a failure lists.
const REPORTED_ERRORS: usize = 8;
// Verbs the tour calls in its own steps, or not at all.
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

#[test]
fn every_debug_verb_drives_the_editor_over_every_render_feature_on_gpu() {
    // A tour on Metal hung the host's GPU and with it the whole display, so
    // macOS skips it until a run there is verified safe.
    if cfg!(target_os = "macos") {
        eprintln!("[skip] the render tour does not run on macOS");
        return;
    }
    let _lease = concinnity_testing::gpu_lease();
    let project = TempTree::new();
    let world = world::write(&project);
    let app = match App::start(project.path(), world.file, WARMUP_FRAMES, &world.marker) {
        Ok(app) => app,
        Err(Startup::NoRenderer(why)) => {
            eprintln!("[skip] no window platform or GPU on this host: {why}");
            return;
        }
        Err(Startup::Failed(why)) => panic!("the editor did not start: {why}"),
    };

    let mut tour = Tour {
        app: &app,
        project: &project,
        shots: project.dir("shots"),
        failures: Vec::new(),
        stopped: false,
    };
    tour.run();
    let failures = tour.failures;
    let tour_log = (!failures.is_empty()).then(|| app.with_log(&failures.join("\n")));
    let shutdown = app.shut_down();
    let errors = shutdown
        .as_deref()
        .map_or_else(|_| Vec::new(), logged_errors);
    let shutdown = shutdown.err();

    match (tour_log, shutdown) {
        (None, None) => {}
        (Some(tour), None) => panic!("{tour}"),
        (None, Some(shutdown)) => panic!("the editor did not shut down cleanly: {shutdown}"),
        (Some(tour), Some(shutdown)) => {
            panic!("{tour}\nand the editor did not shut down cleanly: {shutdown}")
        }
    }
    assert!(
        errors.is_empty(),
        "the editor logged {} distinct errors:\n{}",
        errors.len(),
        errors
            .iter()
            .take(REPORTED_ERRORS)
            .map(|e| if e.key == e.message {
                format!("{}x {}", e.count, e.message)
            } else {
                format!("{}x [{}] {}", e.count, e.key, e.message)
            })
            .collect::<Vec<_>>()
            .join("\n")
    );
}

// One pass over the verbs, collecting what failed rather than stopping at it.
struct Tour<'a> {
    app: &'a App,
    project: &'a TempTree,
    shots: std::path::PathBuf,
    failures: Vec<String>,
    // Set once the app stops answering or drawing, after which nothing is called.
    stopped: bool,
}

impl Tour<'_> {
    fn run(&mut self) {
        let verbs = match self.app.verbs() {
            Ok(verbs) => verbs,
            Err(e) => {
                self.failures.push(e);
                return;
            }
        };
        let mut choices_of = |name: &str, param: &str| {
            let found = verbs
                .iter()
                .find(|v| v["name"] == name)
                .map_or_else(Vec::new, |v| choices(v, param));
            if found.is_empty() {
                self.failures
                    .push(format!("{name} lists no `{param}` choices"));
            }
            found
        };
        let settings = choices_of("quality-set", "setting");
        let modes = choices_of("view-set", "mode");
        let flags = choices_of("show-set", "flag");
        let window_modes = choices_of("window-mode", "mode");
        for name in STEPPED {
            if !verbs.iter().any(|v| v["name"] == name) {
                self.failures
                    .push(format!("the app serves no `{name}` verb"));
            }
        }

        self.screenshot("start");
        self.cycle_quality(&settings);
        for mode in &modes {
            self.step("view-set", &args(&[("mode", mode)]));
        }
        self.step("view-set", &args(&[("mode", "lit")]));
        // Off first, so the rest of the tour draws with every pass and overlay on.
        for state in ["off", "on"] {
            for flag in &flags {
                self.step("show-set", &args(&[("flag", flag), ("state", state)]));
            }
            self.screenshot(&format!("shown-{state}"));
        }
        // Windowed last, so the sizes after it apply to a desktop window.
        let presented = window_modes
            .iter()
            .map(String::as_str)
            .filter(|m| *m != WINDOWED && !UNPRESENTED.contains(m));
        for mode in presented.chain([WINDOWED]) {
            self.step("window-mode", &args(&[("mode", mode)]));
            self.screenshot(&format!("mode-{mode}"));
        }
        for (width, height) in WINDOW_SIZES {
            self.step("window-size", &json!({"width": width, "height": height}));
            self.screenshot(&format!("size-{width}x{height}"));
        }
        self.step("reload-shaders", &json!({}));
        self.reload("reload");
        files::write(self.project, Version::Edited);
        self.reload("reload-edited");
        let burst = self.shots.to_string_lossy().into_owned();
        self.step("screenshot-burst", &json!({"dir": burst, "count": 4}));

        for v in &verbs {
            let name = v["name"].as_str().unwrap_or_default();
            if !STEPPED.contains(&name) && takes_no_arguments(v) {
                self.step(name, &json!({}));
            }
        }
        self.screenshot("end");
    }

    // Step each setting a full cycle of its options, so it ends where it
    // started. The preset, first in the list, then goes on from its default to
    // ultra, so the rest of the tour draws with every feature the host allows;
    // the toggle and knob steps after it leave it `Custom` under that ceiling.
    fn cycle_quality(&mut self, names: &[String]) {
        for name in names {
            let Some(key) = SettingKey::parse(name) else {
                self.failures
                    .push(format!("quality-set offers unknown '{name}'"));
                continue;
            };
            let mut steps = settings::options(key).map_or(0, <[&str]>::len);
            if key == SettingKey::GraphicsQuality {
                steps += GRAPHICS_QUALITY.index_of(QualityPreset::Ultra)
                    - GRAPHICS_QUALITY.index_of(QualityPreset::Auto);
            }
            self.step_setting(name, steps);
            if key == SettingKey::GraphicsQuality {
                self.expect_preset(QualityPreset::Ultra);
            }
            self.screenshot(&format!("quality-{name}"));
        }
    }

    fn expect_preset(&mut self, want: QualityPreset) {
        match self.app.call("state", &json!({})) {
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
        if self.stopped || steps == 0 {
            return;
        }
        let setting = args(&[("setting", name)]);
        match self.app.call("quality-set", &setting) {
            Err(e) if e.contains(DISABLED) => return,
            Err(e) => self.failures.push(e),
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
        if !self.stopped
            && let Err(e) = self.app.until_reloaded()
        {
            self.failures.push(e);
        }
        self.screenshot(shot);
    }

    fn screenshot(&mut self, name: &str) {
        let path = self.shots.join(format!("{name}.png"));
        self.step("screenshot", &json!({"path": path.to_string_lossy()}));
    }

    // Call a verb, then let frames draw with its change.
    fn step(&mut self, name: &str, arguments: &Value) {
        if self.stopped {
            return;
        }
        if let Err(e) = self.app.call(name, arguments) {
            self.failures.push(e);
        }
        self.settle(name);
    }

    fn settle(&mut self, after: &str) {
        if let Err(e) = self.app.settle(STEP_FRAMES) {
            self.failures.push(format!("after {after}: {e}"));
            self.stopped = true;
        }
    }
}
