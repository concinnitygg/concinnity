//! The `cn run` / `cn bench` paths: a file named with `-f` compiled fully in
//! memory and hot-reloaded, or the project's application cooked and its blobs
//! played back.

mod choices;
mod replacement;

use choices::choices;
pub(crate) use replacement::Replacement;

use concinnity_cook::authoring::world::WorldJsonlAsset;
use concinnity_core::platform::Platform;
use concinnity_engine::ecs::World;
use concinnity_engine::launch::{AppChoices, LaunchArgs, LaunchRequest, Preferences};
use concinnity_host::store::paths::StateTree;
use concinnity_runtime::Runtime;
use concinnity_runtime::runloop::RunEnd;

use crate::build_status::Verbosity;
use crate::frame_hook::FrameHook;
use crate::hot_reload::{BuiltFrom, HotReloadDriver};
use crate::project::Target;
use crate::status::Reporter;
use std::path::{Path, PathBuf};

/// Where a run's assets come from.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RunSource {
    /// The named file, compiled in memory.
    Named(PathBuf),
    /// The blobs a cook left in the project's `data/`, with no application to
    /// cook.
    Cooked,
    /// The project's application, cooked into `data/` before it plays.
    CookFirst(PathBuf),
}

impl RunSource {
    /// What `target` names in the open project `tree`.
    pub(crate) fn find(target: Target<'_>, tree: &StateTree) -> std::io::Result<Self> {
        Self::of(
            target,
            concinnity_host::store::blob::primary_in(&tree.data_dir()).is_file(),
        )
    }

    // An application always cooks first, so the run plays what it says. Blobs
    // play as they are only when there is no application to cook them from.
    fn of(target: Target<'_>, cooked: bool) -> std::io::Result<Self> {
        match target.find()? {
            Some(path) if target.file.is_some() => Ok(Self::Named(path)),
            Some(path) => Ok(Self::CookFirst(path)),
            None if cooked => Ok(Self::Cooked),
            None => Err(crate::project::no_application()),
        }
    }

    /// The .jsonl file behind the run, if there is one.
    pub(crate) fn file(&self) -> Option<&Path> {
        match self {
            Self::Named(path) | Self::CookFirst(path) => Some(path),
            Self::Cooked => None,
        }
    }

    /// `tree` for a run of this source, which keeps its saves apart from those
    /// of the project's other files.
    pub(crate) fn tree(&self, tree: &StateTree) -> StateTree {
        crate::project::tree_running(tree, self.file())
    }

    /// A runtime holding this source's world, cooked first when it is an
    /// application, and ready to start. The cook reports its stages to
    /// `status`.
    pub(crate) fn load(
        &self,
        launch: LaunchRequest,
        tree: &StateTree,
        status: &Reporter,
    ) -> std::io::Result<Runtime> {
        if let Self::Named(path) = self {
            return interpreted(launch, tree, path);
        }
        let built_from = self.cook(status)?;
        cooked(launch, tree, built_from)
    }

    /// Cook the application, when this source is one, reporting its stages to
    /// `status`. Returns the expanded entries it cooked.
    pub(crate) fn cook(&self, status: &Reporter) -> std::io::Result<Option<Vec<WorldJsonlAsset>>> {
        match self {
            Self::CookFirst(path) => {
                crate::authoring::build_world_file_as(path, path, Verbosity::Normal, status)
                    .map(Some)
            }
            Self::Named(_) | Self::Cooked => Ok(None),
        }
    }
}

/// A runtime holding the world the project in `tree` last cooked, ready to
/// start, with the entries that cook built it from when they are known, for a
/// dev session's reload to diff saves against.
pub(crate) fn cooked(
    launch: LaunchRequest,
    tree: &StateTree,
    built_from: Option<Vec<WorldJsonlAsset>>,
) -> std::io::Result<Runtime> {
    let mut runtime = Runtime::new().in_project(tree.clone()).with_launch(launch);
    runtime.load_blob()?;
    match built_from {
        Some(assets) => track(runtime.world_mut(), assets),
        None => runtime.world_mut().insert_resource(AppChoices::ALL),
    }
    Ok(runtime)
}

/// Leave in `world`, not yet started, the expanded entries it was built from:
/// what a dev session's reload diffs saves against, and which of the person's
/// defaults they choose over.
pub(crate) fn track(world: &mut World, assets: Vec<WorldJsonlAsset>) {
    world.insert_resource(choices(&assets));
    world.insert_resource(BuiltFrom(assets));
}

/// Fix the graphics API this process renders with: the launch's, else the
/// player's settings-menu choice in `tree`, else the `preferred` one. A `fresh`
/// session takes that choice too but leaves its trial as it is, since it stores
/// no setting that could end one. Runs before anything cooks or probes the device, so an application's shaders are
/// built for the API that draws them.
pub(crate) fn select_graphics_api(
    args: &LaunchArgs,
    preferred: Option<Platform>,
    tree: &StateTree,
    fresh: bool,
) {
    match args.graphics_api {
        Some(api) => {
            concinnity_runtime::platform::select(Some(api));
        }
        None if fresh => {
            let planned = concinnity_runtime::platform::planned(None, Some(tree), preferred);
            concinnity_runtime::platform::select(Some(planned));
        }
        None => {
            concinnity_runtime::platform::select_persisted(Some(tree), preferred);
        }
    }
}

/// `cn run` and `cn bench`: run the file `-f` names, compiled in memory and
/// reloaded as its files change, else cook the project's application and play
/// its blobs, else play the blobs already in place. Fails too when a benchmark
/// could not write its report.
///
/// # Errors
///
/// When there is nothing to run, it does not cook, or the run fails.
pub fn run_app(
    target: Target<'_>,
    args: LaunchArgs,
    preferences: Preferences,
    tree: &StateTree,
) -> std::io::Result<()> {
    play(target, args, preferences, tree)?;
    concinnity_runtime::report_error().map_or(Ok(()), |e| Err(std::io::Error::other(e)))
}

fn play(
    target: Target<'_>,
    args: LaunchArgs,
    preferences: Preferences,
    tree: &StateTree,
) -> std::io::Result<()> {
    crate::project::prepare(tree)?;
    select_graphics_api(&args, preferences.graphics_api, tree, false);
    let source = RunSource::find(target, tree)?;
    let tree = &source.tree(tree);
    if let RunSource::Named(path) = &source {
        let launch = dev_launch(args, preferences);
        concinnity_runtime::install_logging(launch.args.quiet);
        let reload = HotReloadDriver::new().with_world_path(path);
        let runtime = interpreted(launch, tree, path)?;
        return start_app(runtime, Some(Box::new(reload))).map(drop);
    }
    // Blobs with no source say nothing of what their app chose.
    let app = source
        .cook(&Reporter::none())?
        .map_or(AppChoices::ALL, |assets| choices(&assets));
    let launch = LaunchRequest {
        dev_loop: false,
        args,
        preferences: preferences.under(app),
    };
    concinnity_runtime::run(tree, launch)
}

/// What a run under the dev tools asks of the runtime: the dev loop, unless it
/// benchmarks, so a benchmark measures the app's own frames however it is
/// started.
pub(crate) fn dev_launch(args: LaunchArgs, preferences: Preferences) -> LaunchRequest {
    LaunchRequest {
        dev_loop: !args.benchmarks(),
        args,
        preferences,
    }
}

// A runtime over the file at `path`, compiled fully in memory -- shaders,
// meshes, textures, and all -- with no blob files read or written.
fn interpreted(launch: LaunchRequest, tree: &StateTree, path: &Path) -> std::io::Result<Runtime> {
    let mut runtime = Runtime::new().in_project(tree.clone()).with_launch(launch);
    let (mut world, assets) = crate::authoring::build_world_and_assets(path).map_err(|e| {
        tracing::error!("Could not build {}: {e}", path.display());
        e
    })?;
    track(&mut world, assets);
    *runtime.world_mut() = world;
    Ok(runtime)
}

// Shared startup and loop entry once the Runtime's world is populated. The
// runtime is dropped, with its systems, GPU resources and window, before this
// returns how the run ended. The world loop itself (and the platform event-pump +
// window activation) is the shared `concinnity_runtime::runloop` driver; the
// interpreted path's only addition is ticking the frame hook each frame.
pub(crate) fn start_app(
    #[cfg_attr(
        not(target_os = "macos"),
        expect(unused_mut, reason = "only macOS resolves the render mode here")
    )]
    mut runtime: Runtime,
    mut hook: Option<Box<dyn FrameHook>>,
) -> std::io::Result<RunEnd> {
    let shutdown = runtime.shutdown_token();
    let _interrupts = concinnity_runtime::cancel_on_interrupt(shutdown.clone());

    // Hand the shutdown token to the hook so a caller can request a clean exit
    // (the `shutdown` verb). No-op when no hook is present.
    if let Some(hook) = hook.as_mut() {
        hook.attach_shutdown(shutdown);
    }

    // Resolved before `start()`, which is where the columns the resolution
    // reads are drained. The runtime caches it, so `start()` publishes this
    // same answer. Only the macOS path branches on it.
    #[cfg(target_os = "macos")]
    let renders = runtime.render_mode().renders();
    #[cfg(not(target_os = "macos"))]
    let renders = false;

    // On macOS, NSApplication is a per-process singleton. Activate it before
    // the first NSWindow is created. The process keeps its Dock icon until it
    // exits: handing it back mid-process leaves a stale icon in the Dock.
    #[cfg(target_os = "macos")]
    if renders {
        concinnity_runtime::runloop::activate_app_macos();
    }

    run_world(runtime, hook, renders)
}

// Start `runtime` and loop it to its end, pumping the platform's events when
// `pump_events`. The runtime is dropped before this returns.
fn run_world(
    mut runtime: Runtime,
    mut hook: Option<Box<dyn FrameHook>>,
    pump_events: bool,
) -> std::io::Result<RunEnd> {
    if let Err(e) = runtime.start() {
        // Returned rather than exiting the process, so the world's systems
        // (and the GPU resources they hold) still drop on the way out.
        tracing::error!("failed to start app: {e}");
        return Err(std::io::Error::other(format!("failed to start app: {e}")));
    }

    // The interpreted path ticks its hook each frame before the world step,
    // and swaps in a world the hook hands over to restart with.
    let on_tick = |runtime: &mut Runtime| {
        let Some(hook) = hook.as_deref_mut() else {
            return;
        };
        hook.tick(runtime.world_mut());
        if let Some(replacement) = hook.take_replacement()
            && let Err(e) = replacement.install(runtime)
        {
            // No world is left to run.
            tracing::error!("world reload: {e}, so the run ends");
            runtime.shutdown_token().cancel();
        }
    };

    Ok(concinnity_runtime::runloop::run_loop(
        &mut runtime,
        pump_events,
        on_tick,
    ))
}

#[cfg(test)]
mod tests {
    use concinnity_engine::launch::LaunchCommand;

    use super::*;

    #[test]
    fn only_a_benchmark_runs_outside_the_dev_loop() {
        assert!(dev_launch(LaunchArgs::NONE, Preferences::default()).dev_loop);
        let bench = LaunchArgs {
            command: LaunchCommand::Bench,
            ..LaunchArgs::NONE
        };
        assert!(!dev_launch(bench, Preferences::default()).dev_loop);
    }

    // A fresh session stores no setting, so a trial it began would never end and
    // the next launch would drop the player's choice.
    #[test]
    fn a_fresh_session_leaves_the_trial_of_a_new_graphics_api_alone() {
        use concinnity_engine::settings::{GraphicsApiTrial, StoredSettings};

        crate::test_support::own_process();
        let dir = concinnity_testing::TempTree::new();
        let tree = StateTree::at(dir.path());
        let mut settings = StoredSettings::default();
        settings.graphics.graphics_api = Some(Platform::WebGpu);
        settings.graphics.graphics_api_trial = Some(GraphicsApiTrial::Untried);
        concinnity_host::store::cbor::write(&tree.settings_path(), &settings).unwrap();
        let before = std::fs::read(tree.settings_path()).unwrap();

        select_graphics_api(&LaunchArgs::NONE, None, &tree, true);
        assert!(concinnity_runtime::platform::chosen().is_some());
        assert_eq!(std::fs::read(tree.settings_path()).unwrap(), before);
    }

    // A named file compiles in memory; an application cooks before it plays,
    // even over existing blobs; blobs play as they are only with no
    // application to cook, and with neither the run reports the missing one.
    #[test]
    fn a_run_is_named_cooked_first_or_cooked() {
        crate::test_support::own_process();
        let dir = concinnity_testing::TempTree::new();
        crate::project::open_at(dir.path());
        let file = dir.path().join("scene.jsonl");
        std::fs::write(&file, "").unwrap();
        let named = file.to_string_lossy().into_owned();
        let none = (
            RunSource::of(Target::default(), true).unwrap(),
            RunSource::of(Target::default(), false).unwrap_err().kind(),
        );
        let app = dir.write("app.jsonl", "[\"AppConfig\"]\n");
        let sources = [
            RunSource::of(Target::file(&named), false).unwrap(),
            RunSource::of(Target::default(), true).unwrap(),
        ];
        crate::test_support::isolate_state_dir();

        assert_eq!(none, (RunSource::Cooked, std::io::ErrorKind::NotFound));
        assert_eq!(sources, [RunSource::Named(file), RunSource::CookFirst(app)]);
    }
}
