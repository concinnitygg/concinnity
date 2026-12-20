use super::*;
use concinnity_engine::budget::{MemoryBudget, ThreadBudget};
use concinnity_engine::components::{AppConfig, FramePriority};
use concinnity_engine::launch::Preferences;
use concinnity_engine::protocol::FrameRateCap;
use std::num::NonZeroU32;

fn thread_budget(runtime: &Runtime) -> ThreadBudget {
    *runtime.world().resource().expect("thread budget published")
}

fn memory_budget(runtime: &Runtime) -> MemoryBudget {
    *runtime.world().resource().expect("memory budget published")
}

// Starting the runtime publishes the thread + memory budgets as world resources,
// honoring an `AppConfig`'s overrides. A world with nothing to draw starts
// without building a GPU, so this exercises the budget install in isolation.
#[test]
fn start_publishes_budgets_honoring_app_config_limits() {
    let mut runtime = Runtime::new();
    runtime.world_mut().add_component(AppConfig {
        home: String::new(),
        max_memory_mb: 512,
        job_threads: 2,
        frame_priority: FramePriority::default(),
        headless: false,
    });
    runtime.start().unwrap();

    let threads = thread_budget(&runtime);
    assert_eq!(threads.job_threads, 2.min(threads.total_cores));

    let memory = memory_budget(&runtime);
    assert!(memory.overridden, "the AppConfig override is recorded");
    // 512 MiB is well under 85% of any test machine's RAM, so it passes through.
    assert_eq!(memory.budget_bytes, 512 * 1024 * 1024);
}

// A preferred limit holds over what the app asks for, and an app that asks for
// nothing is held to it too.
#[test]
fn a_preferred_limit_lowers_the_budgets() {
    for max_memory_mb in [0, 4096] {
        let mut runtime = Runtime::new().with_launch(LaunchRequest {
            preferences: Preferences {
                max_memory_mb: NonZeroU32::new(64),
                job_threads: NonZeroU32::new(1),
                ..Default::default()
            },
            ..Default::default()
        });
        runtime.world_mut().add_component(AppConfig {
            home: String::new(),
            max_memory_mb,
            job_threads: 0,
            frame_priority: FramePriority::default(),
            headless: false,
        });
        runtime.start().unwrap();
        assert_eq!(thread_budget(&runtime).job_threads, 1);
        let memory = memory_budget(&runtime);
        assert!(memory.limited);
        assert_eq!(memory.budget_mib(), 64);
    }
}

// With no AppConfig declared, the budgets are still published, computed
// from the host machine (no override).
#[test]
fn start_publishes_auto_budgets_without_an_app_config() {
    let mut runtime = Runtime::new();
    runtime.start().unwrap();

    let threads = thread_budget(&runtime);
    assert_eq!(
        threads.job_threads,
        threads.total_cores.saturating_sub(1).max(1)
    );
    let memory = memory_budget(&runtime);
    assert!(!memory.overridden);
    assert!(memory.budget_bytes > 0);
}

// Only a Created runtime starts, and a default-constructed one is Created. The
// second call is refused by the status guard rather than re-initing every
// system on the running world.
#[test]
fn start_twice_is_rejected() {
    let mut runtime = Runtime::default();
    runtime.start().expect("a Created runtime starts");
    assert!(matches!(runtime.start(), Err(WorldError::AlreadyStarted)));
}

// load_world swaps in a new world and resets to Created, so a started runtime
// can be started again on the new content (the runtime scene-load path).
#[test]
fn load_world_replaces_the_world_and_allows_a_restart() {
    let mut runtime = Runtime::new();
    runtime.start().unwrap();
    assert!(runtime.start().is_err(), "the runtime is Started");

    let mut world = World::new();
    world.add_component(AppConfig {
        home: String::new(),
        max_memory_mb: 256,
        job_threads: 1,
        frame_priority: FramePriority::default(),
        headless: false,
    });
    runtime.load_world(world);

    assert!(
        runtime.world().query::<AppConfig>().next().is_some(),
        "the loaded world replaced the empty one"
    );
    runtime.start().expect("the reset status permits a restart");
    // The restart budgeted against the new world's limits, not the old one's.
    let memory = memory_budget(&runtime);
    assert_eq!(memory.budget_bytes, 256 * 1024 * 1024);
}

// The launch request outlives a world swap: the editor's rebuild loads a new
// world into the same runtime and starts it again.
#[test]
fn the_launch_request_survives_a_world_load_and_restart() {
    let launch = LaunchRequest {
        dev_loop: true,
        ..Default::default()
    };
    let mut runtime = Runtime::new().with_launch(launch.clone());
    runtime.start().unwrap();
    assert_eq!(runtime.world().resource::<LaunchRequest>(), Some(&launch));

    runtime.load_world(World::new());
    assert_eq!(runtime.world().resource::<LaunchRequest>(), None);
    runtime.start().unwrap();
    assert_eq!(runtime.world().resource::<LaunchRequest>(), Some(&launch));
}

// A benchmark launch arms the world before its systems are built, so the
// report is scheduled; an ordinary one leaves a declared config inert.
#[test]
fn only_a_benchmark_launch_arms_the_world() {
    use concinnity_engine::benchmark::BenchmarkRun;
    use concinnity_engine::components::BenchmarkConfig;
    use concinnity_engine::launch::{LaunchArgs, LaunchCommand};

    let declared = || {
        let mut world = World::new();
        world.add_component(BenchmarkConfig {
            warmup_seconds: 1.0,
            ..Default::default()
        });
        world
    };
    let mut plain = Runtime::from_world(declared());
    plain.start().unwrap();
    assert!(plain.world().resource::<BenchmarkRun>().is_none());

    let mut benchmarked = Runtime::from_world(declared()).with_launch(LaunchRequest {
        args: LaunchArgs {
            command: LaunchCommand::Bench,
            ..LaunchArgs::NONE
        },
        ..Default::default()
    });
    benchmarked.start().unwrap();
    let run = benchmarked.world().resource::<BenchmarkRun>();
    assert_eq!(run.map(|r| r.config.warmup_seconds), Some(1.0));
}

// An app's own args, published on the world before start, replace the
// launch's and are what the run publishes.
#[test]
fn an_apps_args_replace_the_launchs() {
    use concinnity_engine::benchmark::BenchmarkRun;
    use concinnity_engine::launch::{LaunchArgs, LaunchCommand};

    let mut world = World::new();
    let args = LaunchArgs {
        command: LaunchCommand::Bench,
        limit_frames: Some(9),
        ..LaunchArgs::NONE
    };
    world.insert_resource(args.clone());
    let mut runtime = Runtime::from_world(world).with_launch(LaunchRequest {
        args: LaunchArgs {
            limit_frames: Some(1),
            ..LaunchArgs::NONE
        },
        ..Default::default()
    });
    runtime.start().unwrap();
    let launch = runtime.world().resource::<LaunchRequest>().cloned();
    assert_eq!(launch.map(|l| l.args), Some(args));
    assert!(runtime.world().resource::<LaunchArgs>().is_none());
    assert!(runtime.world().resource::<BenchmarkRun>().is_some());
}

// An app's own args replace the launch's whole, as `publish` takes them, so
// the API chosen before start is the one the run publishes.
#[test]
fn an_apps_args_choose_the_graphics_api_whole() {
    let launch = |api| LaunchRequest {
        args: LaunchArgs {
            graphics_api: api,
            ..LaunchArgs::NONE
        },
        ..Default::default()
    };
    let mut world = World::new();
    world.insert_resource(LaunchArgs {
        graphics_api: Some(Platform::Vulkan),
        ..LaunchArgs::NONE
    });
    let runtime = Runtime::from_world(world).with_launch(launch(Some(Platform::Metal)));
    assert_eq!(runtime.launch_graphics_api(), Some(Platform::Vulkan));
    let mut world = World::new();
    world.insert_resource(LaunchArgs::NONE);
    let runtime = Runtime::from_world(world).with_launch(launch(Some(Platform::Metal)));
    assert_eq!(runtime.launch_graphics_api(), None);
    let runtime = Runtime::from_world(World::new()).with_launch(launch(Some(Platform::DirectX)));
    assert_eq!(runtime.launch_graphics_api(), Some(Platform::DirectX));
    let runtime = Runtime::from_world(World::new());
    assert_eq!(runtime.launch_graphics_api(), None);
}

// from_world hands the runtime a world that is already populated, in the
// Created state so it can be started straight away.
#[test]
fn from_world_adopts_the_world_ready_to_start() {
    let mut world = World::new();
    world.add_component(AppConfig {
        home: String::new(),
        max_memory_mb: 128,
        job_threads: 1,
        frame_priority: FramePriority::default(),
        headless: false,
    });

    let mut runtime = Runtime::from_world(world);
    assert!(runtime.world().query::<AppConfig>().next().is_some());
    runtime.start().expect("an adopted world starts");
}

// A world's `home` splits the writable root off the tree the host built,
// leaving the content (and the blobs the runtime reads) where it was.
#[test]
fn an_app_config_home_moves_only_the_writable_root() {
    // Starting one with a tree anchors the process-wide runtime cache.
    concinnity_testing::own_process();
    let root = if cfg!(windows) {
        r"C:\apps\MyGame"
    } else {
        "/apps/MyGame"
    };
    let mut runtime = Runtime::new().in_tree(StateTree::at(root));
    runtime.world_mut().add_component(AppConfig {
        home: "state".to_string(),
        max_memory_mb: 0,
        job_threads: 0,
        frame_priority: FramePriority::default(),
        headless: false,
    });
    runtime.start().unwrap();

    let tree = runtime.state_tree().expect("the runtime kept its tree");
    assert_eq!(tree.content_root(), Path::new(root));
    assert_eq!(
        tree.saves_dir(),
        Path::new(root).join("state").join("saves")
    );
    assert_eq!(
        tree.data_dir(),
        Path::new(root).join("data"),
        "the world's home never moves what a build wrote"
    );
    assert_eq!(
        runtime.world().resource::<StateTree>(),
        Some(tree),
        "the systems are handed the same tree the runtime resolved"
    );
}

// A project may be anyone's, so its world writes nowhere else. An exported app
// may, whatever folder it names.
#[test]
fn only_a_projects_home_must_stay_in_it() {
    // Starting one with a tree anchors the process-wide runtime cache.
    concinnity_testing::own_process();
    let dir = concinnity_testing::TempTree::new();
    dir.write("arena/app.jsonl", "");
    dir.write("outside/kept", "");
    let tree = StateTree::at(dir.join("arena"));
    let absolute = dir.join("outside").to_str().unwrap().to_string();
    #[cfg(unix)]
    std::os::unix::fs::symlink("../outside", dir.join("arena/state")).unwrap();
    let linked = cfg!(unix).then(|| "state".to_string());
    let homes = [absolute, "../outside".to_string()];
    let holding = |home: &str, mut runtime: Runtime| {
        runtime.world_mut().add_component(AppConfig {
            home: home.to_string(),
            max_memory_mb: 0,
            job_threads: 0,
            frame_priority: FramePriority::default(),
            headless: false,
        });
        runtime
    };
    for home in homes.into_iter().chain(linked) {
        let refused = holding(&home, Runtime::new().in_project(tree.clone())).start();
        assert!(
            matches!(refused, Err(WorldError::HomeRefused { .. })),
            "{home}"
        );
        holding(&home, Runtime::new().in_tree(tree.clone()))
            .start()
            .unwrap();
    }
    holding("held", Runtime::new().in_project(tree))
        .start()
        .unwrap();
}

// A runtime with no tree touches no disk, and publishes nothing for the
// systems to read: a world runs, everything it would persist does nothing,
// including the runtime cache a previous one anchored.
#[test]
fn an_app_without_a_tree_publishes_none() {
    use concinnity_host::store::cache::{self, CacheEntryKind};

    concinnity_testing::own_process();
    let tmp = concinnity_testing::TempTree::new();
    cache::anchor(tmp.join("cache"));
    assert!(cache::store(CacheEntryKind::Shader, "k", b"v"));

    let mut runtime = Runtime::new();
    assert_eq!(runtime.primary_blob(), None);
    assert!(matches!(
        runtime.load_blob(),
        Err(StartupError::NoStateRoot)
    ));
    runtime.start().unwrap();
    assert!(runtime.world().resource::<StateTree>().is_none());
    assert!(
        !cache::store(CacheEntryKind::Shader, "k", b"v"),
        "the previous anchor no longer takes entries"
    );
    assert!(!cache::flush(), "nothing is left to write");
}

#[test]
fn a_tree_without_a_build_reports_its_primary_blob_missing() {
    let tmp = concinnity_testing::TempTree::new();
    let mut runtime = Runtime::new().in_tree(StateTree::at(tmp.path()));
    let primary = runtime.primary_blob().expect("a tree names a primary blob");

    let error = runtime.load_blob().expect_err("there is no blob to load");
    assert!(
        matches!(&error, StartupError::MissingData { blob } if *blob == primary),
        "{error:?}"
    );
}

// With no FrameRateCap published the pacer has nothing to hold the frame
// to, so the step runs straight through; an empty world reports Done as it
// has no systems left to run.
#[test]
fn world_step_without_a_frame_rate_cap_runs_unpaced() {
    let mut runtime = Runtime::new();
    runtime.start().unwrap();
    assert!(
        runtime.world().resource::<FrameRateCap>().is_none(),
        "no cap is published without a renderer"
    );
    assert_eq!(runtime.world_step(), StepResult::Done);
}

// Blob files held in memory load into a runtime with no state tree, which
// starts and steps like one read from disk.
#[test]
fn blobs_in_memory_load_a_runtime_that_starts_and_steps() {
    use concinnity_engine::blob::{BlobMeta, encode_cnb};

    let primary = encode_cnb(
        concinnity_engine::blob::world_stamp(),
        &BlobMeta::default(),
        b"",
    )
    .expect("an empty world encodes");
    let mut runtime = Runtime::from_blob_bytes(vec![primary]).expect("the world loads");
    assert_eq!(runtime.state_tree(), None);
    runtime.start().unwrap();
    assert_eq!(runtime.world_step(), StepResult::Done);
}

// Two worlds open at once each stream their payloads from their own files,
// whichever loaded last.
#[test]
fn each_open_world_streams_from_its_own_blobs() {
    use crate::render::streaming::sources::build_texture_payload_source;
    use concinnity_engine::bake::texture::{TextureImage, serialize};
    use concinnity_engine::blob::{BlobMeta, encode_cnb};
    use concinnity_engine::ecs::PayloadLocator;
    use concinnity_host::store::blob::BlobLayout;

    let tmp = concinnity_testing::TempTree::new();
    let opened = [0x11, 0x22].map(|shade| {
        let texture = serialize(&TextureImage::rgba8(1, 1, vec![shade; 4]));
        let image = encode_cnb(
            concinnity_engine::blob::world_stamp(),
            &BlobMeta::default(),
            &texture,
        )
        .expect("the world encodes");
        let primary = tmp.join(&format!("{shade}/0"));
        std::fs::create_dir_all(primary.parent().unwrap()).unwrap();
        std::fs::write(&primary, image).unwrap();
        let locator = PayloadLocator {
            blob_index: 0,
            offset: 0,
            len: texture.len() as u64,
        };
        let runtime = Runtime::from_blob(&primary).expect("the world loads");
        (shade, locator, runtime)
    });
    for (shade, locator, runtime) in opened {
        let layout = runtime.world().resource::<BlobLayout>();
        assert!(layout.is_some(), "a world read from files keeps its layout");
        let source = build_texture_payload_source(Vec::new(), &[locator], layout).unwrap();
        assert_eq!(source.fetch(0).unwrap().mips[0].data, [shade; 4]);
    }
}

#[test]
fn unusable_blobs_in_memory_report_unreadable_data() {
    let Err(error) = Runtime::from_blob_bytes(vec![b"not a blob".to_vec()]) else {
        panic!("garbage loaded as a world");
    };
    assert!(
        matches!(error, StartupError::UnreadableBlobs(_)),
        "{error:?}"
    );
}

// A world that never built a backend has none to yield.
#[test]
fn a_runtime_without_a_backend_yields_none() {
    assert!(Runtime::new().take_render_backend().is_none());
}

fn with_home(mut runtime: Runtime, home: &str) -> Runtime {
    runtime.world_mut().add_component(AppConfig {
        home: home.to_string(),
        ..Default::default()
    });
    runtime
}

// A `home` needs a tree to resolve against: with none, or a relative one over a
// tree with no root, the runtime says why and keeps writing where it was.
#[test]
fn a_home_that_cannot_be_resolved_says_why() {
    let error = with_home(Runtime::new(), "state")
        .home_dir()
        .expect_err("no tree");
    assert!(error.contains("no state tree"), "{error}");

    let rootless = Runtime::new().in_tree(StateTree::at(""));
    let error = with_home(rootless, "state")
        .home_dir()
        .expect_err("a relative home over no root");
    assert!(error.contains("is relative"), "{error}");
}

#[test]
fn an_absolute_home_needs_no_root_and_an_empty_one_is_no_home() {
    let absolute = if cfg!(windows) {
        r"C:\saves\MyGame"
    } else {
        "/saves/MyGame"
    };
    let rootless = Runtime::new().in_tree(StateTree::at(""));
    assert_eq!(
        with_home(rootless, absolute).home_dir(),
        Ok(Some(PathBuf::from(absolute)))
    );
    assert_eq!(with_home(Runtime::new(), "").home_dir(), Ok(None));
}

// An unusable home is a warning, not a refusal: the world still starts, and
// its state tree keeps the writable root it had.
#[test]
fn a_world_with_an_unusable_home_still_starts() {
    let tree = StateTree::at("");
    let mut runtime = with_home(Runtime::new().in_tree(tree.clone()), "state");
    runtime.start().expect("the world starts");
    assert_eq!(runtime.state_tree(), Some(&tree));
}
