//! Building the app a session runs, and what the process holds for it while the
//! session is open.

use std::io;
use std::path::PathBuf;

use concinnity_core::platform::Platform;
use concinnity_engine::components::Window;
use concinnity_engine::ecs::World;
use concinnity_engine::launch::LaunchRequest;
use concinnity_engine::protocol::TransientSaves;
use concinnity_host::store::paths::StateTree;
use concinnity_runtime::Runtime;

use super::spec::{SessionSpec, Source};
use crate::frame_hook::FrameHook;
use crate::gpu_lock::GpuLock;
use crate::hook::ApiHook;
use crate::log::{Attached, SessionLog};
use crate::project::Target;
use crate::run::RunSource;
use crate::status::Reporter;

/// What one session holds while it is open: the process's open project and log
/// session, and the machine's GPU. Dropping it gives them up, the GPU last.
pub(super) struct Scope {
    _log: Attached,
    _project: OpenProject,
    _gpu: GpuLock,
}

struct OpenProject;

impl Drop for OpenProject {
    fn drop(&mut self) {
        crate::project::close();
    }
}

impl Scope {
    pub(super) fn open(tree: StateTree, quiet: bool, log: SessionLog) -> io::Result<Self> {
        crate::project::prepare(&tree)?;
        let gpu = GpuLock::take()?;
        if !crate::log::install(quiet) {
            return Err(io::Error::other(
                "this process already logs through another subscriber, so a session \
                 cannot keep the errors it logs",
            ));
        }
        let attached = crate::log::attach(log);
        crate::project::open(tree);
        Ok(Self {
            _log: attached,
            _project: OpenProject,
            _gpu: gpu,
        })
    }
}

/// An app ready to start.
pub(super) struct BuiltApp {
    pub(super) runtime: Runtime,
    pub(super) hook: Box<dyn FrameHook>,
    // What it runs: a .jsonl file, or the blobs of a project with no
    // application.
    pub(super) world: PathBuf,
}

/// Build the app `spec` asks for in the open project `tree`, driven by `api`,
/// reporting its cook to `status`.
pub(super) fn build(
    spec: SessionSpec,
    tree: &StateTree,
    api: ApiHook,
    status: &Reporter,
) -> io::Result<BuiltApp> {
    let asked = spec.launch.graphics_api;
    let size = spec.window_size;
    let loading = spec.loading;
    let fresh = spec.fresh;
    crate::run::select_graphics_api(&spec.launch, spec.preferences.graphics_api, tree, fresh);
    check_graphics_api(asked, concinnity_runtime::platform::current())?;

    let (file, app) = match spec.source {
        Source::File(path) => {
            let path = spec.project.join(path);
            (Some(path.to_string_lossy().into_owned()), None)
        }
        Source::App(name) => (None, name),
    };
    let target = Target {
        file: file.as_deref(),
        app: app.as_deref(),
    };
    let launch = crate::run::dev_launch(spec.launch, spec.preferences);
    let mut built = bare(target, launch, tree, api, Shown { status, loading })?;
    if let Some(size) = size {
        size_window(built.runtime.world_mut(), size);
    }
    if fresh {
        built
            .runtime
            .world_mut()
            .insert_resource(TransientSaves(true));
    }
    Ok(built)
}

// Where a cook's progress is shown: `status`, and a loading window as well when
// `loading` asks for one and the app cooks first.
#[derive(Clone, Copy)]
struct Shown<'a> {
    status: &'a Reporter,
    loading: bool,
}

// The app as `cn run` builds it, with the API and hot reload beside it.
fn bare(
    target: Target<'_>,
    launch: LaunchRequest,
    tree: &StateTree,
    api: ApiHook,
    shown: Shown<'_>,
) -> io::Result<BuiltApp> {
    let source = RunSource::find(target, tree)?;
    let tree = &source.tree(tree);
    let runtime = if shown.loading && matches!(source, RunSource::CookFirst(_)) {
        super::loading::load(&source, launch, tree, shown.status)?
    } else {
        source.load(launch, tree, shown.status)?
    };
    let (hook, world) = match source.file() {
        Some(path) => (api.with_world_path(path), path.to_path_buf()),
        None => (api, tree.data_dir()),
    };
    Ok(BuiltApp {
        runtime,
        hook: Box::new(hook),
        world,
    })
}

// The graphics API is chosen once per process, so a session that asks for
// another one is refused rather than run on the wrong one.
fn check_graphics_api(asked: Option<Platform>, current: Platform) -> io::Result<()> {
    match asked {
        Some(asked) if asked != current => Err(io::Error::other(format!(
            "this process renders with {}, so a session cannot ask for {}",
            current.key(),
            asked.key()
        ))),
        _ => Ok(()),
    }
}

fn size_window(world: &mut World, [width, height]: [u32; 2]) {
    for window in world.query_mut::<Window>() {
        window.width = width;
        window.height = height;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_another_graphics_api_is_refused() {
        assert!(check_graphics_api(None, Platform::Vulkan).is_ok());
        assert!(check_graphics_api(Some(Platform::Vulkan), Platform::Vulkan).is_ok());
        let refused = check_graphics_api(Some(Platform::Metal), Platform::Vulkan)
            .unwrap_err()
            .to_string();
        assert!(refused.contains("renders with vulkan"), "{refused}");
    }

    #[test]
    fn a_window_opens_at_the_size_asked_for() {
        let mut world = World::new();
        world.add_component(Window::default());
        size_window(&mut world, [640, 360]);
        let window = world.query::<Window>().next().expect("the window");
        assert_eq!((window.width, window.height), (640, 360));
    }
}
