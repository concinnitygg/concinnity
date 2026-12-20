//! Which graphics API this process renders with, and so which shader platform
//! it cooks for and consumes.
//!
//! The backend is this crate's own compile-time choice, so the crate that knows
//! it is the one that states it: the editor and the cook are handed the value
//! rather than resolving a backend of their own.
//!
//! A build compiles in the target's native backend and, with the `vulkan`
//! feature, Vulkan beside it. One of them is chosen once per process, before
//! anything cooks or renders: [`select`] takes an explicit request and
//! [`select_persisted`] the player's settings-menu choice. Reading [`current`]
//! chooses nothing; a read before the choice answers the native backend and is
//! reported. The runtime, the editor and the cook all read [`current`], so a
//! world built in a process plays in it.

mod choice;
pub(crate) mod device;

use concinnity_engine::presentation::text_edit::KeyConvention;
use concinnity_engine::render::backend::DeviceProbe;
use std::sync::OnceLock;

use concinnity_core::platform::select::{native_platform, resolve};
use concinnity_core::platform::{GraphicsApiStatus, Platform, PlatformSet};
use concinnity_engine::settings::api_trial::{Launch, Step};
use concinnity_host::store::paths::StateTree;

static CHOICE: choice::ApiChoice = choice::ApiChoice::new();

// The step this process's launch took on the persisted graphics API trial. The
// first launch decision of a process is the one that stands.
static LAUNCH_STEP: OnceLock<Step> = OnceLock::new();

/// The graphics APIs this build can render with, the target's native one
/// first. Empty on a build with no backend.
pub fn compiled() -> &'static [Platform] {
    concinnity_device::COMPILED_PLATFORMS
}

/// [`compiled`] as a set, or the native platform alone on a build with no
/// backend: what a cook writing blobs for this build targets.
pub fn compiled_set() -> PlatformSet {
    match compiled() {
        [] => native().into(),
        platforms => platforms.iter().copied().collect(),
    }
}

/// The graphics API this process renders with: the one [`select`] chose, else
/// the native one, which a read before the choice is told and warned about.
///
/// A build with no backend runs nothing that consumes bytecode, but the cook
/// still needs a language to produce; the one this target renders with is the
/// useful answer.
pub fn current() -> Platform {
    CHOICE.current(native())
}

/// The graphics API [`select`] chose, or `None` before it has. Unlike
/// [`current`], an early read here is not reported.
pub fn chosen() -> Option<Platform> {
    CHOICE.chosen()
}

/// What the GPU `platform` renders on is and can run, without building the
/// renderer. `None` when the machine has no GPU `platform` can use.
pub fn device(platform: Platform) -> Option<DeviceProbe> {
    device::probe_device_on(platform)
}

/// Choose the graphics API this process renders with, from `requested` (the
/// native one when `None`). A request the build did not compile in, or one
/// with no usable device on this machine, falls back to the native API with a
/// warning. Returns what the process renders with.
///
/// The choice is made once per process: call this before anything cooks or
/// renders. A later call keeps the first answer without probing again, and
/// warns when it asks for another API.
pub fn select(requested: Option<Platform>) -> Platform {
    CHOICE.select(requested, |requested| {
        let selection = resolve(requested, native(), compiled(), |platform| {
            device::probe_device_on(platform).is_some()
        });
        if let Some(fallback) = selection.fallback {
            tracing::warn!("{fallback}; rendering with {}", selection.platform.key());
        }
        crate::crash::note("backend", selection.platform.key());
        selection.platform
    })
}

/// The key conventions text editing follows on this platform.
pub(crate) const fn key_convention() -> KeyConvention {
    if cfg!(target_os = "macos") {
        KeyConvention::Mac
    } else {
        KeyConvention::Other
    }
}

/// Where this launch stands on the graphics API chosen in the settings menu.
pub(crate) fn api_status() -> GraphicsApiStatus {
    concinnity_engine::settings::api_trial::launch_status(current(), LAUNCH_STEP.get().copied())
}

/// Choose the graphics API from the settings-menu choice persisted in `tree`,
/// as [`select`] would from a request, or from `preferred` when there is none.
/// Does nothing when this process already chose (an explicit request outranks
/// both).
///
/// A newly chosen API is tried and kept only once this launch draws a frame on
/// it; when the last launch on it never did, this launch starts on the native
/// API and drops the choice.
pub fn select_persisted(tree: Option<&StateTree>, preferred: Option<Platform>) -> Platform {
    if CHOICE.chosen().is_some() {
        return current();
    }
    select(persisted_request(tree, preferred))
}

/// The graphics API a launch asking for `requested`, else for the choice
/// persisted in `tree`, else for `preferred`, renders with: the one this process
/// chose, else the one [`select`] would. Unlike [`select_persisted`], it chooses
/// nothing and leaves the persisted choice's trial as it is.
pub fn planned(
    requested: Option<Platform>,
    tree: Option<&StateTree>,
    preferred: Option<Platform>,
) -> Platform {
    if let Some(chosen) = CHOICE.chosen() {
        return chosen;
    }
    let request = requested.or_else(|| planned_request(tree, preferred));
    resolve(request, native(), compiled(), |platform| {
        device::probe_device_on(platform).is_some()
    })
    .platform
}

// The API the settings in `tree` ask the next launch for, read without moving
// the choice's trial along.
fn planned_request(tree: Option<&StateTree>, preferred: Option<Platform>) -> Option<Platform> {
    let graphics = crate::persist::settings::load(tree).graphics;
    let launch = concinnity_engine::settings::api_trial::plan(
        graphics.graphics_api,
        graphics.graphics_api_trial,
    );
    request(launch, preferred)
}

// The API `launch` asks for, else `preferred`. A launch that gives a choice up
// starts on the native API, which is known to draw.
fn request(launch: Launch, preferred: Option<Platform>) -> Option<Platform> {
    match launch.step {
        Some(Step::Revert(_)) => None,
        _ => launch.request.or(preferred),
    }
}

// The API the settings in `tree` ask this launch for, after moving the choice's
// trial along (and saving it) the way the launch plan says.
#[expect(
    clippy::let_underscore_must_use,
    reason = "the first launch decision of a process is the one that stands"
)]
fn persisted_request(tree: Option<&StateTree>, preferred: Option<Platform>) -> Option<Platform> {
    let mut settings = crate::persist::settings::load(tree);
    let launch = concinnity_engine::settings::api_trial::plan(
        settings.graphics.graphics_api,
        settings.graphics.graphics_api_trial,
    );
    if let Some(step) = launch.step {
        concinnity_engine::settings::api_trial::apply(step, &mut settings.graphics);
        let _ = LAUNCH_STEP.set(step);
        if let Err(e) = crate::persist::settings::save(&settings, tree) {
            tracing::warn!("graphics API choice: could not save settings: {e}");
        }
    }
    request(launch, preferred)
}

// What the target renders with when nothing is selected.
fn native() -> Platform {
    compiled()
        .first()
        .copied()
        .unwrap_or_else(|| native_platform(std::env::consts::OS))
}

#[cfg(test)]
mod tests {
    use super::*;

    // A launch that never confirms its new choice leaves it trying, and the
    // launch after it gives the choice up.
    #[test]
    fn an_unconfirmed_choice_is_tried_once_then_dropped() {
        use concinnity_engine::settings::GraphicsApiTrial;

        let dir = concinnity_testing::TempTree::new();
        let tree = StateTree::at(dir.path());
        let mut settings = concinnity_engine::settings::StoredSettings::default();
        settings.graphics.graphics_api = Some(Platform::Vulkan);
        settings.graphics.graphics_api_trial = Some(GraphicsApiTrial::Untried);
        crate::persist::settings::save(&settings, Some(&tree)).unwrap();

        assert_eq!(persisted_request(Some(&tree), None), Some(Platform::Vulkan));
        let stored = crate::persist::settings::load(Some(&tree)).graphics;
        assert_eq!(stored.graphics_api_trial, Some(GraphicsApiTrial::Trying));

        assert_eq!(persisted_request(Some(&tree), None), None);
        let stored = crate::persist::settings::load(Some(&tree)).graphics;
        assert_eq!(stored.graphics_api, None);
        assert_eq!(stored.graphics_api_trial, None);
    }

    // Planning an open, as the server does before it may take the GPU, reads
    // the choice a launch would ask for and leaves its trial untried.
    #[test]
    fn planning_reads_the_choice_and_leaves_its_trial_untried() {
        use concinnity_engine::settings::GraphicsApiTrial;

        let dir = concinnity_testing::TempTree::new();
        let tree = StateTree::at(dir.path());
        let mut settings = concinnity_engine::settings::StoredSettings::default();
        settings.graphics.graphics_api = Some(Platform::WebGpu);
        settings.graphics.graphics_api_trial = Some(GraphicsApiTrial::Untried);
        crate::persist::settings::save(&settings, Some(&tree)).unwrap();
        let before = std::fs::read(tree.settings_path()).unwrap();

        assert_eq!(planned_request(Some(&tree), None), Some(Platform::WebGpu));
        assert_eq!(planned_request(Some(&tree), None), Some(Platform::WebGpu));
        assert_eq!(std::fs::read(tree.settings_path()).unwrap(), before);
        assert_eq!(CHOICE.chosen(), None);
    }

    // A preference stands in for a choice never made. The launch that gives a
    // failed choice up does not try the preference in its place.
    #[test]
    fn a_preferred_api_yields_to_the_persisted_choice() {
        use concinnity_engine::settings::GraphicsApiTrial;

        let preferred = Some(Platform::Metal);
        let dir = concinnity_testing::TempTree::new();
        let tree = StateTree::at(dir.path());
        let asked = |choice, trial| {
            let mut settings = concinnity_engine::settings::StoredSettings::default();
            settings.graphics.graphics_api = choice;
            settings.graphics.graphics_api_trial = trial;
            crate::persist::settings::save(&settings, Some(&tree)).unwrap();
            let planned = planned_request(Some(&tree), preferred);
            assert_eq!(persisted_request(Some(&tree), preferred), planned);
            planned
        };
        let vulkan = Some(Platform::Vulkan);
        assert_eq!(asked(None, None), preferred);
        assert_eq!(asked(vulkan, None), vulkan);
        assert_eq!(asked(vulkan, Some(GraphicsApiTrial::Untried)), vulkan);
        assert_eq!(asked(vulkan, Some(GraphicsApiTrial::Trying)), None);
    }

    #[test]
    fn a_confirmed_choice_is_requested_without_a_write() {
        let dir = concinnity_testing::TempTree::new();
        let tree = StateTree::at(dir.path());
        let mut settings = concinnity_engine::settings::StoredSettings::default();
        settings.graphics.graphics_api = Some(Platform::Vulkan);
        crate::persist::settings::save(&settings, Some(&tree)).unwrap();
        let before = std::fs::read(tree.settings_path()).unwrap();

        assert_eq!(persisted_request(Some(&tree), None), Some(Platform::Vulkan));
        assert_eq!(std::fs::read(tree.settings_path()).unwrap(), before);
    }

    #[test]
    fn the_native_api_leads_what_the_build_compiled() {
        assert_eq!(compiled().first().copied().unwrap_or_else(native), native());
    }
}
