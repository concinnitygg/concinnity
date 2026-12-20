// What the person at this machine prefers for the apps they run, under what
// the launch and the app ask for.

use core::num::NonZeroU32;

use concinnity_core::platform::Platform;

use crate::ecs::World;
use crate::protocol::HudHidden;
use crate::window::WindowMode;

/// What the person running the app prefers for every app they run. The graphics
/// API, window mode and HUD are defaults, used where neither the launch nor the
/// app chooses; the rest are limits, which lower what the app asks for. A `None`
/// leaves the app as it is.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Preferences {
    /// The graphics API rendered with until the player saves a choice of their
    /// own in the app's settings menu.
    pub graphics_api: Option<Platform>,
    /// How the window is presented when the app's `Window` names no mode.
    pub window_mode: Option<WindowMode>,
    /// Whether the stats HUD starts shown when the app does not say.
    pub hud: Option<bool>,
    /// The most frames a second. A launch's own cap and a benchmark outrank
    /// it.
    pub limit_fps: Option<NonZeroU32>,
    /// The most memory the runtime aims to use, in mebibytes.
    pub max_memory_mb: Option<NonZeroU32>,
    /// The most worker threads the job pool runs.
    pub job_threads: Option<NonZeroU32>,
}

/// Which of the preferred defaults the app's own source chooses, put in a
/// world before it starts by a caller that has read that source. A world
/// without one chooses none.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AppChoices {
    /// Its `Window` names a mode.
    pub window_mode: bool,
    /// It says whether its stats HUD shows.
    pub hud: bool,
}

impl AppChoices {
    /// An app whose source is not known, taken to choose everything.
    pub const ALL: Self = Self {
        window_mode: true,
        hud: true,
    };
}

impl Preferences {
    /// These preferences without the defaults the app chooses for itself.
    #[must_use]
    pub fn under(self, app: AppChoices) -> Self {
        Self {
            window_mode: self.window_mode.filter(|_| !app.window_mode),
            hud: self.hud.filter(|_| !app.hud),
            ..self
        }
    }

    // Give `world`, not yet started, the defaults its app leaves open. `hud` is
    // what the launch asks of the stats HUD.
    pub(super) fn apply(self, world: &mut World, hud: Option<bool>) {
        let app = world.remove_resource::<AppChoices>().unwrap_or_default();
        let defaults = self.under(app);
        if let Some(mode) = defaults.window_mode {
            for window in world.query_mut::<crate::window::Window>() {
                window.mode = mode;
            }
        }
        if hud.or(defaults.hud) == Some(false) {
            world.insert_resource(HudHidden(true));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch::{LaunchArgs, LaunchRequest};
    use crate::window::Window;

    const PREFERRED: Preferences = Preferences {
        graphics_api: None,
        window_mode: Some(WindowMode::Borderless),
        hud: Some(false),
        limit_fps: None,
        max_memory_mb: None,
        job_threads: None,
    };

    // The window mode and whether the HUD is hidden once a world whose app
    // chooses `app` is published with `hud` on the launch.
    fn published(app: Option<AppChoices>, hud: Option<bool>) -> (WindowMode, bool) {
        let mut world = World::new();
        world.add_component(Window::default());
        if let Some(app) = app {
            world.insert_resource(app);
        }
        let mut request = LaunchRequest {
            args: LaunchArgs {
                hud,
                ..LaunchArgs::NONE
            },
            preferences: PREFERRED,
            ..Default::default()
        };
        request.publish(&mut world);
        let mode = world.query::<Window>().next().expect("the window").mode;
        (mode, world.resource::<HudHidden>().is_some_and(|h| h.0))
    }

    #[test]
    fn a_default_holds_only_where_the_app_chooses_nothing() {
        assert_eq!(published(None, None), (WindowMode::Borderless, true));
        let windowed = AppChoices {
            window_mode: true,
            hud: false,
        };
        assert_eq!(
            published(Some(windowed), None),
            (WindowMode::Windowed, true)
        );
        assert_eq!(
            published(Some(AppChoices::ALL), None),
            (WindowMode::Windowed, false)
        );
    }

    #[test]
    fn the_launch_s_hud_outranks_the_preferred_one() {
        assert!(!published(None, Some(true)).1);
        assert!(published(Some(AppChoices::ALL), Some(false)).1);
    }
}
