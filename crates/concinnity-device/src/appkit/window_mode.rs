//! Switching the engine's `NSWindow` between windowed, borderless and native
//! fullscreen. Native fullscreen is an animated transition, and `AppKit` raises an
//! Objective-C exception when the style mask changes while the window is in or
//! moving through fullscreen, so a switch is a target the frame loop converges
//! on: wait out a transition, leave fullscreen, then restyle.

use concinnity_engine::components::WindowMode;
use objc2_app_kit::{NSWindow, NSWindowStyleMask, NSWindowTitleVisibility};
use objc2_foundation::NSSize;

use super::chrome::{apply_title_bar, set_window_buttons_hidden, windowed_style_mask};
use super::window_delegate::WindowSignals;

// The window's fullscreen state as `AppKit` reports it at one reconcile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Observed {
    // The `FullScreen` style-mask bit, which stays set until an exit finishes.
    fullscreen: bool,
    transitioning: bool,
    // The delegate's notification and failure counts.
    events: u32,
    failures: u32,
}

impl Observed {
    fn read(window: &NSWindow, signals: &WindowSignals) -> Self {
        Self {
            fullscreen: window.styleMask().contains(NSWindowStyleMask::FullScreen),
            transitioning: signals.transitioning(),
            events: signals.events(),
            failures: signals.failures(),
        }
    }
}

// A `toggleFullScreen:` that `AppKit` has not answered yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Toggle {
    fullscreen: bool,
    events: u32,
}

// What one reconcile does to the window, in this order.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Actions {
    restyle: Option<WindowMode>,
    size: Option<(u32, u32)>,
    toggle: bool,
}

// A window-mode switch in progress, plus a windowed content size waiting for the
// window to be windowed.
#[derive(Debug, Default)]
pub(super) struct ModeSwitch {
    target: Option<WindowMode>,
    size: Option<(u32, u32)>,
    // Whether the chrome last applied is borderless.
    borderless: bool,
    toggle: Option<Toggle>,
    // The failure count when the target's toggle was issued.
    failures_at_toggle: Option<u32>,
}

impl ModeSwitch {
    // Aim for `mode`, replacing any target not yet reached.
    pub(super) fn request(&mut self, mode: WindowMode) {
        self.target = Some(mode);
        self.failures_at_toggle = None;
    }

    // Resize the content area once the window is windowed and settled. A window
    // that stays borderless or fullscreen keeps the display's size and drops it.
    pub(super) fn request_size(&mut self, width: u32, height: u32) {
        self.size = Some((width, height));
    }

    // Take the next step toward the target and apply a waiting size. Cheap when
    // nothing is pending.
    pub(super) fn reconcile(
        &mut self,
        window: &NSWindow,
        signals: &WindowSignals,
        title_bar: bool,
    ) {
        if self.target.is_none() && self.size.is_none() {
            return;
        }
        let actions = self.plan(Observed::read(window, signals));
        if let Some(mode) = actions.restyle {
            restyle(window, mode, title_bar);
        }
        if let Some((width, height)) = actions.size {
            window.setContentSize(NSSize::new(f64::from(width), f64::from(height)));
        }
        if actions.toggle {
            window.toggleFullScreen(None);
        }
    }

    // Decide the next step from what `AppKit` reports, updating the switch's
    // state as if the returned actions were applied.
    fn plan(&mut self, seen: Observed) -> Actions {
        // A failed transition ends the switch it was part of rather than
        // retrying it every frame.
        if self
            .failures_at_toggle
            .is_some_and(|failures| failures != seen.failures)
        {
            self.target = None;
            self.size = None;
            self.toggle = None;
            self.failures_at_toggle = None;
        }
        // A toggle stays in flight until the delegate hears of it or the style
        // bit flips, so a second reconcile before then cannot toggle back.
        if let Some(toggle) = self.toggle {
            if seen.events == toggle.events && seen.fullscreen == toggle.fullscreen {
                return Actions::default();
            }
            self.toggle = None;
        }
        if seen.transitioning {
            return Actions::default();
        }
        let mut actions = Actions::default();
        match (self.target, seen.fullscreen) {
            (None, _) => {}
            (Some(WindowMode::Fullscreen), true) => self.target = None,
            (Some(WindowMode::Fullscreen), false) => {
                // Native fullscreen keeps the authored style and size, so an
                // OS-driven exit returns to them.
                actions.restyle = Some(WindowMode::Windowed);
                self.borderless = false;
                actions.size = self.size.take();
                actions.toggle = true;
                self.target = None;
            }
            (Some(_), true) => {
                actions.toggle = true;
                self.failures_at_toggle = Some(seen.failures);
            }
            (Some(mode), false) => {
                actions.restyle = Some(mode);
                self.borderless = mode == WindowMode::Borderless;
                self.target = None;
                self.failures_at_toggle = None;
            }
        }
        if actions.toggle {
            self.toggle = Some(Toggle {
                fullscreen: seen.fullscreen,
                events: seen.events,
            });
        } else if self.target.is_none() {
            // Settled: only a windowed window takes the size.
            let size = self.size.take();
            if !seen.fullscreen && !self.borderless {
                actions.size = actions.size.or(size);
            }
        }
        actions
    }
}

// Apply the chrome of a window out of native fullscreen.
fn restyle(window: &NSWindow, mode: WindowMode, title_bar: bool) {
    match mode {
        WindowMode::Windowed | WindowMode::Fullscreen => {
            window.setStyleMask(windowed_style_mask(title_bar));
            apply_title_bar(window, title_bar);
        }
        WindowMode::Borderless => {
            // Keep the window key-window-eligible (a pure Borderless, non-panel
            // window cannot become key, which kills keyboard input): a Titled +
            // full-size-content window with a transparent, hidden title bar and
            // hidden traffic-light buttons reads as borderless but still
            // receives key events.
            window.setStyleMask(
                NSWindowStyleMask::Titled
                    | NSWindowStyleMask::Closable
                    | NSWindowStyleMask::Resizable
                    | NSWindowStyleMask::FullSizeContentView,
            );
            window.setTitlebarAppearsTransparent(true);
            window.setTitleVisibility(NSWindowTitleVisibility::Hidden);
            set_window_buttons_hidden(window, true);
            // Borderless covers the window's current display.
            if let Some(screen) = window.screen() {
                window.setFrame_display(screen.frame(), true);
            }
        }
    }
    // Re-acquire key + front so keyboard input keeps flowing after a restyle.
    // A window in the background stays where it is.
    if !concinnity_engine::window::policy::opens_in_background() {
        window.makeKeyAndOrderFront(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOWED: Observed = Observed {
        fullscreen: false,
        transitioning: false,
        events: 0,
        failures: 0,
    };
    const FULLSCREEN: Observed = Observed {
        fullscreen: true,
        ..WINDOWED
    };

    const NOTHING: Actions = Actions {
        restyle: None,
        size: None,
        toggle: false,
    };

    fn requested(mode: WindowMode) -> ModeSwitch {
        let mut switch = ModeSwitch::default();
        switch.request(mode);
        switch
    }

    #[test]
    fn a_transition_under_way_always_waits() {
        for mode in [
            WindowMode::Windowed,
            WindowMode::Borderless,
            WindowMode::Fullscreen,
        ] {
            for seen in [WINDOWED, FULLSCREEN] {
                let mut switch = requested(mode);
                let seen = Observed {
                    transitioning: true,
                    ..seen
                };
                assert_eq!(switch.plan(seen), NOTHING);
                assert_eq!(switch.target, Some(mode));
            }
        }
    }

    #[test]
    fn leaving_fullscreen_exits_before_restyling() {
        let mut switch = requested(WindowMode::Windowed);
        switch.request_size(1600, 900);
        assert_eq!(
            switch.plan(FULLSCREEN),
            Actions {
                toggle: true,
                ..NOTHING
            }
        );
        // The exit has begun and finished.
        let exited = Observed {
            events: 2,
            ..WINDOWED
        };
        assert_eq!(
            switch.plan(exited),
            Actions {
                restyle: Some(WindowMode::Windowed),
                size: Some((1600, 900)),
                toggle: false,
            }
        );
    }

    #[test]
    fn an_unanswered_toggle_is_never_issued_twice() {
        let mut switch = requested(WindowMode::Fullscreen);
        assert!(switch.plan(WINDOWED).toggle);
        // The enter's notification is late, and new switches come in.
        switch.request(WindowMode::Fullscreen);
        assert_eq!(switch.plan(WINDOWED), NOTHING);
        switch.request(WindowMode::Windowed);
        assert_eq!(switch.plan(WINDOWED), NOTHING);
        // The delegate hears of the enter; the windowed target waits it out,
        // then exits.
        let entering = Observed {
            transitioning: true,
            events: 1,
            ..FULLSCREEN
        };
        assert_eq!(switch.plan(entering), NOTHING);
        let entered = Observed {
            events: 2,
            ..FULLSCREEN
        };
        assert!(switch.plan(entered).toggle);
    }

    #[test]
    fn a_style_bit_flip_also_answers_a_toggle() {
        let mut switch = requested(WindowMode::Windowed);
        assert!(switch.plan(FULLSCREEN).toggle);
        assert_eq!(switch.plan(WINDOWED).restyle, Some(WindowMode::Windowed));
    }

    #[test]
    fn a_failed_exit_drops_the_switch() {
        let mut switch = requested(WindowMode::Windowed);
        switch.request_size(1600, 900);
        assert!(switch.plan(FULLSCREEN).toggle);
        let failed = Observed {
            events: 2,
            failures: 1,
            ..FULLSCREEN
        };
        assert_eq!(switch.plan(failed), NOTHING);
        assert_eq!(switch.plan(failed), NOTHING);
        assert_eq!(switch.target, None);
        assert_eq!(switch.size, None);
    }

    #[test]
    fn an_earlier_failure_does_not_drop_a_new_switch() {
        let mut switch = requested(WindowMode::Windowed);
        let failed_before = Observed {
            failures: 3,
            ..FULLSCREEN
        };
        assert!(switch.plan(failed_before).toggle);
        let exited = Observed {
            events: 2,
            failures: 3,
            ..WINDOWED
        };
        assert_eq!(switch.plan(exited).restyle, Some(WindowMode::Windowed));
    }

    #[test]
    fn a_borderless_window_drops_a_pending_size() {
        let mut switch = requested(WindowMode::Windowed);
        switch.request_size(1600, 900);
        switch.request(WindowMode::Borderless);
        assert_eq!(
            switch.plan(WINDOWED),
            Actions {
                restyle: Some(WindowMode::Borderless),
                ..NOTHING
            }
        );
        switch.request_size(1280, 720);
        assert_eq!(switch.plan(WINDOWED), NOTHING);
        switch.request(WindowMode::Windowed);
        switch.request_size(1600, 900);
        assert_eq!(switch.plan(WINDOWED).size, Some((1600, 900)));
    }

    #[test]
    fn entering_fullscreen_applies_the_size_it_returns_to() {
        let mut switch = ModeSwitch::default();
        switch.request_size(1600, 900);
        switch.request(WindowMode::Fullscreen);
        assert_eq!(
            switch.plan(WINDOWED),
            Actions {
                restyle: Some(WindowMode::Windowed),
                size: Some((1600, 900)),
                toggle: true,
            }
        );
    }

    #[test]
    fn a_settled_fullscreen_window_drops_a_size() {
        let mut switch = ModeSwitch::default();
        switch.request_size(1280, 720);
        assert_eq!(switch.plan(FULLSCREEN), NOTHING);
        assert_eq!(switch.size, None);
    }
}
