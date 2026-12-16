//! `NSWindowDelegate` that tracks native-fullscreen state and the window's close.
//!
//! macOS native fullscreen is an animated, asynchronous transition: the
//! `NSWindow` `FullScreen` style-mask bit lags it, so reading the bit right after
//! issuing `toggleFullScreen:` (or stepping the settings menu's Window Mode row
//! faster than the ~1s animation) can momentarily report the wrong state and
//! toggle in the wrong direction. This delegate observes the will / did enter /
//! exit fullscreen notifications and keeps shared flags for the fullscreen state
//! and whether a transition is under way, which the window-mode switch reads
//! instead of the lagging style mask. It also captures OS-driven transitions (the
//! green traffic-light button, Mission Control) that never go through the
//! settings menu.
//!
//! Close is observed the same way, through `windowWillClose:`. Visibility cannot
//! stand in for it: hiding the app (Cmd-H) or minimizing the window also clears
//! `isVisible`.

#![deny(unsafe_op_in_unsafe_fn)]

use objc2::rc::Retained;
use objc2::runtime::{NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{DefinedClass, MainThreadOnly, define_class, msg_send};
use objc2_app_kit::{NSWindow, NSWindowDelegate, NSWindowStyleMask};
use objc2_foundation::NSNotification;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

// The window state the delegate observes, shared with the window layer that
// reads it each frame. Atomic because the delegate stores into it from AppKit's
// notification callbacks.
#[derive(Debug, Default)]
pub(crate) struct WindowSignals {
    fullscreen: AtomicBool,
    transitioning: AtomicBool,
    // Counts every fullscreen notification, so a caller can tell whether AppKit
    // has answered a toggle.
    events: AtomicU32,
    // Counts transitions AppKit abandoned.
    failures: AtomicU32,
    closed: AtomicBool,
}

impl WindowSignals {
    fn new(fullscreen: bool) -> Self {
        Self {
            fullscreen: AtomicBool::new(fullscreen),
            transitioning: AtomicBool::new(false),
            events: AtomicU32::new(0),
            failures: AtomicU32::new(0),
            closed: AtomicBool::new(false),
        }
    }

    // Whether native fullscreen is active.
    pub(crate) fn is_fullscreen(&self) -> bool {
        self.fullscreen.load(Ordering::Relaxed)
    }

    // Whether a native fullscreen transition has begun and not yet ended.
    pub(super) fn transitioning(&self) -> bool {
        self.transitioning.load(Ordering::Relaxed)
    }

    // How many fullscreen notifications have arrived.
    pub(super) fn events(&self) -> u32 {
        self.events.load(Ordering::Relaxed)
    }

    // How many transitions have failed.
    pub(super) fn failures(&self) -> u32 {
        self.failures.load(Ordering::Relaxed)
    }

    // A transition toward `fullscreen` has begun.
    fn begin_transition(&self, fullscreen: bool) {
        self.fullscreen.store(fullscreen, Ordering::Relaxed);
        self.transitioning.store(true, Ordering::Relaxed);
        self.events.fetch_add(1, Ordering::Relaxed);
    }

    // The transition has ended with the window in `fullscreen` or not.
    fn end_transition(&self, fullscreen: bool) {
        self.fullscreen.store(fullscreen, Ordering::Relaxed);
        self.transitioning.store(false, Ordering::Relaxed);
        self.events.fetch_add(1, Ordering::Relaxed);
    }

    // The transition was abandoned, leaving the window in `fullscreen` or not.
    fn fail_transition(&self, fullscreen: bool) {
        self.failures.fetch_add(1, Ordering::Relaxed);
        self.end_transition(fullscreen);
    }

    // Whether the window has closed. Latched: a closed window never reopens.
    pub(crate) fn closed(&self) -> bool {
        self.closed.load(Ordering::Relaxed)
    }

    fn mark_closed(&self) {
        self.closed.store(true, Ordering::Relaxed);
    }
}

pub(crate) struct DelegateIvars {
    signals: Arc<WindowSignals>,
}

define_class!(
    // SAFETY: NSObject has no requirements a subclass with these ivars could break.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ConcinnityWindowDelegate"]
    #[ivars = DelegateIvars]
    pub(crate) struct WindowDelegate;

    // SAFETY: the class subclasses `NSObject`, which already conforms.
    unsafe impl NSObjectProtocol for WindowDelegate {}

    // SAFETY: each method's selector and signature match the protocol's
    // declaration, and AppKit calls them on the main thread the class is bound to.
    unsafe impl NSWindowDelegate for WindowDelegate {
        // Fired at the start of the enter-fullscreen animation, so the flag is
        // correct as soon as a transition begins rather than at its end.
        #[unsafe(method(windowWillEnterFullScreen:))]
        fn window_will_enter_full_screen(&self, _notification: &NSNotification) {
            self.ivars().signals.begin_transition(true);
        }
        // Fired at the start of the exit-fullscreen animation.
        #[unsafe(method(windowWillExitFullScreen:))]
        fn window_will_exit_full_screen(&self, _notification: &NSNotification) {
            self.ivars().signals.begin_transition(false);
        }
        #[unsafe(method(windowDidEnterFullScreen:))]
        fn window_did_enter_full_screen(&self, _notification: &NSNotification) {
            self.ivars().signals.end_transition(true);
        }
        #[unsafe(method(windowDidExitFullScreen:))]
        fn window_did_exit_full_screen(&self, _notification: &NSNotification) {
            self.ivars().signals.end_transition(false);
        }
        // A transition AppKit abandoned leaves the window where it started.
        #[unsafe(method(windowDidFailToEnterFullScreen:))]
        fn window_did_fail_to_enter_full_screen(&self, _window: &NSWindow) {
            self.ivars().signals.fail_transition(false);
        }
        #[unsafe(method(windowDidFailToExitFullScreen:))]
        fn window_did_fail_to_exit_full_screen(&self, _window: &NSWindow) {
            self.ivars().signals.fail_transition(true);
        }
        // Fired by every close: the title-bar button, `performClose:`, and a
        // programmatic `close`.
        #[unsafe(method(windowWillClose:))]
        fn window_will_close(&self, _notification: &NSNotification) {
            self.ivars().signals.mark_closed();
        }
    }
);

impl WindowDelegate {
    fn new(mtm: objc2::MainThreadMarker, signals: Arc<WindowSignals>) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(DelegateIvars { signals });
        // SAFETY: `this` is a freshly allocated instance with its ivars set,
        // and NSObject's `init` is the superclass designated initializer,
        // which consumes the allocation and returns the same instance.
        unsafe { msg_send![super(this), init] }
    }
}

// Create the window delegate, attach it to `window`, and return the delegate
// (which the caller must keep alive: NSWindow holds its delegate as a zeroing
// weak reference) plus the signals both it and the renderer read. The
// fullscreen flag is seeded from the window's current style mask; a freshly
// created window is not fullscreen, so this is normally false.
pub(crate) fn attach_window_delegate(
    mtm: objc2::MainThreadMarker,
    window: &NSWindow,
) -> (Retained<WindowDelegate>, Arc<WindowSignals>) {
    let signals = Arc::new(WindowSignals::new(
        window.styleMask().contains(NSWindowStyleMask::FullScreen),
    ));
    let delegate = WindowDelegate::new(mtm, Arc::clone(&signals));
    window.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
    (delegate, signals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_window_is_open() {
        assert!(!WindowSignals::new(false).closed());
        assert!(!WindowSignals::default().closed());
    }

    #[test]
    fn close_latches() {
        let signals = WindowSignals::new(false);
        signals.mark_closed();
        signals.mark_closed();
        assert!(signals.closed());
    }

    #[test]
    fn fullscreen_transitions_never_read_as_a_close() {
        let signals = WindowSignals::new(true);
        assert!(signals.is_fullscreen());
        signals.begin_transition(false);
        signals.end_transition(false);
        signals.begin_transition(true);
        signals.end_transition(true);
        assert!(signals.is_fullscreen());
        assert!(!signals.closed());
    }

    #[test]
    fn a_transition_reads_as_under_way_until_it_ends() {
        let signals = WindowSignals::new(false);
        assert!(!signals.transitioning());
        signals.begin_transition(true);
        assert!(signals.transitioning());
        assert!(signals.is_fullscreen());
        signals.end_transition(false);
        assert!(!signals.transitioning());
        assert!(!signals.is_fullscreen());
    }

    #[test]
    fn every_notification_counts_and_only_a_failure_counts_as_one() {
        let signals = WindowSignals::new(true);
        signals.begin_transition(false);
        signals.fail_transition(true);
        signals.begin_transition(false);
        signals.end_transition(false);
        assert_eq!(signals.events(), 4);
        assert_eq!(signals.failures(), 1);
        assert!(!signals.is_fullscreen());
    }

    #[test]
    fn a_close_leaves_the_fullscreen_flag_alone() {
        let signals = WindowSignals::new(true);
        signals.mark_closed();
        assert!(signals.is_fullscreen());
    }
}
