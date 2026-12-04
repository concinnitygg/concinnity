//! Fullscreen as the engine wants it and as the browser has it. A browser
//! fills the screen only shortly after a user gesture, so a mode chosen
//! without one (a saved mode applied at startup) waits for the next click or
//! key press.

/// A change the page should make to fullscreen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FullscreenRequest {
    Enter,
    Exit,
}

/// Whether the canvas should fill the screen, and whether it does.
#[derive(Debug, Default)]
pub(super) struct Fullscreen {
    wanted: bool,
    held: bool,
}

impl Fullscreen {
    /// Want the canvas to fill the screen or not, and the request that brings
    /// the page there, if it is not there already.
    pub(super) fn set_wanted(&mut self, wanted: bool) -> Option<FullscreenRequest> {
        self.wanted = wanted;
        match (wanted, self.held) {
            (true, false) => Some(FullscreenRequest::Enter),
            (false, true) => Some(FullscreenRequest::Exit),
            _ => None,
        }
    }

    /// Whether a user gesture should ask for fullscreen: it is wanted and the
    /// browser has not given it.
    pub(super) fn gesture_request(&self) -> bool {
        self.wanted && !self.held
    }

    /// The canvas started or stopped filling the screen, and the request that
    /// undoes a grant that landed after the engine stopped wanting it. Leaving
    /// it on the user's own (Escape) gives up wanting it, so a later click
    /// does not force it back.
    pub(super) fn changed(&mut self, held: bool) -> Option<FullscreenRequest> {
        if self.held && !held {
            self.wanted = false;
        }
        self.held = held;
        (held && !self.wanted).then_some(FullscreenRequest::Exit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wanted_mode_is_requested_until_the_browser_gives_it() {
        let mut fullscreen = Fullscreen::default();
        assert_eq!(fullscreen.set_wanted(true), Some(FullscreenRequest::Enter));
        assert!(fullscreen.gesture_request(), "refused without a gesture");
        assert_eq!(fullscreen.changed(true), None);
        assert!(!fullscreen.gesture_request());
        assert_eq!(fullscreen.set_wanted(true), None);
        assert_eq!(fullscreen.set_wanted(false), Some(FullscreenRequest::Exit));
        assert_eq!(fullscreen.changed(false), None);
        assert_eq!(fullscreen.set_wanted(false), None);
    }

    #[test]
    fn leaving_on_the_users_own_gives_up_the_wish() {
        let mut fullscreen = Fullscreen::default();
        let _ = fullscreen.set_wanted(true);
        let _ = fullscreen.changed(true);
        assert_eq!(fullscreen.changed(false), None);
        assert!(!fullscreen.gesture_request());
    }

    // A grant that lands after the engine went back to windowed is undone.
    #[test]
    fn a_late_grant_is_undone() {
        let mut fullscreen = Fullscreen::default();
        let _ = fullscreen.set_wanted(true);
        assert_eq!(fullscreen.set_wanted(false), None, "not granted yet");
        assert_eq!(fullscreen.changed(true), Some(FullscreenRequest::Exit));
    }

    #[test]
    fn windowed_asks_for_nothing() {
        let mut fullscreen = Fullscreen::default();
        assert_eq!(fullscreen.set_wanted(false), None);
        assert!(!fullscreen.gesture_request());
    }
}
