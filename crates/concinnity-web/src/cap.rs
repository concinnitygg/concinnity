//! Holding a frame cap below the display rate. A browser calls the page once
//! per display refresh and the thread may not block, so a cap is held by
//! letting refreshes pass rather than by waiting.

// How early a refresh may arrive and still count as on time, since the
// browser's timestamps jitter around the refresh interval.
const EARLY_MS: f64 = 2.0;

/// Which display refreshes a world steps on, given its frame cap.
#[derive(Debug, Default)]
pub(crate) struct CapGate {
    // When the next step is due, in the page's milliseconds; `None` before the
    // first step, while uncapped, and after the cap changes.
    due_ms: Option<f64>,
    // The cap the schedule was made for.
    cap_fps: u32,
}

impl CapGate {
    /// Whether the refresh at `now_ms` steps the world under a cap of
    /// `cap_fps` frames a second, where zero is uncapped.
    pub(crate) fn admit(&mut self, now_ms: f64, cap_fps: u32) -> bool {
        if cap_fps != self.cap_fps {
            self.cap_fps = cap_fps;
            self.due_ms = None;
        }
        if cap_fps == 0 {
            return true;
        }
        let interval = 1000.0 / f64::from(cap_fps);
        match self.due_ms {
            Some(due) if now_ms + EARLY_MS < due => false,
            // On time: the next step is due one interval after this one was,
            // so the cap does not drift with the refresh rate.
            Some(due) if now_ms < due + interval => {
                self.due_ms = Some(due + interval);
                true
            }
            // The first step, or one after a long gap (a hidden tab): start
            // the schedule over from now rather than catch up.
            _ => {
                self.due_ms = Some(now_ms + interval);
                true
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // One second of refreshes at `hz`, counting the ones a cap of `cap_fps`
    // steps on.
    fn steps(hz: u32, cap_fps: u32) -> usize {
        let mut gate = CapGate::default();
        (0..hz)
            .filter(|&i| gate.admit(f64::from(i) * 1000.0 / f64::from(hz), cap_fps))
            .count()
    }

    #[test]
    fn an_uncapped_world_steps_on_every_refresh() {
        assert_eq!(steps(60, 0), 60);
    }

    #[test]
    fn a_cap_below_the_refresh_rate_lets_refreshes_pass() {
        assert_eq!(steps(60, 30), 30);
        assert_eq!(steps(120, 30), 30);
        assert_eq!(steps(120, 60), 60);
    }

    #[test]
    fn a_cap_at_or_above_the_refresh_rate_steps_every_refresh() {
        assert_eq!(steps(60, 60), 60);
        assert_eq!(steps(60, 144), 60);
    }

    // A refresh that lands a little before its step is due still counts, so
    // jitter does not halve the rate.
    #[test]
    fn a_slightly_early_refresh_still_steps() {
        let mut gate = CapGate::default();
        assert!(gate.admit(0.0, 30));
        assert!(!gate.admit(16.7, 30));
        assert!(gate.admit(32.0, 30));
    }

    // A late step keeps the schedule's phase, so the next one is not pushed
    // back by how late this one was.
    #[test]
    fn a_late_step_keeps_the_schedule() {
        let mut gate = CapGate::default();
        assert!(gate.admit(0.0, 30));
        assert!(gate.admit(40.0, 30));
        assert!(!gate.admit(50.0, 30));
        assert!(gate.admit(66.7, 30));
    }

    #[test]
    fn a_cap_that_does_not_divide_the_refresh_rate_holds_its_rate() {
        assert_eq!(steps(60, 50), 50);
    }

    // Raising the cap starts a new schedule rather than waiting out the old,
    // longer interval.
    #[test]
    fn a_changed_cap_starts_a_new_schedule() {
        let mut gate = CapGate::default();
        assert!(gate.admit(0.0, 10));
        assert!(!gate.admit(16.7, 10));
        assert!(gate.admit(33.3, 120));
        assert!(gate.admit(41.7, 120));
    }

    // After a long pause the schedule restarts instead of stepping every
    // refresh to catch up.
    #[test]
    fn a_long_gap_restarts_the_schedule() {
        let mut gate = CapGate::default();
        assert!(gate.admit(0.0, 30));
        assert!(gate.admit(5_000.0, 30));
        assert!(!gate.admit(5_016.7, 30));
        assert!(gate.admit(5_033.3, 30));
    }
}
