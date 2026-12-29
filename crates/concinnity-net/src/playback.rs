use std::time::Duration;

use crate::timing::UPDATE_INTERVAL;

/// How far behind the newest update the world is shown, in seconds. It leaves
/// time for one update to go missing and the next to be a little late.
const DELAY: f64 = 2.5 * UPDATE_INTERVAL.as_secs_f64();

// Beyond this many seconds from where it should be, playback jumps there.
// Within it, it runs up to a tenth faster or slower.
const JUMP: f64 = 0.5;
const STRETCH: f64 = 0.1;

// How much of a slower update's extra delay to believe.
const EASE: f64 = 0.05;

/// The moment of the host's time being shown. Times are in seconds.
#[derive(Debug, Default)]
pub(crate) struct Playback {
    // The host's time minus ours. `None` until the first update.
    offset: Option<f64>,
    at: f64,
    last_tick: Duration,
}

impl Playback {
    /// An update left the host at its time `sent`, and arrived `now`.
    pub(crate) fn hear(&mut self, sent: Duration, now: Duration) {
        let heard = sent.as_secs_f64() - now.as_secs_f64();
        match &mut self.offset {
            // The fastest updates say the most about the host's clock.
            Some(offset) if heard < *offset => *offset += (heard - *offset) * EASE,
            Some(offset) => *offset = heard,
            None => {
                self.offset = Some(heard);
                self.at = sent.as_secs_f64() - DELAY;
                self.last_tick = now;
            }
        }
    }

    /// Lets time pass. Returns the moment to show, once there is one.
    pub(crate) fn advance(&mut self, now: Duration) -> Option<f64> {
        let target = now.as_secs_f64() + self.offset? - DELAY;
        let passed = now.saturating_sub(self.last_tick).as_secs_f64();
        self.last_tick = now;
        let next = self.at + passed;
        let off = target - next;
        self.at = if off.abs() > JUMP {
            target
        } else {
            next + off.clamp(-passed * STRETCH, passed * STRETCH)
        };
        Some(self.at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playback_runs_evenly_when_updates_do_not() {
        let mut playback = Playback::default();
        let ms = Duration::from_millis;
        let mut last = None;
        for frame in 0..500 {
            let now = ms(1000 + frame * 10);
            // Each update takes 20 to 60 ms to arrive.
            if frame % 5 == 0 {
                let late = [20, 60, 30, 50, 40][usize::try_from(frame / 5).unwrap() % 5];
                playback.hear(ms(5000 + frame * 10 - late), now);
            }
            let at = playback.advance(now).unwrap();
            if let Some(last) = last {
                let step: f64 = at - last;
                assert!((0.0089..=0.0111).contains(&step), "{step} at {frame}");
            }
            last = Some(at);
        }
        // The host is 4 s ahead, and its updates take at least 20 ms.
        let behind = 5.99 + 4.0 - last.unwrap();
        assert!((0.145..0.185).contains(&behind), "{behind}");

        playback.hear(Duration::MAX, ms(6000));
        assert!(playback.advance(ms(6010)).unwrap().is_finite());
    }
}
