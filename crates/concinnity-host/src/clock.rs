//! The process-wide monotonic clock that times are compared on across crates
//! and threads: an input sample taken on one thread and a GPU completion
//! observed on another land on the same axis.
//!
//! [`Instant`] and [`SystemTime`] are the ones to name instead of
//! `std::time`'s. Natively they are the standard library's; in a browser, where
//! `std::time` panics, they read the page's clocks.

use concinnity_core::math::SaturatingFrom;
use std::sync::OnceLock;

pub use web_time::{Instant, SystemTime, UNIX_EPOCH};

/// Microseconds since the first call in this process. Only differences mean
/// anything.
pub fn monotonic_micros() -> u64 {
    micros_at(Instant::now())
}

/// Nanoseconds on the [`monotonic_micros`] axis, saturating at `u64::MAX`.
pub fn monotonic_nanos() -> u64 {
    u64::try_from(Instant::now().saturating_duration_since(epoch()).as_nanos()).unwrap_or(u64::MAX)
}

/// `at` on the [`monotonic_micros`] axis; an instant before the first call
/// reads as zero.
pub fn micros_at(at: Instant) -> u64 {
    u64::saturating_from(at.saturating_duration_since(epoch()).as_micros())
}

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// Wall microseconds since `start`, saturating rather than wrapping.
pub fn micros_since(start: Instant) -> u32 {
    u32::try_from(start.elapsed().as_micros()).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn micros_since_measures_and_saturates() {
        let start = Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(2));
        assert!(micros_since(start) >= 2_000);
        let long_ago = Instant::now().checked_sub(std::time::Duration::from_secs(5_000));
        if let Some(long_ago) = long_ago {
            assert_eq!(micros_since(long_ago), u32::MAX);
        }
    }

    #[test]
    fn the_clock_never_goes_backwards() {
        let first = monotonic_micros();
        assert!(monotonic_micros() >= first);
    }

    #[test]
    fn nanos_share_the_micros_axis() {
        let micros = monotonic_micros();
        let nanos = monotonic_nanos();
        assert!(nanos / 1_000 >= micros, "{nanos} ns before {micros} us");
    }

    #[test]
    fn an_instant_maps_onto_the_same_axis() {
        let before = monotonic_micros();
        let at = Instant::now();
        let after = monotonic_micros();
        let mapped = micros_at(at);
        assert!(
            (before..=after).contains(&mapped),
            "{before} <= {mapped} <= {after}"
        );
    }
}
