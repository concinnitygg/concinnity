use serde::{Deserialize, Serialize};

/// Which of the last 64 updates have arrived.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Received {
    pub(crate) newest: u64,
    // Bit 0 stands for `newest`, bit 1 for the one before it, and so on.
    seen: u64,
}

impl Received {
    pub(crate) fn only(number: u64) -> Self {
        Self {
            newest: number,
            seen: 1,
        }
    }

    pub(crate) fn has(&self, number: u64) -> bool {
        let back = self.newest.checked_sub(number);
        back.is_some_and(|back| shift(1, back) & self.seen != 0)
    }

    /// Adds what `other` knows of. The newest 64 of the two are kept.
    pub(crate) fn merge(&mut self, other: Self) {
        let newest = self.newest.max(other.newest);
        self.seen =
            shift(self.seen, newest - self.newest) | shift(other.seen, newest - other.newest);
        self.newest = newest;
    }
}

fn shift(bits: u64, by: u64) -> u64 {
    let by = u32::try_from(by).unwrap_or(u32::MAX);
    bits.checked_shl(by).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merging_keeps_the_newest_64() {
        let mut received = Received::default();
        for number in [3, 1, 66] {
            received.merge(Received::only(number));
        }
        let has: Vec<u64> = (0..100).filter(|&n| received.has(n)).collect();
        assert_eq!(has, [3, 66]);
        received.merge(Received::only(u64::MAX));
        assert!(received.has(u64::MAX) && !received.has(66));
    }
}
