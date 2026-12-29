use thiserror::Error;

/// The most players any world can have, the host included.
pub const MAX_PLAYERS: usize = 32;

// Below two there is nobody to join.
const MIN_PLAYERS: usize = 2;
const DEFAULT_PLAYERS: usize = 8;

const _: () = assert!(MIN_PLAYERS <= DEFAULT_PLAYERS && DEFAULT_PLAYERS <= MAX_PLAYERS);

/// How many players one world takes, the host included. Never more than
/// [`MAX_PLAYERS`], and 8 unless the author says otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlayerLimit(usize);

/// A player limit outside the range a world can have.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("a world takes {MIN_PLAYERS} to {MAX_PLAYERS} players, not {0}")]
pub struct InvalidPlayerLimit(usize);

impl PlayerLimit {
    /// A limit of `players`, the host included.
    ///
    /// # Errors
    ///
    /// When `players` is less than 2 or more than [`MAX_PLAYERS`].
    pub fn new(players: usize) -> Result<Self, InvalidPlayerLimit> {
        if (MIN_PLAYERS..=MAX_PLAYERS).contains(&players) {
            Ok(Self(players))
        } else {
            Err(InvalidPlayerLimit(players))
        }
    }

    /// The number of players, the host included.
    pub fn get(self) -> usize {
        self.0
    }
}

impl Default for PlayerLimit {
    fn default() -> Self {
        Self(DEFAULT_PLAYERS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_stays_between_two_and_the_hard_limit() {
        assert_eq!(PlayerLimit::new(1), Err(InvalidPlayerLimit(1)));
        assert_eq!(PlayerLimit::new(2).map(PlayerLimit::get), Ok(2));
        assert_eq!(PlayerLimit::new(32).map(PlayerLimit::get), Ok(32));
        assert_eq!(PlayerLimit::new(33), Err(InvalidPlayerLimit(33)));
    }
}
