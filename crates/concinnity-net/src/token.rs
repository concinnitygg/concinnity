use std::fmt;

use serde::{Deserialize, Serialize};

/// The secret that lets a player who lost their connection take their place
/// back. The host gives each player their own.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct ReturnToken([u8; 16]);

impl ReturnToken {
    // `None` when the system has no randomness to give.
    pub(crate) fn random() -> Option<Self> {
        let mut bytes = [0; 16];
        getrandom::fill(&mut bytes).ok()?;
        Some(Self(bytes))
    }

    // Takes the same time wherever the tokens differ, so the time to refuse a
    // guess says nothing about how close it was.
    pub(crate) fn matches(&self, other: &Self) -> bool {
        let pairs = self.0.iter().zip(&other.0);
        pairs.fold(0, |diff, (a, b)| diff | (a ^ b)) == 0
    }
}

// Keeps the secret out of logs.
impl fmt::Debug for ReturnToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ReturnToken(..)")
    }
}
