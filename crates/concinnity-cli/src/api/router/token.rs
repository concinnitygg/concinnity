//! The secrets a server makes each time it starts: the token every client but
//! a page loading the UI's own files has to present, and the proof the server
//! answers a token holder with.

use std::io;

// Bytes of randomness, written as twice as many hex digits.
const BYTES: usize = 32;

const DIGITS: &[u8; 16] = b"0123456789abcdef";

/// A server's secret, as hex digits.
#[derive(Clone, PartialEq, Eq)]
pub(in crate::api) struct Token(String);

impl Token {
    /// A secret no other server has, from the operating system's randomness.
    ///
    /// # Errors
    ///
    /// When the operating system has no randomness to give.
    pub(in crate::api) fn generate() -> io::Result<Self> {
        let mut bytes = [0u8; BYTES];
        getrandom::fill(&mut bytes).map_err(|e| {
            io::Error::other(format!("no randomness for the server's secrets: {e}"))
        })?;
        let digits = bytes
            .iter()
            .flat_map(|byte| [byte >> 4, byte & 0xf])
            .map(|digit| char::from(DIGITS[usize::from(digit)]));
        Ok(Self(digits.collect()))
    }

    /// A secret another process made, as it recorded it.
    pub(in crate::api) fn from_hex(hex: String) -> Self {
        Self(hex)
    }

    pub(in crate::api) fn as_str(&self) -> &str {
        &self.0
    }

    /// Whether `presented` is this token, in time that does not depend on
    /// where the two differ.
    pub(in crate::api) fn matches(&self, presented: &str) -> bool {
        let (ours, theirs) = (self.0.as_bytes(), presented.as_bytes());
        ours.len() == theirs.len()
            && ours
                .iter()
                .zip(theirs)
                .fold(0u8, |differ, (a, b)| differ | (a ^ b))
                == 0
    }
}

/// A server's two secrets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::api) struct Secrets {
    /// What a client presents.
    pub(in crate::api) token: Token,
    /// What the server answers a client that presented the token with, so the
    /// client knows it reached the server that recorded both.
    pub(in crate::api) proof: Token,
}

impl Secrets {
    /// Two new secrets.
    ///
    /// # Errors
    ///
    /// When the operating system has no randomness to give.
    pub(in crate::api) fn generate() -> io::Result<Self> {
        Ok(Self {
            token: Token::generate()?,
            proof: Token::generate()?,
        })
    }
}

// Never printed by accident.
impl std::fmt::Debug for Token {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Token(..)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_token_is_new_and_hex() {
        let (a, b) = (Token::generate().unwrap(), Token::generate().unwrap());
        assert_ne!(a, b);
        assert_eq!(a.as_str().len(), 2 * BYTES);
        assert!(a.as_str().bytes().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn only_the_same_digits_match() {
        let token = Token::generate().unwrap();
        assert!(token.matches(token.as_str()));
        let mut other = token.as_str().to_string();
        other.replace_range(..1, if other.starts_with('0') { "1" } else { "0" });
        for presented in [other.as_str(), "", &token.as_str()[1..]] {
            assert!(!token.matches(presented), "{presented}");
        }
        assert_eq!(format!("{token:?}"), "Token(..)");
    }
}
