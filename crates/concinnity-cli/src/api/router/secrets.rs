//! The secrets a server makes each time it starts: the token every client but
//! a page loading the UI's own files has to present, and the proof the server
//! answers a token holder with.

use std::io;

use crate::api::agent::token::Token;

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
