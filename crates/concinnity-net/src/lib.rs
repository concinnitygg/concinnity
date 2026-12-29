//! concinnity-net: multiplayer sessions, apart from any world or connection.
//!
//! One player runs the [`Host`], and everyone else runs a [`Client`]. Neither
//! does any I/O or reads a clock. The caller passes in each message that
//! arrived and the current time, then drains `next_output` for what to send,
//! which connections to close, and what happened.
//!
//! Every message comes from a machine nobody here controls. One that is too
//! large, unreadable or out of place ends that connection and nothing else.

mod client;
mod host;
mod limit;
#[cfg(test)]
mod link;
mod message;
#[cfg(test)]
mod session_tests;
mod timing;
mod token;
mod version;

pub use client::{Client, ClientEvent, ClientOutput, EndReason};
pub use host::{ConnectionId, Host, HostEvent, HostOutput, LeaveReason};
pub use limit::{InvalidPlayerLimit, MAX_PLAYERS, PlayerLimit};
pub use message::{Lane, MAX_MESSAGE_BYTES, Message, PlayerId, Refusal};
pub use timing::{JOIN_TIMEOUT, KEEP_ALIVE_INTERVAL, RETURN_WINDOW, SILENCE_TIMEOUT};
pub use token::ReturnToken;
pub use version::{AppFingerprint, EngineVersion, InvalidEngineVersion, Version};
