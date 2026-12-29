//! concinnity-net: multiplayer sessions, apart from any engine.
//!
//! One player runs the [`Host`], and everyone else runs a [`Client`]. Neither
//! does any I/O or reads a clock. The caller passes in each message that
//! arrived and the current time, then drains `next_output` for what to send,
//! which connections to close, and what happened.
//!
//! With the `local` feature, the `local` module carries those messages between
//! computers on one local network.
//!
//! To this crate a world is a list of numbered things, each with a position, a
//! velocity, a rotation and some bytes. The host keeps every client's copy of
//! it right, whatever the connection loses.
//!
//! Every message comes from a machine nobody here controls. One that is too
//! large, unreadable or out of place ends that connection and nothing else.

mod client;
mod feed;
mod host;
mod limit;
#[cfg(test)]
mod link;
#[cfg(feature = "local")]
pub mod local;
mod message;
mod playback;
mod received;
mod rotation;
#[cfg(test)]
mod session_tests;
#[cfg(test)]
mod sharing_tests;
mod slot;
#[cfg(test)]
mod test_net;
mod thing;
mod timing;
mod token;
mod version;
mod view;
mod world;

pub use client::{Client, ClientEvent, ClientOutput, EndReason};
pub use host::{ConnectionId, Host, HostEvent, HostOutput, LeaveReason, MachineId};
pub use limit::{InvalidPlayerLimit, MAX_PLAYERS, PlayerLimit};
pub use message::{Lane, MAX_MESSAGE_BYTES, PlayerId, Refusal};
pub use thing::{
    InvalidThing, MAX_DISTANCE, MAX_SPEED, MAX_THING_BYTES, MAX_THINGS, Thing, ThingId,
};
pub use timing::{
    JOIN_TIMEOUT, KEEP_ALIVE_INTERVAL, RETURN_WINDOW, SILENCE_TIMEOUT, UPDATE_INTERVAL,
};
pub use token::ReturnToken;
pub use version::{AppFingerprint, EngineVersion, InvalidEngineVersion, Version};
pub use view::WorldChange;
pub use world::World;
