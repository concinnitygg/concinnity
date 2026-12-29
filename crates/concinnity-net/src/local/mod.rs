//! Encrypted connections between computers on one local network, and the list
//! of worlds on it.
//!
//! A host opens a [`LocalListener`]. A joining player finds it with a
//! [`WorldSearch`] and opens a [`LocalConnection`]. Each works on a thread of
//! its own, and hands over what arrived when asked.
//!
//! # Only on the local network
//!
//! Every packet is marked to be dropped by the first router it meets. A
//! connection or a search from an address outside this computer's own IPv4
//! networks is ignored. A VPN that acts like a local network counts as one.
//!
//! # Addresses
//!
//! Two computers cannot talk without knowing each other's local address, but
//! nothing here shows, logs, saves or returns one.
//!
//! # What the encryption proves
//!
//! Nobody else on the network can read or change what is sent. A joining
//! player reaches the host that answered the search, and reaches the same one
//! when they return to the same [`FoundWorld`]. Nothing proves who that host
//! is: anyone on the network can offer a world under any name. The host learns
//! nothing certain about who joins either. A [`MachineId`](crate::MachineId)
//! stands for an address on the network, which its owner can change.

mod address;
mod announcement;
mod connection;
mod gate;
mod identity;
mod listener;
mod pipe;
mod search;
mod thread;
mod transport;
mod world_list;

use std::io;

use thiserror::Error;

pub use announcement::{AppId, InvalidWorldName, WorldName};
pub use connection::{ConnectionEvent, LocalConnection};
pub use listener::{ListenerEvent, LocalListener};
pub use search::WorldSearch;
pub use world_list::FoundWorld;

/// Why something could not be opened on the local network.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum LocalError {
    /// This computer is on no local network.
    #[error("this computer is not on a local network")]
    NoNetwork,
    /// This computer has left the network the world is on.
    #[error("this computer is no longer on the same network as that world")]
    OtherNetwork,
    /// Another program uses the port that searches arrive on.
    #[error("another program is using the port that finding worlds needs")]
    PortTaken,
    /// The system refused, for a reason of its own.
    #[error("the system did not allow the connection: {0}")]
    System(io::ErrorKind),
}

impl From<io::Error> for LocalError {
    // Keeps only the kind, because an error can say anything in its text.
    fn from(error: io::Error) -> Self {
        Self::System(error.kind())
    }
}
