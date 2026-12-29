use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::received::Received;
use crate::rotation::Rotation;
use crate::thing::{MAX_THING_BYTES, Motion, ThingId};
use crate::token::ReturnToken;
use crate::version::{AppFingerprint, EngineVersion};

/// The largest message either side sends or accepts, on either lane. A
/// connection can refuse a longer one before reading it. It fits a QUIC
/// datagram on any internet path, which carries about 1,150 bytes.
pub const MAX_MESSAGE_BYTES: usize = 1024;

// Room for the longest message about the session: a `Hello` with the longest
// engine version, a fingerprint, a token, and a few bytes of framing.
const MAX_SESSION_BYTES: usize = 128;

const _: () = assert!(EngineVersion::MAX_BYTES + 32 + 16 + 8 <= MAX_SESSION_BYTES);
const _: () = assert!(MAX_SESSION_BYTES <= MAX_MESSAGE_BYTES);

// What an `Update` holds besides its changes: its kind, two numbers of up to
// 10 bytes, and a length.
const UPDATE_FRAMING_BYTES: usize = 1 + 10 + 10 + 2;

/// The most bytes of changes that fit in one update.
pub(crate) const MAX_CHANGES_BYTES: usize = MAX_MESSAGE_BYTES - UPDATE_FRAMING_BYTES;

// The longest change: a number, a kind, a life, a motion, a rotation, and a
// thing's bytes with their length.
const _: () = assert!(3 + 1 + 5 + 6 * 5 + 5 + 2 + MAX_THING_BYTES <= MAX_CHANGES_BYTES);

/// How a message has to travel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    /// Arrives, and in the order sent, for as long as the connection lasts.
    Reliable,
    /// May be lost, late or out of order.
    Datagram,
}

/// One player, for as long as their session lasts. Never reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PlayerId(pub(crate) u32);

impl PlayerId {
    /// The player who hosts the world.
    pub const HOST: Self = Self(0);
}

/// Why the host did not let someone in.
// `DifferentEngine` stays first: see `HostMessage`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Error)]
pub enum Refusal {
    /// The two sides run different engine versions.
    #[error("the host runs engine version {host}, and this app runs a different one")]
    DifferentEngine {
        /// The version the host runs.
        host: EngineVersion,
    },
    /// The two sides run different versions of the app.
    #[error("the host runs a different version of this app")]
    DifferentApp,
    /// The world has as many players as it takes.
    #[error("the world is full")]
    Full,
    /// The player's place was given up, so they have to join as a new player.
    #[error("the place in this world is no longer held")]
    PlaceGone,
    /// The host could not read the request.
    #[error("the host could not read the request to join")]
    Unreadable,
    /// The host could not set up a new player.
    #[error("the host could not take another player")]
    Unavailable,
    /// The host removed a player who was on this computer.
    #[error("the host removed this computer from the world")]
    Removed,
    /// This computer already has as many players as one may.
    #[error("too many players are in this world from this computer")]
    TooManyFromMachine,
}

/// What a client tells the host.
///
/// `Hello` stays first and keeps its layout. Another engine version has to be
/// able to read it as far as `engine`, to say that the versions differ.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum ClientMessage<'a> {
    Hello {
        engine: EngineVersion,
        /// An encoded [`JoinRequest`], read only once the engines match.
        request: &'a [u8],
    },
    KeepAlive,
    Leave,
    /// Which updates have arrived.
    Ack(Received),
}

/// The part of `Hello` that may change between engine versions.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct JoinRequest {
    pub(crate) app: AppFingerprint,
    /// Set to take back a place instead of a new one.
    pub(crate) token: Option<ReturnToken>,
}

/// What the host tells a client.
///
/// `Refused` stays first and keeps its layout, for the same reason as
/// [`ClientMessage`].
#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum HostMessage<'a> {
    Refused(Refusal),
    Welcome {
        player: PlayerId,
        token: ReturnToken,
    },
    KeepAlive,
    Removed,
    Closed,
    Update {
        /// Counts the updates sent on this connection, from 1.
        number: u64,
        /// The host's time, in milliseconds since the world opened.
        time: u64,
        /// Encoded pairs of a [`ThingId`] and its [`Change`].
        #[serde(borrow)]
        changes: &'a [u8],
    },
}

/// What one thing is now, whatever it was before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Change<'a> {
    /// It only moved. Sent once the client is known to hold the rest.
    Moved(Motion),
    /// It turned, and may have moved.
    Turned(Motion, Rotation),
    Set {
        /// Differs between two things that used the same number.
        life: u32,
        motion: Motion,
        rotation: Rotation,
        #[serde(borrow)]
        bytes: &'a [u8],
    },
    Removed,
}

/// The bytes of one message about the session.
pub(crate) type SessionMessage = Message<MAX_SESSION_BYTES>;

/// The bytes of one update of the world.
pub(crate) type UpdateMessage = Message<MAX_MESSAGE_BYTES>;

/// The bytes of one message, at most `N`.
#[derive(Clone, Copy)]
pub(crate) struct Message<const N: usize> {
    len: usize,
    bytes: [u8; N],
}

impl<const N: usize> Message<N> {
    pub(crate) const EMPTY: Self = Self {
        len: 0,
        bytes: [0; N],
    };

    pub(crate) fn as_bytes(&self) -> &[u8] {
        self.bytes.get(..self.len).unwrap_or_default()
    }

    pub(crate) fn encode(value: &impl Serialize) -> Self {
        let mut bytes = [0; N];
        let written = postcard::to_slice(value, &mut bytes).map(|used| used.len());
        debug_assert!(written.is_ok(), "a message outgrew its size limit");
        // An empty message is unreadable, so the other side refuses it.
        let len = written.unwrap_or(0);
        Self { len, bytes }
    }
}

impl<const N: usize> fmt::Debug for Message<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Message({} bytes)", self.len)
    }
}

/// Reads the changes in an update, ending with `None` at one that is malformed.
pub(crate) fn decode_changes(
    mut bytes: &[u8],
) -> impl Iterator<Item = Option<(ThingId, Change<'_>)>> {
    // Every change takes at least a byte, so this ends.
    std::iter::from_fn(move || {
        if bytes.is_empty() {
            return None;
        }
        let read = postcard::take_from_bytes(bytes).ok();
        bytes = read.map_or(&[], |(_, rest)| rest);
        Some(read.map(|(change, _)| change))
    })
}

/// Reads one whole message. `None` when it is too large, malformed, or
/// followed by anything else.
pub(crate) fn decode<'a, T: Deserialize<'a>>(bytes: &'a [u8]) -> Option<T> {
    if bytes.len() > MAX_MESSAGE_BYTES {
        return None;
    }
    let (value, rest) = postcard::take_from_bytes(bytes).ok()?;
    rest.is_empty().then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine(text: &str) -> EngineVersion {
        text.to_string().try_into().unwrap()
    }

    // Changing these bytes stops different engine versions from telling each
    // other that they differ.
    #[test]
    fn the_messages_that_cross_engine_versions_keep_their_layout() {
        let hello = SessionMessage::encode(&ClientMessage::Hello {
            engine: engine("1.2"),
            request: &[7, 8],
        });
        assert_eq!(hello.as_bytes(), b"\x00\x031.2\x02\x07\x08");

        let host = engine("1.2");
        let refused =
            SessionMessage::encode(&HostMessage::Refused(Refusal::DifferentEngine { host }));
        assert_eq!(refused.as_bytes(), b"\x00\x00\x031.2");
    }

    #[test]
    fn the_longest_hello_fits_and_reads_back() {
        let request = SessionMessage::encode(&JoinRequest {
            app: AppFingerprint([255; 32]),
            token: ReturnToken::random(),
        });
        let longest = engine(&"9".repeat(EngineVersion::MAX_BYTES));
        let hello = SessionMessage::encode(&ClientMessage::Hello {
            engine: longest.clone(),
            request: request.as_bytes(),
        });
        let Some(ClientMessage::Hello { engine, request }) = decode(hello.as_bytes()) else {
            panic!("the hello did not read back");
        };
        assert_eq!(engine, longest);
        assert!(decode::<JoinRequest>(request).is_some_and(|r| r.token.is_some()));
    }

    #[test]
    fn a_malformed_message_is_refused() {
        let read = |bytes: &[u8]| decode::<ClientMessage<'_>>(bytes).is_some();
        assert!(read(&[1]), "a keep-alive");
        assert!(!read(&[]), "empty");
        assert!(!read(&[9]), "an unknown kind");
        assert!(!read(&[1, 0]), "trailing bytes");
        assert!(!read(b"\x00\x031.2"), "cut short");
        assert!(
            !read(b"\x00\x031.2\xff\xff\xff\xff\x0f\x07"),
            "a false length"
        );
        assert!(!read(b"\x00\x03\xff\xff\xff\x00"), "not text");

        let mut hello = b"\x00\x031.2".to_vec();
        // 1016 bytes of request, whose length takes two bytes, make 1023.
        hello.extend([0xf8, 0x07]);
        hello.resize(1023, 0);
        assert!(read(&hello), "just under the size limit");
        let mut hello = b"\x00\x031.2".to_vec();
        hello.extend([0xfa, 0x07]);
        hello.resize(1025, 0);
        assert!(!read(&hello), "over the size limit");
    }
}
