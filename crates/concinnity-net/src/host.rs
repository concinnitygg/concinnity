use std::collections::VecDeque;
use std::time::Duration;

use crate::limit::PlayerLimit;
use crate::message::decode;
use crate::message::{ClientMessage, HostMessage, JoinRequest, Lane, Message, PlayerId, Refusal};
use crate::timing::{JOIN_TIMEOUT, KEEP_ALIVE_INTERVAL, RETURN_WINDOW, SILENCE_TIMEOUT};
use crate::token::ReturnToken;
use crate::version::{EngineVersion, Version};

// Connections that may be open without having joined yet.
const MAX_WAITING: usize = 32;

// Once this much is waiting to be drained, new connections are turned away. A
// connection adds only a few outputs over its life, so this bounds the queue.
const MAX_QUEUED: usize = 1024;

/// One connection to the host. The caller picks the number, and never uses the
/// same one twice in a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConnectionId(pub u64);

/// What the host wants done, or what happened.
#[derive(Clone, Copy, Debug)]
pub enum HostOutput {
    /// Send this message.
    Send {
        /// Where to send it.
        connection: ConnectionId,
        /// How it has to travel.
        lane: Lane,
        /// What to send.
        message: Message,
    },
    /// Close this connection, once the reliable messages sent before have
    /// been delivered. Limit that wait, because the other side may never
    /// acknowledge them. The host has already forgotten the connection.
    Close(ConnectionId),
    /// Something happened to a player.
    Event(HostEvent),
}

/// Something that happened to a player.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostEvent {
    /// A new player joined.
    Joined(PlayerId),
    /// A player lost their connection. Their place is held for
    /// [`RETURN_WINDOW`].
    Dropped(PlayerId),
    /// A player is back on a new connection. This can come without a
    /// `Dropped`, when they return before the old connection was seen to fail.
    Returned(PlayerId),
    /// A player is gone, and their place with them.
    Left(PlayerId, LeaveReason),
}

/// Why a player is gone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaveReason {
    /// They chose to leave.
    Left,
    /// The host removed them.
    Removed,
    /// They lost their connection and did not return in time.
    DidNotReturn,
    /// They sent something no working client sends.
    BadMessage,
}

/// The host's side of a session: who is in the world, and who may join it.
///
/// Each frame, pass in what arrived, call [`tick`](Self::tick), then drain
/// [`next_output`](Self::next_output). Times are measured from any one fixed
/// moment and must never go backward, or timeouts and keep-alives stall.
#[derive(Debug)]
pub struct Host {
    version: Version,
    limit: PlayerLimit,
    is_open: bool,
    waiting: Vec<Waiting>,
    // Every player but the host, whether or not they are connected.
    seats: Vec<Seat>,
    next_player: u32,
    last_keep_alive: Duration,
    outputs: VecDeque<HostOutput>,
}

// A connection that has not asked to join yet.
#[derive(Debug)]
struct Waiting {
    connection: ConnectionId,
    since: Duration,
}

#[derive(Debug)]
struct Seat {
    player: PlayerId,
    token: ReturnToken,
    presence: Presence,
}

#[derive(Clone, Copy, Debug)]
enum Presence {
    Connected {
        connection: ConnectionId,
        last_heard: Duration,
    },
    Away {
        since: Duration,
    },
}

impl Seat {
    fn connection(&self) -> Option<ConnectionId> {
        match self.presence {
            Presence::Connected { connection, .. } => Some(connection),
            Presence::Away { .. } => None,
        }
    }
}

impl Host {
    /// Opens a world to players running the same `version`.
    pub fn new(version: Version, limit: PlayerLimit, now: Duration) -> Self {
        Self {
            version,
            limit,
            is_open: true,
            waiting: Vec::with_capacity(MAX_WAITING),
            seats: Vec::with_capacity(limit.get()),
            next_player: PlayerId::HOST.0 + 1,
            last_keep_alive: now,
            outputs: VecDeque::new(),
        }
    }

    /// Everyone in the world, the host first. Includes players whose place is
    /// being held.
    pub fn players(&self) -> impl Iterator<Item = PlayerId> {
        std::iter::once(PlayerId::HOST).chain(self.seats.iter().map(|seat| seat.player))
    }

    /// A connection opened. Returns `false` when the host has no room to hear
    /// it out, and the caller should close it.
    #[must_use = "a connection that was turned away has to be closed"]
    pub fn connect(&mut self, connection: ConnectionId, now: Duration) -> bool {
        let has_room = self.waiting.len() < MAX_WAITING && self.outputs.len() < MAX_QUEUED;
        if self.is_open && has_room {
            self.waiting.push(Waiting {
                connection,
                since: now,
            });
        }
        self.is_open && has_room
    }

    /// A connection closed or failed.
    pub fn disconnect(&mut self, connection: ConnectionId, now: Duration) {
        self.waiting.retain(|w| w.connection != connection);
        if let Some(seat) = self.seat_on(connection) {
            seat.presence = Presence::Away { since: now };
            let player = seat.player;
            self.event(HostEvent::Dropped(player));
        }
    }

    /// A message arrived. One from a connection the host has closed is
    /// ignored.
    pub fn receive(&mut self, connection: ConnectionId, bytes: &[u8], now: Duration) {
        let message = decode(bytes);
        if let Some(at) = self.waiting.iter().position(|w| w.connection == connection) {
            // A keep-alive does not count as asking to join.
            if matches!(message, Some(ClientMessage::KeepAlive)) {
                return;
            }
            self.waiting.swap_remove(at);
            if let Some(ClientMessage::Hello { engine, request }) = message {
                self.answer(connection, &engine, request, now);
            } else {
                self.outputs.push_back(HostOutput::Close(connection));
            }
        } else if let Some(seat) = self.seat_on(connection) {
            let player = seat.player;
            match message {
                Some(ClientMessage::KeepAlive) => {
                    seat.presence = Presence::Connected {
                        connection,
                        last_heard: now,
                    };
                }
                Some(ClientMessage::Leave) => self.vacate(player, LeaveReason::Left),
                Some(ClientMessage::Hello { .. }) | None => {
                    self.vacate(player, LeaveReason::BadMessage);
                }
            }
        }
    }

    /// Lets time pass. Call it once a frame, after the messages that arrived.
    pub fn tick(&mut self, now: Duration) {
        let Self {
            waiting,
            seats,
            outputs,
            ..
        } = self;
        waiting.retain(|w| {
            let in_time = now.saturating_sub(w.since) < JOIN_TIMEOUT;
            if !in_time {
                outputs.push_back(HostOutput::Close(w.connection));
            }
            in_time
        });
        seats.retain_mut(|seat| match seat.presence {
            Presence::Connected {
                connection,
                last_heard,
            } => {
                if now.saturating_sub(last_heard) >= SILENCE_TIMEOUT {
                    seat.presence = Presence::Away { since: now };
                    outputs.push_back(HostOutput::Close(connection));
                    outputs.push_back(HostOutput::Event(HostEvent::Dropped(seat.player)));
                }
                true
            }
            Presence::Away { since } => {
                let held = now.saturating_sub(since) < RETURN_WINDOW;
                if !held {
                    let left = HostEvent::Left(seat.player, LeaveReason::DidNotReturn);
                    outputs.push_back(HostOutput::Event(left));
                }
                held
            }
        });
        if now.saturating_sub(self.last_keep_alive) >= KEEP_ALIVE_INTERVAL {
            self.last_keep_alive = now;
            let message = Message::encode(&HostMessage::KeepAlive);
            for connection in seats.iter().filter_map(Seat::connection) {
                outputs.push_back(HostOutput::Send {
                    connection,
                    lane: Lane::Datagram,
                    message,
                });
            }
        }
    }

    /// Takes a player out of the world, and tells them so. Returns `false` for
    /// the host and for anyone not in the world.
    pub fn remove(&mut self, player: PlayerId) -> bool {
        let is_seated = self.seats.iter().any(|seat| seat.player == player);
        self.vacate(player, LeaveReason::Removed);
        is_seated
    }

    /// Ends the session for everyone. Nobody can join after this.
    pub fn close(&mut self) {
        self.is_open = false;
        let waiting = std::mem::take(&mut self.waiting);
        let seated = std::mem::take(&mut self.seats);
        let seated = seated.iter().filter_map(Seat::connection);
        for connection in waiting.iter().map(|w| w.connection).chain(seated) {
            self.send(connection, &HostMessage::Closed);
            self.outputs.push_back(HostOutput::Close(connection));
        }
    }

    /// The next thing to do, oldest first. Drain it every frame.
    pub fn next_output(&mut self) -> Option<HostOutput> {
        self.outputs.pop_front()
    }

    fn answer(
        &mut self,
        connection: ConnectionId,
        engine: &EngineVersion,
        request: &[u8],
        now: Duration,
    ) {
        match self.admit(connection, engine, request, now) {
            Ok((event, message)) => {
                self.send(connection, &message);
                self.event(event);
            }
            Err(refusal) => {
                self.send(connection, &HostMessage::Refused(refusal));
                self.outputs.push_back(HostOutput::Close(connection));
            }
        }
    }

    fn admit(
        &mut self,
        connection: ConnectionId,
        engine: &EngineVersion,
        request: &[u8],
        now: Duration,
    ) -> Result<(HostEvent, HostMessage), Refusal> {
        if *engine != self.version.engine {
            let host = self.version.engine.clone();
            return Err(Refusal::DifferentEngine { host });
        }
        let request: JoinRequest = decode(request).ok_or(Refusal::Unreadable)?;
        if request.app != self.version.app {
            return Err(Refusal::DifferentApp);
        }
        let presence = Presence::Connected {
            connection,
            last_heard: now,
        };
        if let Some(token) = request.token {
            let mut seats = self.seats.iter_mut();
            let seat = seats
                .find(|seat| seat.token.matches(&token))
                .ok_or(Refusal::PlaceGone)?;
            let old = seat.connection();
            seat.presence = presence;
            let player = seat.player;
            if let Some(old) = old {
                self.outputs.push_back(HostOutput::Close(old));
            }
            let welcome = HostMessage::Welcome { player, token };
            return Ok((HostEvent::Returned(player), welcome));
        }
        // The host takes one of the places.
        if self.seats.len() + 1 >= self.limit.get() {
            return Err(Refusal::Full);
        }
        let token = ReturnToken::random().ok_or(Refusal::Unavailable)?;
        let player = PlayerId(self.next_player);
        self.next_player = self
            .next_player
            .checked_add(1)
            .ok_or(Refusal::Unavailable)?;
        self.seats.push(Seat {
            player,
            token,
            presence,
        });
        let welcome = HostMessage::Welcome { player, token };
        Ok((HostEvent::Joined(player), welcome))
    }

    // Gives up a player's place, and closes their connection if they have one.
    fn vacate(&mut self, player: PlayerId, reason: LeaveReason) {
        let Some(at) = self.seats.iter().position(|seat| seat.player == player) else {
            return;
        };
        let seat = self.seats.remove(at);
        if let Some(connection) = seat.connection() {
            if reason == LeaveReason::Removed {
                self.send(connection, &HostMessage::Removed);
            }
            self.outputs.push_back(HostOutput::Close(connection));
        }
        self.event(HostEvent::Left(player, reason));
    }

    fn seat_on(&mut self, connection: ConnectionId) -> Option<&mut Seat> {
        let mut seats = self.seats.iter_mut();
        seats.find(|seat| seat.connection() == Some(connection))
    }

    fn send(&mut self, connection: ConnectionId, message: &HostMessage) {
        self.outputs.push_back(HostOutput::Send {
            connection,
            lane: Lane::Reliable,
            message: Message::encode(message),
        });
    }

    fn event(&mut self, event: HostEvent) {
        self.outputs.push_back(HostOutput::Event(event));
    }
}
