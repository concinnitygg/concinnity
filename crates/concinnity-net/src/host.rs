use std::collections::VecDeque;
use std::time::Duration;

use crate::feed::{Feed, Pending};
use crate::limit::PlayerLimit;
use crate::message::{ClientMessage, HostMessage, JoinRequest, Lane, PlayerId, Refusal};
use crate::message::{SessionMessage, UpdateMessage, decode};
use crate::thing::{InvalidThing, Thing, ThingId};
use crate::timing::{
    JOIN_TIMEOUT, KEEP_ALIVE_INTERVAL, RETURN_WINDOW, SILENCE_TIMEOUT, UPDATE_INTERVAL,
};
use crate::token::ReturnToken;
use crate::version::{EngineVersion, Version};
use crate::world::World;

// Connections that may be open without having joined yet, in all and from one
// machine. Past either, the one that has waited longest makes room.
const MAX_WAITING: usize = 32;
const MAX_WAITING_PER_MACHINE: usize = 2;

// The most places one machine can have. The second lets a player whose app
// crashed join again while their first place is still held.
const MAX_SEATS_PER_MACHINE: usize = 2;

// Once this much is waiting to be drained, new connections are turned away. A
// connection adds only a few outputs over its life, so this bounds the queue.
const MAX_QUEUED: usize = 1024;

// The most messages of world data one player is sent per update. With 20
// updates a second it holds the upload to about 80 KB a second each.
const MAX_UPDATE_MESSAGES: usize = 4;

/// One connection to the host. The caller picks the number, and never uses the
/// same one twice in a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConnectionId(pub u64);

/// The computer at the other end of a connection. The caller picks the number,
/// the same one for every connection from that computer. The host uses it to
/// limit what one computer can take up, and to keep a removed player out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MachineId(pub u64);

/// What the host wants done, or what happened.
#[derive(Clone, Copy, Debug)]
pub enum HostOutput<'a> {
    /// Send this message.
    Send {
        /// Where to send it.
        connection: ConnectionId,
        /// How it has to travel.
        lane: Lane,
        /// The bytes to send, at most
        /// [`MAX_MESSAGE_BYTES`](crate::MAX_MESSAGE_BYTES).
        message: &'a [u8],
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
    /// They lost their connection and did not return in time, or their place
    /// was given up for a player who joined or returned on their computer.
    DidNotReturn,
    /// They sent something no working client sends.
    BadMessage,
}

// What is waiting to go out, apart from world data, which is written when it
// is asked for.
#[derive(Debug)]
enum Queued {
    Send(ConnectionId, Lane, SessionMessage),
    Close(ConnectionId),
    Event(HostEvent),
}

/// The host's side of a session: what is in the world, who is in it, and who
/// may join it.
///
/// Each frame, pass in what arrived and what changed in the world, call
/// [`tick`](Self::tick), then drain [`next_output`](Self::next_output).
/// Times are measured from any one fixed moment and must never go backward, or
/// timeouts and keep-alives stall.
#[derive(Debug)]
pub struct Host {
    version: Version,
    limit: PlayerLimit,
    is_open: bool,
    waiting: Vec<Waiting>,
    // Every player but the host, whether or not they are connected.
    seats: Vec<Seat>,
    // Machines whose player was removed.
    removed: Vec<MachineId>,
    next_player: u32,
    last_keep_alive: Duration,
    outputs: VecDeque<Queued>,
    // The message handed out last.
    sent: SessionMessage,
    sent_update: UpdateMessage,
    world: World,
    opened: Duration,
    next_update: Duration,
    round: Option<Round>,
    // What the player whose turn it is still has to be sent.
    pending: Vec<Pending>,
}

// One update of every player, as far as it has been drained.
#[derive(Debug)]
struct Round {
    now: Duration,
    // Seats are in the order of their players, so this marks the place.
    player: PlayerId,
    messages_left: usize,
}

// A connection that has not asked to join yet.
#[derive(Debug)]
struct Waiting {
    connection: ConnectionId,
    machine: MachineId,
    since: Duration,
}

#[derive(Debug)]
struct Seat {
    player: PlayerId,
    token: ReturnToken,
    machine: MachineId,
    presence: Presence,
    // Belongs to the connection, so returning starts a new one.
    feed: Feed,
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
    /// Opens a world to players running the same `version`. `start` is what
    /// the app starts with, which every player already has.
    pub fn new(version: Version, limit: PlayerLimit, mut start: World, now: Duration) -> Self {
        start.mark_as_start();
        Self {
            version,
            limit,
            is_open: true,
            waiting: Vec::with_capacity(MAX_WAITING),
            seats: Vec::with_capacity(limit.get()),
            removed: Vec::new(),
            next_player: PlayerId::HOST.0 + 1,
            last_keep_alive: now,
            outputs: VecDeque::new(),
            sent: SessionMessage::EMPTY,
            sent_update: UpdateMessage::EMPTY,
            world: start,
            opened: now,
            next_update: now,
            round: None,
            pending: Vec::new(),
        }
    }

    /// Puts a thing in the world, or updates the one with that number. Setting
    /// what is already there costs nothing.
    ///
    /// # Errors
    ///
    /// When the thing cannot be shared. The world is left as it was.
    pub fn set_thing(&mut self, id: ThingId, thing: Thing<'_>) -> Result<(), InvalidThing> {
        self.world.set(id, thing)
    }

    /// Takes a thing out of the world. Returns `false` when it was not there.
    pub fn remove_thing(&mut self, id: ThingId) -> bool {
        self.world.remove(id)
    }

    /// Everyone in the world, the host first. Includes players whose place is
    /// being held.
    pub fn players(&self) -> impl Iterator<Item = PlayerId> {
        std::iter::once(PlayerId::HOST).chain(self.seats.iter().map(|seat| seat.player))
    }

    /// A connection opened. Returns `false` when the host has no room to hear
    /// it out, and the caller should close it.
    #[must_use = "a connection that was turned away has to be closed"]
    pub fn connect(&mut self, connection: ConnectionId, machine: MachineId, now: Duration) -> bool {
        if !self.is_open || self.outputs.len() >= MAX_QUEUED {
            return false;
        }
        let of_machine = |w: &Waiting| w.machine == machine;
        let from_machine = self.waiting.iter().filter(|w| of_machine(w)).count();
        // The list is in the order they opened, so the first is the oldest.
        let crowded_out = if from_machine >= MAX_WAITING_PER_MACHINE {
            self.waiting.iter().position(of_machine)
        } else {
            (self.waiting.len() >= MAX_WAITING).then_some(0)
        };
        if let Some(at) = crowded_out {
            let oldest = self.waiting.remove(at);
            self.outputs.push_back(Queued::Close(oldest.connection));
        }
        self.waiting.push(Waiting {
            connection,
            machine,
            since: now,
        });
        true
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
            let Waiting { machine, .. } = self.waiting.remove(at);
            if let Some(ClientMessage::Hello { engine, request }) = message {
                self.answer(connection, machine, &engine, request, now);
            } else {
                self.outputs.push_back(Queued::Close(connection));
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
                Some(ClientMessage::Ack(received)) if seat.feed.has_sent(received) => {
                    if seat.feed.acknowledge(received) {
                        seat.presence = Presence::Connected {
                            connection,
                            last_heard: now,
                        };
                    }
                }
                Some(ClientMessage::Leave) => self.vacate(player, LeaveReason::Left),
                Some(ClientMessage::Hello { .. } | ClientMessage::Ack(_)) | None => {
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
                outputs.push_back(Queued::Close(w.connection));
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
                    outputs.push_back(Queued::Close(connection));
                    outputs.push_back(Queued::Event(HostEvent::Dropped(seat.player)));
                }
                true
            }
            Presence::Away { since } => {
                let held = now.saturating_sub(since) < RETURN_WINDOW;
                if !held {
                    let left = HostEvent::Left(seat.player, LeaveReason::DidNotReturn);
                    outputs.push_back(Queued::Event(left));
                }
                held
            }
        });
        if now.saturating_sub(self.last_keep_alive) >= KEEP_ALIVE_INTERVAL {
            self.last_keep_alive = now;
            let message = SessionMessage::encode(&HostMessage::KeepAlive);
            for connection in seats.iter().filter_map(Seat::connection) {
                outputs.push_back(Queued::Send(connection, Lane::Datagram, message));
            }
        }
        if now >= self.next_update {
            // Keeps the pace, unless a frame took longer than an update.
            self.next_update = (self.next_update + UPDATE_INTERVAL).max(now);
            self.round = Some(Round {
                now,
                player: PlayerId::HOST,
                messages_left: 0,
            });
        }
    }

    /// Takes a player out of the world, and tells them so. Nobody can join
    /// from their computer again this session. Returns `false` for the host and
    /// for anyone not in the world.
    pub fn remove(&mut self, player: PlayerId) -> bool {
        let Some(seat) = self.seats.iter().find(|seat| seat.player == player) else {
            return false;
        };
        if !self.removed.contains(&seat.machine) {
            self.removed.push(seat.machine);
        }
        self.vacate(player, LeaveReason::Removed);
        true
    }

    /// Ends the session for everyone. Nobody can join after this.
    pub fn close(&mut self) {
        self.is_open = false;
        let waiting = std::mem::take(&mut self.waiting);
        let seated = std::mem::take(&mut self.seats);
        let seated = seated.iter().filter_map(Seat::connection);
        for connection in waiting.iter().map(|w| w.connection).chain(seated) {
            self.send(connection, &HostMessage::Closed);
            self.outputs.push_back(Queued::Close(connection));
        }
    }

    /// The next thing to do, oldest first, then the world data now due. Drain
    /// it every frame.
    pub fn next_output(&mut self) -> Option<HostOutput<'_>> {
        match self.outputs.pop_front() {
            Some(Queued::Send(connection, lane, message)) => {
                self.sent = message;
                Some(HostOutput::Send {
                    connection,
                    lane,
                    message: self.sent.as_bytes(),
                })
            }
            Some(Queued::Close(connection)) => Some(HostOutput::Close(connection)),
            Some(Queued::Event(event)) => Some(HostOutput::Event(event)),
            None => {
                let connection = self.write_update()?;
                Some(HostOutput::Send {
                    connection,
                    lane: Lane::Datagram,
                    message: self.sent_update.as_bytes(),
                })
            }
        }
    }

    // Writes the next message of world data, and returns who it is for.
    fn write_update(&mut self) -> Option<ConnectionId> {
        let round = self.round.as_mut()?;
        let time = round.now.saturating_sub(self.opened);
        for seat in &mut self.seats {
            let Some(connection) = seat.connection() else {
                continue;
            };
            if seat.player < round.player {
                continue;
            }
            if seat.player > round.player {
                round.player = seat.player;
                round.messages_left = MAX_UPDATE_MESSAGES;
                seat.feed.rank(&self.world, round.now, &mut self.pending);
            }
            if round.messages_left > 0
                && let Some(message) =
                    seat.feed
                        .write(&self.world, &mut self.pending, time, round.now)
            {
                round.messages_left -= 1;
                self.sent_update = message;
                return Some(connection);
            }
        }
        self.round = None;
        None
    }

    fn answer(
        &mut self,
        connection: ConnectionId,
        machine: MachineId,
        engine: &EngineVersion,
        request: &[u8],
        now: Duration,
    ) {
        match self.admit(connection, machine, engine, request, now) {
            Ok((event, message)) => {
                self.send(connection, &message);
                self.event(event);
            }
            Err(refusal) => {
                self.send(connection, &HostMessage::Refused(refusal));
                self.outputs.push_back(Queued::Close(connection));
            }
        }
    }

    fn admit(
        &mut self,
        connection: ConnectionId,
        machine: MachineId,
        engine: &EngineVersion,
        request: &[u8],
        now: Duration,
    ) -> Result<(HostEvent, HostMessage<'static>), Refusal> {
        if *engine != self.version.engine {
            let host = self.version.engine.clone();
            return Err(Refusal::DifferentEngine { host });
        }
        if self.removed.contains(&machine) {
            return Err(Refusal::Removed);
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
            let returning = self.seats.iter().find(|seat| seat.token.matches(&token));
            let player = returning.ok_or(Refusal::PlaceGone)?.player;
            self.make_room(machine, Some(player))?;
            let mut seats = self.seats.iter_mut();
            let seat = seats
                .find(|seat| seat.player == player)
                .ok_or(Refusal::PlaceGone)?;
            let old = seat.connection();
            seat.machine = machine;
            seat.presence = presence;
            seat.feed = Feed::new(now);
            if let Some(old) = old {
                self.outputs.push_back(Queued::Close(old));
            }
            let welcome = HostMessage::Welcome { player, token };
            return Ok((HostEvent::Returned(player), welcome));
        }
        let token = ReturnToken::random().ok_or(Refusal::Unavailable)?;
        self.make_room(machine, None)?;
        let player = PlayerId(self.next_player);
        self.next_player = self
            .next_player
            .checked_add(1)
            .ok_or(Refusal::Unavailable)?;
        self.seats.push(Seat {
            player,
            token,
            machine,
            presence,
            feed: Feed::new(now),
        });
        let welcome = HostMessage::Welcome { player, token };
        Ok((HostEvent::Joined(player), welcome))
    }

    // Makes sure a player on `machine` can have a place, whether a new one or
    // the one they are `returning` to. When there is no room, the place held
    // for another player who dropped from the same machine is given up.
    fn make_room(
        &mut self,
        machine: MachineId,
        returning: Option<PlayerId>,
    ) -> Result<(), Refusal> {
        let is_other = |seat: &&Seat| seat.machine == machine && Some(seat.player) != returning;
        let of_machine = || self.seats.iter().filter(is_other);
        // The host takes one of the places.
        let is_full = returning.is_none() && self.seats.len() + 1 >= self.limit.get();
        let refusal = if is_full {
            Refusal::Full
        } else if of_machine().count() >= MAX_SEATS_PER_MACHINE {
            Refusal::TooManyFromMachine
        } else {
            return Ok(());
        };
        let held = of_machine().find(|seat| seat.connection().is_none());
        let player = held.ok_or(refusal)?.player;
        self.vacate(player, LeaveReason::DidNotReturn);
        Ok(())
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
            self.outputs.push_back(Queued::Close(connection));
        }
        self.event(HostEvent::Left(player, reason));
    }

    fn seat_on(&mut self, connection: ConnectionId) -> Option<&mut Seat> {
        let mut seats = self.seats.iter_mut();
        seats.find(|seat| seat.connection() == Some(connection))
    }

    fn send(&mut self, connection: ConnectionId, message: &HostMessage<'_>) {
        let message = SessionMessage::encode(message);
        self.outputs
            .push_back(Queued::Send(connection, Lane::Reliable, message));
    }

    fn event(&mut self, event: HostEvent) {
        self.outputs.push_back(Queued::Event(event));
    }
}
