use std::collections::VecDeque;
use std::time::Duration;

use thiserror::Error;

use crate::message::{ClientMessage, HostMessage, JoinRequest, Lane, PlayerId, Refusal};
use crate::message::{SessionMessage, decode};
use crate::received::Received;
use crate::thing::{Thing, ThingId};
use crate::timing::{JOIN_TIMEOUT, KEEP_ALIVE_INTERVAL, SILENCE_TIMEOUT};
use crate::token::ReturnToken;
use crate::version::Version;
use crate::view::{View, WorldChange};

/// What the client wants done, or what happened.
#[derive(Clone, Debug)]
pub enum ClientOutput<'a> {
    /// Send this message to the host.
    Send {
        /// How it has to travel.
        lane: Lane,
        /// The bytes to send, at most
        /// [`MAX_MESSAGE_BYTES`](crate::MAX_MESSAGE_BYTES).
        message: &'a [u8],
    },
    /// Close the connection, once the reliable messages sent before have been
    /// delivered. Limit that wait, because the host may never acknowledge
    /// them.
    Close,
    /// Something happened to the session.
    Event(ClientEvent),
}

/// Something that happened to the session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClientEvent {
    /// The host let this player in.
    Joined(PlayerId),
    /// The session is over for this player.
    Ended(EndReason),
}

/// Why a session is over.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum EndReason {
    /// The host did not let this player in.
    #[error("could not join: {0}")]
    Refused(Refusal),
    /// The host did not answer in time.
    #[error("the host did not answer")]
    NoAnswer,
    /// The connection was lost. The [`ReturnToken`] still holds the place for
    /// a while.
    #[error("the connection to the host was lost")]
    ConnectionLost,
    /// The host removed this player.
    #[error("the host removed you from the world")]
    Removed,
    /// The host ended the session.
    #[error("the host closed the world")]
    HostClosed,
    /// The host sent something no working host sends.
    #[error("the host sent something this app could not read")]
    BadMessage,
}

#[derive(Debug)]
enum Queued {
    Send(Lane, SessionMessage),
    Close,
    Event(ClientEvent),
}

/// A joining player's side of a session, for the life of one connection.
///
/// Each frame, pass in what arrived, call [`tick`](Self::tick), then drain
/// [`next_output`](Self::next_output) and
/// [`next_change`](Self::next_change), and read [`things`](Self::things).
/// What they show is a little behind the host, to smooth over late updates.
/// Times are measured from any one fixed moment and must never go backward, or
/// timeouts and keep-alives stall.
#[derive(Debug)]
pub struct Client {
    state: State,
    token: Option<ReturnToken>,
    outputs: VecDeque<Queued>,
    // The message handed out last.
    sent: SessionMessage,
    // Which updates arrived, and whether the host has yet to be told.
    received: Received,
    is_ack_due: bool,
    view: View,
}

#[derive(Clone, Copy, Debug)]
enum State {
    Joining {
        since: Duration,
    },
    Joined {
        player: PlayerId,
        last_heard: Duration,
        last_keep_alive: Duration,
    },
    Ended,
}

impl Client {
    /// Asks to join over a connection that just opened. Pass the token from an
    /// earlier session to take back the place it holds, or `None` to join as a
    /// new player.
    pub fn new(version: &Version, token: Option<ReturnToken>, now: Duration) -> Self {
        let mut client = Self {
            state: State::Joining { since: now },
            token,
            outputs: VecDeque::new(),
            sent: SessionMessage::EMPTY,
            received: Received::default(),
            is_ack_due: false,
            view: View::default(),
        };
        let app = version.app;
        client.send(&ClientMessage::Hello {
            engine: version.engine.clone(),
            request: SessionMessage::encode(&JoinRequest { app, token }).as_bytes(),
        });
        client
    }

    /// This player, once the host has let them in and until the session ends.
    pub fn player(&self) -> Option<PlayerId> {
        match self.state {
            State::Joined { player, .. } => Some(player),
            State::Joining { .. } | State::Ended => None,
        }
    }

    /// What to pass to [`Client::new`] to return after losing the connection,
    /// or after a return that [`Refusal::TooManyFromMachine`] turned away.
    /// `None` when there is no place to return to.
    pub fn return_token(&self) -> Option<ReturnToken> {
        self.token
    }

    /// The connection closed or failed.
    pub fn disconnect(&mut self) {
        if !matches!(self.state, State::Ended) {
            self.state = State::Ended;
            let lost = ClientEvent::Ended(EndReason::ConnectionLost);
            self.outputs.push_back(Queued::Event(lost));
        }
    }

    /// A message arrived from the host.
    pub fn receive(&mut self, bytes: &[u8], now: Duration) {
        if matches!(self.state, State::Ended) {
            return;
        }
        match (decode(bytes), &mut self.state) {
            (Some(HostMessage::Welcome { player, token }), State::Joining { .. })
                if player != PlayerId::HOST =>
            {
                self.token = Some(token);
                self.state = State::Joined {
                    player,
                    last_heard: now,
                    last_keep_alive: now,
                };
                let joined = ClientEvent::Joined(player);
                self.outputs.push_back(Queued::Event(joined));
            }
            (Some(HostMessage::Refused(refusal)), State::Joining { .. }) => {
                self.end(EndReason::Refused(refusal));
            }
            (Some(HostMessage::KeepAlive), State::Joined { last_heard, .. }) => *last_heard = now,
            // It can overtake the welcome, which travels on the other lane.
            (Some(HostMessage::KeepAlive), _) => {}
            // The first updates can overtake the welcome too.
            (
                Some(HostMessage::Update {
                    number,
                    time,
                    changes,
                }),
                _,
            ) => {
                let time = Duration::from_millis(time);
                if self.view.update(number, time, changes, now) {
                    // An old update does not show the host is still there.
                    if number > self.received.newest
                        && let State::Joined { last_heard, .. } = &mut self.state
                    {
                        *last_heard = now;
                    }
                    self.received.merge(Received::only(number));
                    self.is_ack_due = true;
                } else {
                    self.end(EndReason::BadMessage);
                }
            }
            (Some(HostMessage::Removed), State::Joined { .. }) => self.end(EndReason::Removed),
            (Some(HostMessage::Closed), _) => self.end(EndReason::HostClosed),
            _ => self.end(EndReason::BadMessage),
        }
    }

    /// Lets time pass. Call it once a frame, after the messages that arrived.
    pub fn tick(&mut self, now: Duration) {
        self.view.advance(now);
        match &mut self.state {
            State::Joining { since } => {
                if now.saturating_sub(*since) >= JOIN_TIMEOUT {
                    self.end(EndReason::NoAnswer);
                }
            }
            State::Joined {
                last_heard,
                last_keep_alive,
                ..
            } => {
                if now.saturating_sub(*last_heard) >= SILENCE_TIMEOUT {
                    self.end(EndReason::ConnectionLost);
                } else if now.saturating_sub(*last_keep_alive) >= KEEP_ALIVE_INTERVAL {
                    *last_keep_alive = now;
                    let message = SessionMessage::encode(&ClientMessage::KeepAlive);
                    self.outputs
                        .push_back(Queued::Send(Lane::Datagram, message));
                }
            }
            State::Ended => {}
        }
    }

    /// Leaves the world for good, giving up the place in it.
    pub fn leave(&mut self) {
        if !matches!(self.state, State::Ended) {
            self.state = State::Ended;
            self.token = None;
            self.send(&ClientMessage::Leave);
            self.outputs.push_back(Queued::Close);
        }
    }

    /// The next thing to do, oldest first. Drain it every frame.
    pub fn next_output(&mut self) -> Option<ClientOutput<'_>> {
        let (lane, message) = match self.outputs.pop_front() {
            Some(Queued::Send(lane, message)) => (lane, message),
            Some(Queued::Close) => return Some(ClientOutput::Close),
            Some(Queued::Event(event)) => return Some(ClientOutput::Event(event)),
            None if self.is_ack_due && !matches!(self.state, State::Ended) => {
                self.is_ack_due = false;
                let ack = ClientMessage::Ack(self.received);
                (Lane::Datagram, SessionMessage::encode(&ack))
            }
            None => return None,
        };
        self.sent = message;
        Some(ClientOutput::Send {
            lane,
            message: self.sent.as_bytes(),
        })
    }

    /// The next change to what is in the world, apart from movement. Drain it
    /// every frame.
    pub fn next_change(&mut self) -> Option<WorldChange> {
        self.view.next_change()
    }

    /// Everything the host has shared, as it is now. A thing the app starts
    /// with is not here until something about it changes.
    pub fn things(&self) -> impl Iterator<Item = (ThingId, Thing<'_>)> {
        self.view.things()
    }

    /// One of [`things`](Self::things).
    pub fn thing(&self, id: ThingId) -> Option<Thing<'_>> {
        self.view.thing(id)
    }

    fn end(&mut self, reason: EndReason) {
        self.state = State::Ended;
        // After any other ending the place is gone, or out of this computer's
        // reach.
        let keeps_place = matches!(
            reason,
            EndReason::ConnectionLost
                | EndReason::NoAnswer
                | EndReason::Refused(Refusal::TooManyFromMachine)
        );
        if !keeps_place {
            self.token = None;
        }
        self.outputs.push_back(Queued::Close);
        let ended = ClientEvent::Ended(reason);
        self.outputs.push_back(Queued::Event(ended));
    }

    fn send(&mut self, message: &ClientMessage<'_>) {
        let message = SessionMessage::encode(message);
        self.outputs
            .push_back(Queued::Send(Lane::Reliable, message));
    }
}
