use std::collections::VecDeque;
use std::time::Duration;

use thiserror::Error;

use crate::message::decode;
use crate::message::{ClientMessage, HostMessage, JoinRequest, Lane, Message, PlayerId, Refusal};
use crate::timing::{JOIN_TIMEOUT, KEEP_ALIVE_INTERVAL, SILENCE_TIMEOUT};
use crate::token::ReturnToken;
use crate::version::Version;

/// What the client wants done, or what happened.
#[derive(Clone, Debug)]
pub enum ClientOutput {
    /// Send this message to the host.
    Send {
        /// How it has to travel.
        lane: Lane,
        /// What to send.
        message: Message,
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

/// A joining player's side of a session, for the life of one connection.
///
/// Each frame, pass in what arrived, call [`tick`](Self::tick), then drain
/// [`next_output`](Self::next_output). Times are measured from any one fixed
/// moment and must never go backward, or timeouts and keep-alives stall.
#[derive(Debug)]
pub struct Client {
    state: State,
    token: Option<ReturnToken>,
    outputs: VecDeque<ClientOutput>,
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
        };
        let app = version.app;
        client.send(&ClientMessage::Hello {
            engine: version.engine.clone(),
            request: Message::encode(&JoinRequest { app, token }).as_bytes(),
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

    /// What to pass to [`Client::new`] to return after losing the connection.
    /// `None` when there is no place to return to.
    pub fn return_token(&self) -> Option<ReturnToken> {
        self.token
    }

    /// The connection closed or failed.
    pub fn disconnect(&mut self) {
        if !matches!(self.state, State::Ended) {
            self.state = State::Ended;
            let lost = ClientEvent::Ended(EndReason::ConnectionLost);
            self.outputs.push_back(ClientOutput::Event(lost));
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
                self.outputs.push_back(ClientOutput::Event(joined));
            }
            (Some(HostMessage::Refused(refusal)), State::Joining { .. }) => {
                self.end(EndReason::Refused(refusal));
            }
            (Some(HostMessage::KeepAlive), State::Joined { last_heard, .. }) => *last_heard = now,
            // It can overtake the welcome, which travels on the other lane.
            (Some(HostMessage::KeepAlive), _) => {}
            (Some(HostMessage::Removed), State::Joined { .. }) => self.end(EndReason::Removed),
            (Some(HostMessage::Closed), _) => self.end(EndReason::HostClosed),
            _ => self.end(EndReason::BadMessage),
        }
    }

    /// Lets time pass. Call it once a frame, after the messages that arrived.
    pub fn tick(&mut self, now: Duration) {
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
                    self.outputs.push_back(ClientOutput::Send {
                        lane: Lane::Datagram,
                        message: Message::encode(&ClientMessage::KeepAlive),
                    });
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
            self.outputs.push_back(ClientOutput::Close);
        }
    }

    /// The next thing to do, oldest first. Drain it every frame.
    pub fn next_output(&mut self) -> Option<ClientOutput> {
        self.outputs.pop_front()
    }

    fn end(&mut self, reason: EndReason) {
        self.state = State::Ended;
        // After any other ending there is no place to return to.
        if !matches!(reason, EndReason::ConnectionLost | EndReason::NoAnswer) {
            self.token = None;
        }
        self.outputs.push_back(ClientOutput::Close);
        let ended = ClientEvent::Ended(reason);
        self.outputs.push_back(ClientOutput::Event(ended));
    }

    fn send(&mut self, message: &ClientMessage<'_>) {
        self.outputs.push_back(ClientOutput::Send {
            lane: Lane::Reliable,
            message: Message::encode(message),
        });
    }
}
