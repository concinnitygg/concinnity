// A host and its clients talking over in-memory connections.

use std::time::Duration;

use crate::client::{Client, ClientEvent, ClientOutput, EndReason};
use crate::host::{ConnectionId, Host, HostEvent, HostOutput, LeaveReason};
use crate::limit::PlayerLimit;
use crate::link::Link;
use crate::message::{ClientMessage, HostMessage, Message, PlayerId, Refusal};
use crate::timing::{JOIN_TIMEOUT, RETURN_WINDOW, SILENCE_TIMEOUT};
use crate::token::ReturnToken;
use crate::version::{AppFingerprint, Version};

const FRAME: Duration = Duration::from_millis(10);
const SOON: Duration = Duration::from_millis(500);

const FIRST: PlayerId = PlayerId(1);
const SECOND: PlayerId = PlayerId(2);

fn version(engine: &str, app: u8) -> Version {
    Version {
        engine: engine.to_string().try_into().unwrap(),
        app: AppFingerprint([app; 32]),
    }
}

struct Peer {
    client: Client,
    connection: ConnectionId,
    is_open: bool,
    // The host closed its end, which the client sees once nothing is left on
    // the way to it.
    is_closing: bool,
    to_host: Link,
    to_client: Link,
    events: Vec<ClientEvent>,
}

struct Net {
    now: Duration,
    host: Host,
    events: Vec<HostEvent>,
    peers: Vec<Peer>,
}

impl Net {
    fn new(limit: usize) -> Self {
        let limit = PlayerLimit::new(limit).unwrap();
        Self {
            now: Duration::ZERO,
            host: Host::new(version("1.0", 1), limit, Duration::ZERO),
            events: Vec::new(),
            peers: Vec::new(),
        }
    }

    /// Opens a connection and returns the index of the client on it.
    fn join_as(&mut self, version: &Version, token: Option<ReturnToken>) -> usize {
        let index = self.peers.len();
        let connection = ConnectionId(index as u64);
        assert!(self.host.connect(connection, self.now));
        self.peers.push(Peer {
            client: Client::new(version, token, self.now),
            connection,
            is_open: true,
            is_closing: false,
            to_host: Link::new(),
            to_client: Link::new(),
            events: Vec::new(),
        });
        index
    }

    fn join(&mut self) -> usize {
        self.join_as(&version("1.0", 1), None)
    }

    fn return_with(&mut self, token: Option<ReturnToken>) -> usize {
        self.join_as(&version("1.0", 1), token)
    }

    fn run(&mut self, time: Duration) {
        let end = self.now + time;
        while self.now < end {
            self.now += FRAME;
            self.step();
        }
    }

    fn step(&mut self) {
        let now = self.now;
        for peer in self.peers.iter_mut().filter(|p| p.is_open) {
            while let Some(message) = peer.to_host.receive(now) {
                self.host.receive(peer.connection, message.as_bytes(), now);
            }
        }
        self.host.tick(now);
        while let Some(output) = self.host.next_output() {
            match output {
                HostOutput::Send {
                    connection,
                    lane,
                    message,
                } => self.peer(connection).to_client.send(lane, message, now),
                HostOutput::Close(connection) => self.peer(connection).is_closing = true,
                HostOutput::Event(event) => self.events.push(event),
            }
        }
        for peer in &mut self.peers {
            while peer.is_open
                && let Some(message) = peer.to_client.receive(now)
            {
                peer.client.receive(message.as_bytes(), now);
            }
            if peer.is_open && peer.is_closing && peer.to_client.is_empty() {
                peer.is_open = false;
                peer.client.disconnect();
            }
            peer.client.tick(now);
            while let Some(output) = peer.client.next_output() {
                match output {
                    ClientOutput::Send { lane, message } => peer.to_host.send(lane, message, now),
                    // The host closes too, once it has read the last message.
                    ClientOutput::Close => {}
                    ClientOutput::Event(event) => peer.events.push(event),
                }
            }
        }
    }

    fn peer(&mut self, connection: ConnectionId) -> &mut Peer {
        let mut peers = self.peers.iter_mut();
        peers.find(|p| p.connection == connection).unwrap()
    }

    /// Breaks a connection. Both sides are told at once.
    fn cut(&mut self, index: usize) {
        let peer = &mut self.peers[index];
        peer.is_open = false;
        peer.client.disconnect();
        self.host.disconnect(peer.connection, self.now);
    }

    fn take_events(&mut self) -> Vec<HostEvent> {
        std::mem::take(&mut self.events)
    }

    fn end_of(&self, index: usize) -> Option<&EndReason> {
        match self.peers[index].events.last() {
            Some(ClientEvent::Ended(reason)) => Some(reason),
            _ => None,
        }
    }
}

#[test]
fn a_player_joins_stays_and_leaves() {
    let mut net = Net::new(8);
    let index = net.join();
    net.run(SOON);
    assert_eq!(net.take_events(), [HostEvent::Joined(FIRST)]);
    assert_eq!(net.peers[index].events, [ClientEvent::Joined(FIRST)]);
    assert!(net.host.players().eq([PlayerId::HOST, FIRST]));

    // Two of every three keep-alives going missing is not a lost connection.
    net.peers[index].to_host.keeps_one_in = 3;
    net.peers[index].to_client.keeps_one_in = 3;
    net.run(SILENCE_TIMEOUT * 3);
    assert_eq!(net.take_events(), []);
    assert_eq!(net.peers[index].client.player(), Some(FIRST));

    net.peers[index].client.leave();
    net.run(SOON);
    let left = HostEvent::Left(FIRST, LeaveReason::Left);
    assert_eq!(net.take_events(), [left]);
    assert!(net.host.players().eq([PlayerId::HOST]));
}

#[test]
fn a_different_engine_or_app_is_turned_away_with_the_reason() {
    let mut net = Net::new(8);
    let engine = net.join_as(&version("2.0", 1), None);
    let app = net.join_as(&version("1.0", 2), None);
    net.run(SOON);
    let host = version("1.0", 1).engine;
    let expected = EndReason::Refused(Refusal::DifferentEngine { host });
    assert_eq!(net.end_of(engine), Some(&expected));
    let expected = EndReason::Refused(Refusal::DifferentApp);
    assert_eq!(net.end_of(app), Some(&expected));
    assert_eq!(net.take_events(), []);
}

#[test]
fn a_full_world_counts_the_host_and_places_being_held() {
    let mut net = Net::new(3);
    let first = net.join();
    net.join();
    net.run(SOON);
    net.cut(first);
    let late = net.join();
    net.run(SOON);
    let full = EndReason::Refused(Refusal::Full);
    assert_eq!(net.end_of(late), Some(&full));

    net.run(RETURN_WINDOW);
    let index = net.join();
    net.run(SOON);
    // A number is never handed out twice.
    assert_eq!(net.peers[index].client.player(), Some(PlayerId(3)));
}

#[test]
fn a_dropped_player_can_return_until_the_window_closes() {
    let mut net = Net::new(8);
    let first = net.join();
    net.run(SOON);
    net.take_events();
    net.cut(first);
    net.run(RETURN_WINDOW / 2);
    assert_eq!(net.end_of(first), Some(&EndReason::ConnectionLost));
    let token = net.peers[first].client.return_token();
    let back = net.return_with(token);
    net.run(SOON);
    assert_eq!(net.peers[back].client.player(), Some(FIRST));
    let expected = [HostEvent::Dropped(FIRST), HostEvent::Returned(FIRST)];
    assert_eq!(net.take_events(), expected);

    net.cut(back);
    net.run(RETURN_WINDOW + SOON);
    let left = HostEvent::Left(FIRST, LeaveReason::DidNotReturn);
    assert_eq!(net.take_events(), [HostEvent::Dropped(FIRST), left]);
    let late = net.return_with(token);
    net.run(SOON);
    let gone = EndReason::Refused(Refusal::PlaceGone);
    assert_eq!(net.end_of(late), Some(&gone));
    assert!(net.peers[late].client.return_token().is_none());
}

#[test]
fn returning_replaces_a_connection_the_host_still_thinks_is_alive() {
    let mut net = Net::new(8);
    let first = net.join();
    net.run(SOON);
    net.take_events();
    let token = net.peers[first].client.return_token();
    let back = net.return_with(token);
    net.run(SOON);
    assert_eq!(net.take_events(), [HostEvent::Returned(FIRST)]);
    assert!(!net.peers[first].is_open);
    assert_eq!(net.peers[back].client.player(), Some(FIRST));

    // The old connection ending does not touch the player on the new one.
    net.host.disconnect(ConnectionId(first as u64), net.now);
    net.run(SOON);
    assert_eq!(net.take_events(), []);
}

#[test]
fn silence_counts_as_a_lost_connection_on_both_sides() {
    let mut net = Net::new(8);
    let index = net.join();
    net.run(SOON);
    net.take_events();
    // The client hears nothing and gives up, while the host still hears it.
    net.peers[index].to_client.keeps_one_in = 0;
    net.run(SILENCE_TIMEOUT + SOON);
    assert_eq!(net.end_of(index), Some(&EndReason::ConnectionLost));
    assert_eq!(net.take_events(), []);
    // The client has gone quiet, and in time the host notices.
    net.run(SILENCE_TIMEOUT);
    assert_eq!(net.take_events(), [HostEvent::Dropped(FIRST)]);
}

#[test]
fn the_host_can_remove_a_player_but_not_itself() {
    let mut net = Net::new(8);
    let first = net.join();
    net.run(SOON);
    let second = net.join();
    net.run(SOON);
    net.take_events();
    let token = net.peers[first].client.return_token();

    assert!(!net.host.remove(PlayerId::HOST));
    assert!(net.host.remove(FIRST));
    assert!(!net.host.remove(FIRST));
    net.run(SOON);
    let left = HostEvent::Left(FIRST, LeaveReason::Removed);
    assert_eq!(net.take_events(), [left]);
    assert_eq!(net.end_of(first), Some(&EndReason::Removed));
    assert_eq!(net.peers[second].client.player(), Some(SECOND));

    let back = net.return_with(token);
    net.run(SOON);
    let gone = EndReason::Refused(Refusal::PlaceGone);
    assert_eq!(net.end_of(back), Some(&gone));
}

#[test]
fn closing_the_world_ends_it_for_everyone() {
    let mut net = Net::new(8);
    let joined = net.join();
    net.run(SOON);
    let joining = net.join();
    net.host.close();
    net.run(SOON);
    assert_eq!(net.end_of(joined), Some(&EndReason::HostClosed));
    assert_eq!(net.end_of(joining), Some(&EndReason::HostClosed));
    assert!(!net.host.connect(ConnectionId(99), net.now));
}

#[test]
fn a_bad_message_ends_only_the_connection_it_came_from() {
    let mut net = Net::new(8);
    let bad = net.join();
    net.run(SOON);
    let good = net.join();
    net.run(SOON);
    net.take_events();

    // Asking to join twice is out of place, though well formed.
    let hello = Message::encode(&ClientMessage::Hello {
        engine: version("1.0", 1).engine,
        request: &[],
    });
    net.host
        .receive(ConnectionId(bad as u64), hello.as_bytes(), net.now);
    let left = HostEvent::Left(FIRST, LeaveReason::BadMessage);
    net.run(SOON);
    assert_eq!(net.take_events(), [left]);
    assert_eq!(net.peers[good].client.player(), Some(SECOND));

    // A stranger with an unreadable request is told so.
    let stranger = ConnectionId(99);
    assert!(net.host.connect(stranger, net.now));
    net.host.receive(stranger, hello.as_bytes(), net.now);
    let refused = Message::encode(&HostMessage::Refused(Refusal::Unreadable));
    assert!(matches!(
        net.host.next_output(),
        Some(HostOutput::Send { message, .. }) if message.as_bytes() == refused.as_bytes()
    ));
    assert!(matches!(net.host.next_output(), Some(HostOutput::Close(c)) if c == stranger));
    // It has been forgotten, so what it still sends does nothing.
    net.host.receive(stranger, hello.as_bytes(), net.now);
    assert!(net.host.next_output().is_none());
}

#[test]
fn the_host_bounds_connections_that_never_join() {
    let mut net = Net::new(8);
    let accepted = (0..1000).filter(|&id| net.host.connect(ConnectionId(id), net.now));
    assert_eq!(accepted.count(), 32);
    // Saying nothing useful does not buy more time.
    let keep_alive = Message::encode(&ClientMessage::KeepAlive);
    let later = JOIN_TIMEOUT;
    net.host
        .receive(ConnectionId(0), keep_alive.as_bytes(), later);
    net.host.tick(later);
    let closed = std::iter::from_fn(|| net.host.next_output())
        .filter(|output| matches!(output, HostOutput::Close(_)));
    assert_eq!(closed.count(), 32);
    assert!(net.host.connect(ConnectionId(1000), later));
}

#[test]
fn the_host_stops_taking_connections_while_its_outputs_pile_up() {
    let mut net = Net::new(8);
    let accepted = (0..5000)
        .map(ConnectionId)
        .take_while(|&connection| {
            let accepted = net.host.connect(connection, net.now);
            net.host.receive(connection, &[], net.now);
            accepted
        })
        .count();
    assert_eq!(accepted, 1024);
}

#[test]
fn a_client_gives_up_on_a_host_that_never_answers_or_answers_badly() {
    let ended = |client: &mut Client| {
        std::iter::from_fn(|| client.next_output()).find_map(|output| match output {
            ClientOutput::Event(ClientEvent::Ended(reason)) => Some(reason),
            _ => None,
        })
    };
    let ours = version("1.0", 1);
    let mut client = Client::new(&ours, None, Duration::ZERO);
    // Keep-alives can arrive before the welcome.
    let keep_alive = Message::encode(&HostMessage::KeepAlive);
    client.receive(keep_alive.as_bytes(), JOIN_TIMEOUT / 2);
    client.tick(JOIN_TIMEOUT);
    assert_eq!(ended(&mut client), Some(EndReason::NoAnswer));

    // The host's own number, sent as if it were this player's.
    let welcome = Message::encode(&HostMessage::Welcome {
        player: PlayerId::HOST,
        token: ReturnToken::random().unwrap(),
    });
    let removed = Message::encode(&HostMessage::Removed);
    for bad in [&[] as &[u8], &[200], welcome.as_bytes(), removed.as_bytes()] {
        let mut client = Client::new(&ours, None, Duration::ZERO);
        client.receive(bad, Duration::ZERO);
        assert_eq!(ended(&mut client), Some(EndReason::BadMessage), "{bad:?}");
        client.receive(keep_alive.as_bytes(), Duration::ZERO);
        assert!(client.next_output().is_none(), "an ended client is quiet");
    }
}
