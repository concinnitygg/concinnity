// A host and its clients talking over in-memory connections, for tests.

use std::time::Duration;

use crate::client::{Client, ClientEvent, ClientOutput, EndReason};
use crate::host::{ConnectionId, Host, HostEvent, HostOutput, MachineId};
use crate::limit::PlayerLimit;
use crate::link::Link;
use crate::token::ReturnToken;
use crate::version::{AppFingerprint, Version};
use crate::world::World;

const FRAME: Duration = Duration::from_millis(10);
pub(crate) const SOON: Duration = Duration::from_millis(500);

pub(crate) fn version(engine: &str, app: u8) -> Version {
    Version {
        engine: engine.to_string().try_into().unwrap(),
        app: AppFingerprint([app; 32]),
    }
}

pub(crate) struct Peer {
    pub(crate) client: Client,
    pub(crate) connection: ConnectionId,
    pub(crate) is_open: bool,
    // The host closed its end, which the client sees once nothing is left on
    // the way to it.
    is_closing: bool,
    pub(crate) to_host: Link,
    pub(crate) to_client: Link,
    pub(crate) events: Vec<ClientEvent>,
}

pub(crate) struct Net {
    pub(crate) now: Duration,
    pub(crate) host: Host,
    events: Vec<HostEvent>,
    pub(crate) peers: Vec<Peer>,
}

impl Net {
    pub(crate) fn new(limit: usize) -> Self {
        Self::starting_with(World::new(), limit)
    }

    pub(crate) fn starting_with(start: World, limit: usize) -> Self {
        let limit = PlayerLimit::new(limit).unwrap();
        Self {
            now: Duration::ZERO,
            host: Host::new(version("1.0", 1), limit, start, Duration::ZERO),
            events: Vec::new(),
            peers: Vec::new(),
        }
    }

    /// Opens a connection from a new machine and returns the index of the
    /// client on it.
    pub(crate) fn join_as(&mut self, version: &Version, token: Option<ReturnToken>) -> usize {
        self.join_on(MachineId(self.peers.len() as u64), version, token)
    }

    pub(crate) fn join_on(
        &mut self,
        machine: MachineId,
        version: &Version,
        token: Option<ReturnToken>,
    ) -> usize {
        let index = self.peers.len();
        let connection = ConnectionId(index as u64);
        assert!(self.host.connect(connection, machine, self.now));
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

    pub(crate) fn join(&mut self) -> usize {
        self.join_as(&version("1.0", 1), None)
    }

    pub(crate) fn return_with(&mut self, token: Option<ReturnToken>) -> usize {
        self.join_as(&version("1.0", 1), token)
    }

    pub(crate) fn run(&mut self, time: Duration) {
        let end = self.now + time;
        while self.now < end {
            self.now += FRAME;
            self.step();
        }
    }

    pub(crate) fn step(&mut self) {
        let now = self.now;
        for peer in self.peers.iter_mut().filter(|p| p.is_open) {
            while let Some(message) = peer.to_host.receive(now) {
                self.host.receive(peer.connection, &message, now);
            }
        }
        self.host.tick(now);
        while let Some(output) = self.host.next_output() {
            match output {
                HostOutput::Send {
                    connection,
                    lane,
                    message,
                } => peer(&mut self.peers, connection)
                    .to_client
                    .send(lane, message, now),
                HostOutput::Close(connection) => {
                    peer(&mut self.peers, connection).is_closing = true;
                }
                HostOutput::Event(event) => self.events.push(event),
            }
        }
        for peer in &mut self.peers {
            while peer.is_open
                && let Some(message) = peer.to_client.receive(now)
            {
                peer.client.receive(&message, now);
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

    /// Breaks a connection. Both sides are told at once.
    pub(crate) fn cut(&mut self, index: usize) {
        let peer = &mut self.peers[index];
        peer.is_open = false;
        peer.client.disconnect();
        self.host.disconnect(peer.connection, self.now);
    }

    pub(crate) fn take_events(&mut self) -> Vec<HostEvent> {
        std::mem::take(&mut self.events)
    }

    pub(crate) fn end_of(&self, index: usize) -> Option<&EndReason> {
        match self.peers[index].events.last() {
            Some(ClientEvent::Ended(reason)) => Some(reason),
            _ => None,
        }
    }
}

fn peer(peers: &mut [Peer], connection: ConnectionId) -> &mut Peer {
    let mut peers = peers.iter_mut();
    peers.find(|p| p.connection == connection).unwrap()
}
