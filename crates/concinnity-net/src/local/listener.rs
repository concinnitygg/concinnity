use std::collections::HashMap;
use std::net::UdpSocket;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use bytes::Bytes;
use quinn::{Connecting, Endpoint, EndpointConfig, Incoming, ServerConfig, TokioRuntime, VarInt};
use tokio::sync::mpsc::{Receiver, Sender, channel};
use tokio::task::{Id, JoinSet};
use tokio::time::{MissedTickBehavior, interval, timeout};

use super::address::{self, FindingSocket, MachineNumbers, Networks};
use super::announcement::{Answer, AppId, QUESTION_BYTES, Question, WorldName};
use super::gate::{Gate, Rate};
use super::identity::Identity;
use super::pipe::{CLOSE_TIMEOUT, MAX_MESSAGES, Outbox, Pipe, Received, pipe};
use super::{LocalError, thread, transport};
use crate::host::{ConnectionId, MachineId};
use crate::message::Lane;

/// How long encrypting a connection may take, on either side.
pub(super) const OPEN_TIMEOUT: Duration = Duration::from_secs(5);

// How often to look at which networks this computer is on.
const NETWORKS_INTERVAL: Duration = Duration::from_secs(2);

/// Something that happened on the local network.
#[derive(Clone, Copy, Debug)]
pub enum ListenerEvent<'a> {
    /// A connection opened.
    Opened(ConnectionId, MachineId),
    /// A message arrived, of at most
    /// [`MAX_MESSAGE_BYTES`](crate::MAX_MESSAGE_BYTES).
    Message(ConnectionId, &'a [u8]),
    /// A connection closed or failed. Not reported for one closed with
    /// [`close_connection`](LocalListener::close_connection).
    Closed(ConnectionId),
}

/// A host's connections to the players on the local network. While it exists,
/// their searches find the world.
///
/// It tells a computer that asks from the same network for the same app what
/// the world is called, and announces nothing otherwise.
#[derive(Debug)]
pub struct LocalListener {
    opened: Receiver<Opened>,
    links: Vec<Link>,
    next_connection: u64,
    outbox: Outbox,
    // The message handed out last.
    received: Bytes,
    // The link being drained, and how many more messages to take from it.
    turn: usize,
    left: usize,
    thread: JoinHandle<()>,
}

#[derive(Debug)]
struct Link {
    connection: ConnectionId,
    pipe: Pipe,
}

#[derive(Debug)]
struct Opened {
    machine: MachineId,
    pipe: Pipe,
}

impl LocalListener {
    /// Opens the world to the local network, listed as `name`.
    ///
    /// # Errors
    ///
    /// When this computer is on no local network, or the system refuses.
    pub fn open(app: AppId, name: WorldName) -> Result<Self, LocalError> {
        let networks = Networks::read()?;
        if networks.is_empty() {
            return Err(LocalError::NoNetwork);
        }
        let unavailable = LocalError::System(std::io::ErrorKind::Other);
        let identity = Identity::generate().ok_or(unavailable)?;
        let config = transport::server(&identity).ok_or(unavailable)?;
        let socket = address::open_connection_socket()?;
        let port = address::port(&socket)?;
        let finding = FindingSocket::answering()?;
        // As many as the gate lets in, so there is always room.
        let (report, opened) = channel(Gate::MAX_OPEN);
        let door = Door {
            networks,
            machines: MachineNumbers::default(),
            start: Instant::now(),
            gate: Gate::new(),
            questions: Rate::new(20, Duration::from_secs(5)),
            app,
            answer: Answer::new(port, identity.key, name),
            report,
        };
        let thread = thread::run(move || listen(door, config, socket, finding))?;
        Ok(Self {
            opened,
            links: Vec::with_capacity(Gate::MAX_OPEN),
            next_connection: 0,
            outbox: Outbox::new(),
            received: Bytes::new(),
            turn: 0,
            left: MAX_MESSAGES,
            thread,
        })
    }

    /// The next thing that happened. Drain it every frame. What arrives while
    /// it is being drained can wait for the next frame, so this always ends.
    pub fn next_event(&mut self) -> Option<ListenerEvent<'_>> {
        if self.turn == 0
            && self.links.len() < Gate::MAX_OPEN
            && let Ok(Opened { machine, pipe }) = self.opened.try_recv()
        {
            let connection = ConnectionId(self.next_connection);
            self.next_connection += 1;
            self.links.push(Link { connection, pipe });
            return Some(ListenerEvent::Opened(connection, machine));
        }
        while let Some(link) = self.links.get_mut(self.turn) {
            if self.left > 0 {
                let connection = link.connection;
                match link.pipe.receive() {
                    Received::Message(message) => {
                        self.left -= 1;
                        self.received = message;
                        return Some(ListenerEvent::Message(connection, &self.received));
                    }
                    Received::Closed => {
                        self.close_connection(connection);
                        return Some(ListenerEvent::Closed(connection));
                    }
                    Received::Nothing => {}
                }
            }
            self.turn += 1;
            self.left = MAX_MESSAGES;
        }
        self.turn = 0;
        None
    }

    /// Sends a message. Does nothing when the connection is closed.
    pub fn send(&mut self, connection: ConnectionId, lane: Lane, message: &[u8]) {
        let mut links = self.links.iter_mut();
        if let Some(link) = links.find(|link| link.connection == connection) {
            link.pipe.send(lane, message, &mut self.outbox);
        }
    }

    /// Closes a connection, once the reliable messages sent before have been
    /// delivered or a second has passed.
    pub fn close_connection(&mut self, connection: ConnectionId) {
        let mut links = self.links.iter();
        let Some(at) = links.position(|link| link.connection == connection) else {
            return;
        };
        self.links.remove(at);
        if at < self.turn {
            self.turn -= 1;
        } else if at == self.turn {
            self.left = MAX_MESSAGES;
        }
    }

    /// Closes every connection as [`close_connection`](Self::close_connection)
    /// does, and waits until that is done, for up to about two seconds.
    /// Dropping the listener does the same without waiting, so call this
    /// before the process ends.
    pub fn close(self) {
        let Self {
            opened,
            links,
            thread,
            ..
        } = self;
        drop((opened, links));
        // Nothing is left to close if the thread failed.
        let _ended = thread.join();
    }
}

// Decides who gets in, and who is told about the world.
struct Door {
    networks: Networks,
    machines: MachineNumbers,
    start: Instant,
    gate: Gate,
    questions: Rate,
    app: AppId,
    answer: Answer,
    report: Sender<Opened>,
}

impl Door {
    // The connection to open, and the machine it counts for.
    fn admit(&mut self, incoming: Incoming) -> Option<(Connecting, MachineId)> {
        let caller = address::caller(&incoming).filter(|c| self.networks.contains(*c));
        let Some(caller) = caller else {
            incoming.ignore();
            return None;
        };
        // Makes sure the caller is where it says, before anything is kept.
        if !incoming.remote_address_validated() {
            // It fails only for one that was already asked to.
            let _asked = incoming.retry();
            return None;
        }
        let machine = self.machines.number(caller);
        if !self.gate.enter(machine, self.start.elapsed()) {
            incoming.refuse();
            return None;
        }
        if let Ok(connecting) = incoming.accept() {
            Some((connecting, machine))
        } else {
            self.gate.leave(machine);
            None
        }
    }

    async fn answer(&mut self, question: &[u8], from: address::Address, socket: &FindingSocket) {
        if !self.networks.contains(from) {
            return;
        }
        let question = Question::decode(question).filter(|q| q.app == self.app);
        let Some(question) = question else {
            return;
        };
        let machine = self.machines.number(from);
        if self.questions.allows(machine, self.start.elapsed()) {
            self.answer.nonce = question.nonce;
            socket.answer(self.answer.encode().as_bytes(), from).await;
        }
    }
}

// Runs until the caller drops the listener.
async fn listen(mut door: Door, config: ServerConfig, socket: UdpSocket, finding: UdpSocket) {
    let config = (EndpointConfig::default(), Some(config));
    let endpoint = Endpoint::new(
        config.0,
        config.1,
        socket,
        std::sync::Arc::new(TokioRuntime),
    );
    let (Ok(endpoint), Ok(finding)) = (endpoint, FindingSocket::new(finding)) else {
        return;
    };
    let mut tasks = JoinSet::new();
    let mut machines: HashMap<Id, MachineId> = HashMap::new();
    let mut look = interval(NETWORKS_INTERVAL);
    look.set_missed_tick_behavior(MissedTickBehavior::Delay);
    // One byte more than a question, to notice a longer packet.
    let mut question = [0; QUESTION_BYTES + 1];
    let report = door.report.clone();
    loop {
        tokio::select! {
            () = report.closed() => break,
            incoming = endpoint.accept() => {
                let Some(incoming) = incoming else {
                    break;
                };
                if let Some((connecting, machine)) = door.admit(incoming) {
                    let task = tasks.spawn(open(connecting, machine, door.report.clone()));
                    machines.insert(task.id(), machine);
                }
            }
            Some(ended) = tasks.join_next_with_id() => {
                let id = ended.map_or_else(|error| error.id(), |(id, ())| id);
                if let Some(machine) = machines.remove(&id) {
                    door.gate.leave(machine);
                }
            }
            received = finding.receive(&mut question) => {
                if let Some((len, from)) = received {
                    let question = question.get(..len).unwrap_or_default();
                    door.answer(question, from, &finding).await;
                }
            }
            _ = look.tick() => {
                if let Ok(networks) = Networks::read() {
                    door.networks = networks;
                }
            }
        }
    }
    let all_ended = async { while tasks.join_next().await.is_some() {} };
    // Each connection limits its own closing too.
    let _in_time = timeout(CLOSE_TIMEOUT, all_ended).await;
    close(&endpoint).await;
}

/// Closes what is still open and lets the other side know.
pub(super) async fn close(endpoint: &Endpoint) {
    endpoint.close(VarInt::from_u32(0), b"");
    let _in_time = timeout(CLOSE_TIMEOUT, endpoint.wait_idle()).await;
}

async fn open(connecting: Connecting, machine: MachineId, report: Sender<Opened>) {
    let Ok(Ok(connection)) = timeout(OPEN_TIMEOUT, connecting).await else {
        return;
    };
    let (pipe, end) = pipe();
    if report.try_send(Opened { machine, pipe }).is_ok() {
        end.carry(connection).await;
    }
}
