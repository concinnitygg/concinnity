use std::net::UdpSocket;
use std::sync::Arc;
use std::thread::JoinHandle;

use bytes::Bytes;
use quinn::{ClientConfig, Endpoint, EndpointConfig, TokioRuntime};
use tokio::time::timeout;

use super::address::{self, Address, Networks};
use super::listener::{OPEN_TIMEOUT, close};
use super::pipe::{MAX_MESSAGES, Outbox, Pipe, PipeEnd, Received, pipe};
use super::world_list::FoundWorld;
use super::{LocalError, thread, transport};
use crate::message::Lane;

/// Something that happened to a connection.
#[derive(Clone, Copy, Debug)]
pub enum ConnectionEvent<'a> {
    /// A message arrived, of at most
    /// [`MAX_MESSAGE_BYTES`](crate::MAX_MESSAGE_BYTES).
    Message(&'a [u8]),
    /// The connection closed, failed, or never opened. Reported once.
    Closed,
}

/// A joining player's connection to a host on the local network.
#[derive(Debug)]
pub struct LocalConnection {
    // `None` once it is closed.
    pipe: Option<Pipe>,
    outbox: Outbox,
    // The message handed out last.
    received: Bytes,
    // How many more messages to hand out this frame.
    left: usize,
    thread: JoinHandle<()>,
}

impl LocalConnection {
    /// Starts connecting to a world. Messages can be sent at once, and leave
    /// when the connection opens.
    ///
    /// # Errors
    ///
    /// When this computer is no longer on the network the world was found on,
    /// or the system refuses.
    pub fn open(world: &FoundWorld) -> Result<Self, LocalError> {
        if !Networks::read()?.contains(world.address) {
            return Err(LocalError::OtherNetwork);
        }
        let config = transport::client(world.key);
        let config = config.ok_or(LocalError::System(std::io::ErrorKind::Other))?;
        let socket = address::open_connection_socket()?;
        let (pipe, end) = pipe();
        let address = world.address;
        let thread = thread::run(move || connect(address, config, socket, end))?;
        Ok(Self {
            pipe: Some(pipe),
            outbox: Outbox::new(),
            received: Bytes::new(),
            left: MAX_MESSAGES,
            thread,
        })
    }

    /// The next thing that happened. Drain it every frame. What arrives while
    /// it is being drained can wait for the next frame, so this always ends.
    pub fn next_event(&mut self) -> Option<ConnectionEvent<'_>> {
        if self.left > 0
            && let Some(pipe) = &mut self.pipe
        {
            match pipe.receive() {
                Received::Message(message) => {
                    self.left -= 1;
                    self.received = message;
                    return Some(ConnectionEvent::Message(&self.received));
                }
                Received::Closed => {
                    self.pipe = None;
                    return Some(ConnectionEvent::Closed);
                }
                Received::Nothing => {}
            }
        }
        self.left = MAX_MESSAGES;
        None
    }

    /// Sends a message. Does nothing when the connection is closed.
    pub fn send(&mut self, lane: Lane, message: &[u8]) {
        if let Some(pipe) = &mut self.pipe {
            pipe.send(lane, message, &mut self.outbox);
        }
    }

    /// Closes the connection, once the reliable messages sent before have been
    /// delivered, and waits for that for up to about two seconds. Dropping the
    /// connection does the same without waiting, so call this before the
    /// process ends.
    pub fn close(self) {
        let Self { pipe, thread, .. } = self;
        drop(pipe);
        // Nothing is left to close if the thread failed.
        let _ended = thread.join();
    }
}

async fn connect(address: Address, config: ClientConfig, socket: UdpSocket, end: PipeEnd) {
    let runtime = Arc::new(TokioRuntime);
    let Ok(endpoint) = Endpoint::new(EndpointConfig::default(), None, socket, runtime) else {
        return;
    };
    let Some(connecting) = address::dial(&endpoint, config, address) else {
        return;
    };
    let opened = tokio::select! {
        opened = timeout(OPEN_TIMEOUT, connecting) => opened.ok(),
        () = end.dropped() => None,
    };
    if let Some(Ok(connection)) = opened {
        end.carry(connection).await;
    }
    close(&endpoint).await;
}
