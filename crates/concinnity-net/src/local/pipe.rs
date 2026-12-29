//! Messages on their way between the caller's thread and one connection.

use std::future::pending;
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use quinn::{Connection, SendStream, VarInt};
use tokio::sync::mpsc::{Receiver, Sender, channel, error::TryRecvError};
use tokio::time::{sleep, timeout};

use crate::message::{Lane, MAX_MESSAGE_BYTES};

/// The most messages that wait in one direction. Past it, datagrams are lost,
/// and a connection with reliable ones to send is given up.
pub(super) const MAX_MESSAGES: usize = 64;

/// How long a closing connection may take to deliver what was sent.
pub(super) const CLOSE_TIMEOUT: Duration = Duration::from_secs(1);

const OUTBOX_BYTES: usize = MAX_MESSAGES * MAX_MESSAGE_BYTES;

/// Copies messages to send into memory that is used again once they are gone.
#[derive(Debug)]
pub(super) struct Outbox(BytesMut);

impl Outbox {
    pub(super) fn new() -> Self {
        Self(BytesMut::with_capacity(OUTBOX_BYTES))
    }

    fn copy(&mut self, message: &[u8]) -> Bytes {
        self.0.extend_from_slice(message);
        self.0.split().freeze()
    }
}

/// The caller's end. Dropping it closes the connection, once the reliable
/// messages sent before have been delivered or [`CLOSE_TIMEOUT`] has passed.
#[derive(Debug)]
pub(super) struct Pipe {
    // `None` once the connection is given up.
    outgoing: Option<Sender<(Lane, Bytes)>>,
    incoming: Receiver<Bytes>,
}

/// The connection's end.
pub(super) struct PipeEnd {
    outgoing: Receiver<(Lane, Bytes)>,
    incoming: Sender<Bytes>,
}

pub(super) enum Received {
    Message(Bytes),
    Nothing,
    /// The connection is over, and everything that arrived has been read.
    Closed,
}

pub(super) fn pipe() -> (Pipe, PipeEnd) {
    let (send_out, outgoing) = channel(MAX_MESSAGES);
    let (send_in, incoming) = channel(MAX_MESSAGES);
    let pipe = Pipe {
        outgoing: Some(send_out),
        incoming,
    };
    let end = PipeEnd {
        outgoing,
        incoming: send_in,
    };
    (pipe, end)
}

impl Pipe {
    pub(super) fn send(&mut self, lane: Lane, message: &[u8], outbox: &mut Outbox) {
        debug_assert!(message.len() <= MAX_MESSAGE_BYTES, "a message is too long");
        let Some(outgoing) = &self.outgoing else {
            return;
        };
        let is_sent = outgoing.try_send((lane, outbox.copy(message))).is_ok();
        if !is_sent && lane == Lane::Reliable {
            self.outgoing = None;
        }
    }

    pub(super) fn receive(&mut self) -> Received {
        if self.outgoing.is_none() {
            return Received::Closed;
        }
        match self.incoming.try_recv() {
            Ok(message) => Received::Message(message),
            Err(TryRecvError::Empty) => Received::Nothing,
            Err(TryRecvError::Disconnected) => Received::Closed,
        }
    }
}

impl PipeEnd {
    /// Resolves once the caller has dropped its end.
    pub(super) async fn dropped(&self) {
        self.incoming.closed().await;
    }

    /// Carries messages until either side closes the connection.
    pub(super) async fn carry(self, connection: Connection) {
        let Self { outgoing, incoming } = self;
        let overdue = async {
            incoming.closed().await;
            sleep(CLOSE_TIMEOUT).await;
        };
        tokio::select! {
            () = send_all(&connection, outgoing) => {}
            () = receive_reliable(&connection, &incoming) => {}
            () = receive_datagrams(&connection, &incoming) => {}
            () = overdue => {}
        }
        connection.close(VarInt::from_u32(0), b"");
    }
}

// Ends once the caller has closed the connection and the other side has
// everything. When the connection fails, `receive_reliable` ends instead, after
// what had arrived.
async fn send_all(connection: &Connection, mut outgoing: Receiver<(Lane, Bytes)>) {
    let Ok(mut stream) = connection.open_uni().await else {
        return pending().await;
    };
    while let Some((lane, message)) = outgoing.recv().await {
        match lane {
            Lane::Reliable => {
                if write(&mut stream, &message).await.is_none() {
                    return pending().await;
                }
            }
            // One that cannot be sent is lost, as any datagram can be.
            Lane::Datagram => drop(connection.send_datagram(message)),
        }
    }
    if stream.finish().is_ok() {
        // The connection closes whether or not the last of it arrived.
        let _delivered = timeout(CLOSE_TIMEOUT, stream.stopped()).await;
    }
}

// A message on the stream follows its length.
async fn write(stream: &mut SendStream, message: &[u8]) -> Option<()> {
    let len = u16::try_from(message.len()).ok()?;
    stream.write_all(&len.to_le_bytes()).await.ok()?;
    stream.write_all(message).await.ok()
}

// Ends when the other side closes the connection, the connection fails, or a
// message is too long.
async fn receive_reliable(connection: &Connection, incoming: &Sender<Bytes>) {
    let Ok(mut stream) = connection.accept_uni().await else {
        return;
    };
    let mut buffer = [0; MAX_MESSAGE_BYTES];
    let mut len = [0; 2];
    while stream.read_exact(&mut len).await.is_ok() {
        let len = usize::from(u16::from_le_bytes(len));
        let Some(message) = buffer.get_mut(..len) else {
            return;
        };
        if stream.read_exact(message).await.is_err() {
            return;
        }
        if incoming
            .send(Bytes::copy_from_slice(message))
            .await
            .is_err()
        {
            // The caller closed it, so `send_all` is about to end.
            return pending().await;
        }
    }
}

// Ends when a message is too long.
async fn receive_datagrams(connection: &Connection, incoming: &Sender<Bytes>) {
    while let Ok(message) = connection.read_datagram().await {
        if message.len() > MAX_MESSAGE_BYTES {
            return;
        }
        // Lost when the caller is behind.
        let _received = incoming.try_send(message);
    }
    pending::<()>().await;
}
