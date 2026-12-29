//! The loopback listener the router answers on. Each connection carries one
//! request and is answered on a thread of its own, so a slow client or a long
//! call never holds up another.

use std::io::{self, BufReader, Read};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use concinnity_host::thread::{ThreadRole, set_current_thread_role};

use super::super::transport::server::Executor;
use super::Router;
use super::peer::Peer;

// A client that opens a connection and stalls lets go of its thread after this.
const CONNECTION_TIMEOUT: Duration = Duration::from_secs(10);

// How long a connection is held after its response, reading what the client
// still sends, and how much of it is read: closing on unread bytes resets the
// connection, which can lose the response before the client reads it.
const LINGER: Duration = Duration::from_secs(1);
const LINGER_BYTES: u64 = 1 << 20;

// How many ports after the asked one are tried when it is taken.
const PORT_TRIES: u16 = 16;

/// Which port to listen on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::api) enum Port {
    /// This one or none; 0 for any free one.
    Exact(u16),
    /// This one, or the next free one after it.
    From(u16),
}

/// Bind `port` on this machine's loopback address only, so nothing off this
/// machine reaches the server.
pub(in crate::api) fn bind(port: Port) -> io::Result<TcpListener> {
    let (first, tries) = match port {
        Port::Exact(port) => (port, 1),
        Port::From(port) => (port, PORT_TRIES),
    };
    let mut taken = None;
    for port in (first..=u16::MAX).take(usize::from(tries)) {
        match TcpListener::bind(("127.0.0.1", port)) {
            Ok(listener) => return Ok(listener),
            Err(e) if e.kind() == io::ErrorKind::AddrInUse => taken = Some(e),
            Err(e) => return Err(refused(port, &e)),
        }
    }
    let e = taken.unwrap_or_else(|| io::Error::from(io::ErrorKind::AddrInUse));
    Err(match port {
        Port::Exact(port) => refused(port, &e),
        Port::From(port) => io::Error::new(
            e.kind(),
            format!(
                "could not listen on ports {port} to {}: {e}",
                port.saturating_add(tries - 1)
            ),
        ),
    })
}

fn refused(port: u16, e: &io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("could not listen on port {port}: {e}"))
}

/// Answer `listener`'s connections on a detached thread, which lasts as long as
/// the process.
pub(in crate::api) fn spawn<E>(listener: TcpListener, router: Arc<Router<E>>) -> io::Result<()>
where
    E: Executor + Send + Sync + 'static,
{
    std::thread::Builder::new()
        .name("api-http".to_string())
        .spawn(move || {
            set_current_thread_role(ThreadRole::Background);
            accept(&listener, &router);
        })?;
    Ok(())
}

fn accept<E>(listener: &TcpListener, router: &Arc<Router<E>>)
where
    E: Executor + Send + Sync + 'static,
{
    for stream in listener.incoming() {
        let stream = match stream {
            Ok(stream) => stream,
            Err(e) => {
                tracing::debug!("http: a connection failed: {e}");
                continue;
            }
        };
        let router = Arc::clone(router);
        let spawned = std::thread::Builder::new()
            .name("api-http-call".to_string())
            .spawn(move || {
                set_current_thread_role(ThreadRole::Background);
                if let Err(e) = answer(stream, &router) {
                    tracing::debug!("http: a client went away: {e}");
                }
            });
        if let Err(e) = spawned {
            tracing::warn!("http: could not answer a connection: {e}");
        }
    }
}

// One request, one response, then an explicit shutdown, since a child process
// that inherited the socket would otherwise hold the connection open.
fn answer<E: Executor>(stream: TcpStream, router: &Router<E>) -> io::Result<()> {
    stream.set_read_timeout(Some(CONNECTION_TIMEOUT))?;
    stream.set_write_timeout(Some(CONNECTION_TIMEOUT))?;
    let peer = Peer::of(&stream);
    let mut input = BufReader::new(stream.try_clone()?);
    let mut output = stream;
    router.respond(peer, &mut input, &mut output)?;
    output.shutdown(Shutdown::Write)?;
    output.set_read_timeout(Some(LINGER))?;
    // The client closing its end, or going quiet, both end the wait.
    drop(io::copy(&mut input.take(LINGER_BYTES), &mut io::sink()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};

    use serde_json::{Map, Value};

    use super::super::super::transport::server::{Reply, Server};
    use super::super::NoPage;
    use super::super::gate::Gate;
    use super::*;
    use crate::api::agent::token::Token;
    use crate::api::backend::Services;

    struct Never;

    impl Executor for Never {
        fn call(&self, _name: &str, _arguments: Map<String, Value>, _reply: Reply) {
            unreachable!("these messages never reach a tools/call")
        }
    }

    const PING: &str = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;

    fn router(port: u16, token: &Token) -> Router<Never> {
        Router::new(
            Gate::new(port, token.clone(), Token::generate().unwrap(), false),
            token,
            Services::admitting(
                Server::new(Vec::new(), Never),
                Server::new(Vec::new(), Never),
            ),
            Arc::new(NoPage),
        )
    }

    fn post(stream: &mut TcpStream, port: u16, token: &Token) {
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\n\
             Content-Length: {}\r\n\r\n{PING}",
            token.as_str(),
            PING.len()
        )
        .expect("send request");
    }

    #[test]
    fn a_stalled_client_does_not_hold_up_the_next_one() {
        let listener = bind(Port::Exact(0)).expect("bind loopback");
        let address = listener.local_addr().expect("bound address");
        let token = Token::generate().unwrap();
        spawn(listener, Arc::new(router(address.port(), &token))).expect("spawn");
        let _stalled = TcpStream::connect(address).expect("connect");

        let mut client = TcpStream::connect(address).expect("connect");
        post(&mut client, address.port(), &token);
        let mut response = String::new();
        client.read_to_string(&mut response).expect("read");
        assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
    }

    // A child process that inherited the connection holds it open past the
    // server's own close; the reply still ends where the server ends it.
    #[test]
    fn a_reply_ends_while_another_handle_holds_the_connection() {
        let listener = bind(Port::Exact(0)).expect("bind loopback");
        let port = listener.local_addr().expect("bound address").port();
        let mut client = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        let (accepted, _) = listener.accept().expect("accept");
        let inherited = accepted.try_clone().expect("clone");
        let token = Token::generate().unwrap();
        post(&mut client, port, &token);
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");

        answer(accepted, &router(port, &token)).expect("serve");
        let mut response = String::new();
        client
            .read_to_string(&mut response)
            .expect("read to the end");

        assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
        drop(inherited);
    }

    #[test]
    fn a_taken_port_is_named_or_passed_over() {
        let listener = bind(Port::Exact(0)).expect("bind loopback");
        let port = listener.local_addr().expect("bound address").port();
        let refused = bind(Port::Exact(port))
            .expect_err("the port is taken")
            .to_string();
        assert!(refused.contains(&port.to_string()), "{refused}");

        let Ok(next) = bind(Port::From(port)) else {
            // Every port after it is taken too; nothing to learn here.
            return;
        };
        assert_ne!(next.local_addr().unwrap().port(), port);
    }
}
