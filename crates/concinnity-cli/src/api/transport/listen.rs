//! The loopback listener behind the HTTP transport. Each connection carries one
//! request and is answered on a thread of its own, so a slow client or a long
//! call never holds up another.

use std::io::{self, BufReader};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use concinnity_host::thread::{ThreadRole, set_current_thread_role};

use super::http;
use super::server::{Executor, Server};

// A client that opens a connection and stalls lets go of its thread after this.
const CONNECTION_TIMEOUT: Duration = Duration::from_secs(10);

/// Bind `port` on this machine's loopback address only, so nothing off this
/// machine reaches the server.
pub(in crate::api) fn bind(port: u16) -> io::Result<TcpListener> {
    TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| io::Error::new(e.kind(), format!("could not listen on port {port}: {e}")))
}

/// Answer `listener`'s connections on a detached thread, which lasts as long as
/// the process.
pub(in crate::api) fn spawn<E>(listener: TcpListener, server: Arc<Server<E>>) -> io::Result<()>
where
    E: Executor + Send + Sync + 'static,
{
    std::thread::Builder::new()
        .name("api-http".to_string())
        .spawn(move || {
            set_current_thread_role(ThreadRole::Background);
            accept(&listener, &server);
        })?;
    Ok(())
}

fn accept<E>(listener: &TcpListener, server: &Arc<Server<E>>)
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
        let server = Arc::clone(server);
        let spawned = std::thread::Builder::new()
            .name("api-http-call".to_string())
            .spawn(move || {
                set_current_thread_role(ThreadRole::Background);
                if let Err(e) = answer(stream, &server) {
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
fn answer<E: Executor>(stream: TcpStream, server: &Server<E>) -> io::Result<()> {
    stream.set_read_timeout(Some(CONNECTION_TIMEOUT))?;
    stream.set_write_timeout(Some(CONNECTION_TIMEOUT))?;
    let mut input = BufReader::new(stream.try_clone()?);
    let mut output = stream;
    http::serve(server, &mut input, &mut output)?;
    output.shutdown(Shutdown::Write)
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};

    use serde_json::{Map, Value};

    use super::super::server::Reply;
    use super::*;

    struct Never;

    impl Executor for Never {
        fn call(&self, _name: &str, _arguments: Map<String, Value>, _reply: Reply) {
            unreachable!("these messages never reach a tools/call")
        }
    }

    const PING: &str = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;

    fn post(stream: &mut TcpStream) {
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nContent-Length: {}\r\n\r\n{PING}",
            PING.len()
        )
        .expect("send request");
    }

    #[test]
    fn a_stalled_client_does_not_hold_up_the_next_one() {
        let listener = bind(0).expect("bind loopback");
        let address = listener.local_addr().expect("bound address");
        spawn(listener, Arc::new(Server::new(Vec::new(), Never))).expect("spawn");
        let _stalled = TcpStream::connect(address).expect("connect");

        let mut client = TcpStream::connect(address).expect("connect");
        post(&mut client);
        let mut response = String::new();
        client.read_to_string(&mut response).expect("read");
        assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
    }

    // A child process that inherited the connection holds it open past the
    // server's own close; the reply still ends where the server ends it.
    #[test]
    fn a_reply_ends_while_another_handle_holds_the_connection() {
        let listener = bind(0).expect("bind loopback");
        let mut client =
            TcpStream::connect(listener.local_addr().expect("bound address")).expect("connect");
        let (accepted, _) = listener.accept().expect("accept");
        let inherited = accepted.try_clone().expect("clone");
        post(&mut client);
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");

        answer(accepted, &Server::new(Vec::new(), Never)).expect("serve");
        let mut response = String::new();
        client
            .read_to_string(&mut response)
            .expect("read to the end");

        assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
        drop(inherited);
    }

    #[test]
    fn a_port_in_use_is_named() {
        let listener = bind(0).expect("bind loopback");
        let port = listener.local_addr().expect("bound address").port();
        let refused = bind(port).expect_err("the port is taken").to_string();
        assert!(refused.contains(&port.to_string()), "{refused}");
    }
}
