//! `concinnity serve`: the host on this thread, with the transports a client
//! reaches it over.

use std::io::{self, BufRead, BufReader, IsTerminal, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use concinnity_engine::launch::LaunchArgs;
use concinnity_host::store::paths::StateTree;
use concinnity_host::thread::{ThreadRole, set_current_thread_role};

use super::host::tools::{self, Defaults};
use super::host::{Calls, Host};
use super::transport::server::Server;
use super::transport::{listen, stdio, stdout};
use crate::session::{Session, SessionSpec};

/// The port the HTTP transport listens on unless the command line names one.
pub(crate) const DEFAULT_HTTP_PORT: u16 = 8777;

/// Serve the API until the client on stdin closes it. With `http`, a stdin that
/// ends without a message had no client, and the server runs until the process
/// is stopped. `http` is the port the HTTP transport listens on, and `launch`
/// what every session starts from. Call it from the main thread, before the
/// process starts another.
///
/// # Errors
///
/// When nothing could reach the server, its port cannot be bound, or stdout
/// cannot be kept for the protocol.
pub(crate) fn serve(http: Option<u16>, launch: LaunchArgs, tree: &StateTree) -> io::Result<()> {
    // A client that spawns this process talks to it over pipes. With a terminal
    // there is none.
    let spawned = !io::stdin().is_terminal();
    if !spawned && http.is_none() {
        return Err(io::Error::other(
            "no client on stdin: an MCP client spawns `concinnity serve`, or pass --http to \
             serve over HTTP",
        ));
    }
    let listener = http.map(listen::bind).transpose()?;
    let protocol = spawned.then(stdout::claim).transpose()?;
    crate::log::install(launch.quiet);
    // Each session opens its own project.
    crate::project::close();

    let graphics_api = launch.graphics_api;
    let mut host = Host::new(
        Defaults {
            project: tree.content_root().to_path_buf(),
            launch,
        },
        open,
    );
    let server = Arc::new(Server::new(tools::list(), host.calls()));
    if let Some(listener) = listener {
        announce(&listener)?;
        listen::spawn(listener, Arc::clone(&server))?;
    }
    if let Some(protocol) = protocol {
        let calls = host.calls();
        std::thread::Builder::new()
            .name("api-stdio".to_string())
            .spawn(move || {
                set_current_thread_role(ThreadRole::Background);
                let input = BufReader::new(io::stdin());
                attend(&server, &calls, input, protocol, http.is_some());
            })?;
    }
    // Once the transports answer, since it may probe a device. Sessions ask for
    // what the process got, which is the native API when the one asked for
    // cannot run here.
    if let Some(api) = graphics_api {
        host.render_with(concinnity_runtime::platform::select(Some(api)));
    }
    host.run();
    Ok(())
}

// Serve the client on `input`, and hang up once it is gone. One that never said
// anything was not a client, so a server `also_http` reaches goes on.
pub(super) fn attend<R: BufRead, W: Write + Send + 'static>(
    server: &Server<Calls>,
    calls: &Calls,
    input: R,
    output: W,
    also_http: bool,
) {
    let spoke = stdio::serve(server, input, &Arc::new(Mutex::new(output)));
    if spoke || !also_http {
        calls.hang_up();
    }
}

// Printed whatever the log level: it is how a person or a script learns the
// server is up. stderr, since stdout may be the protocol's.
fn announce(listener: &TcpListener) -> io::Result<()> {
    let port = listener.local_addr()?.port();
    eprintln!("Serving the Concinnity API at http://127.0.0.1:{port}/mcp");
    Ok(())
}

// A crash while a session is open is reported in its project.
fn open(spec: SessionSpec) -> io::Result<Session> {
    let tree = StateTree::at(&spec.project);
    concinnity_runtime::crash::install(Some(&tree.crash_log_path()));
    Session::open(spec)
}
