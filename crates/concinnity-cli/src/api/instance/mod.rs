//! `concinnity serve` and `concinnity mcp`: the server that hosts sessions on this
//! machine, one per user, and the two ways in.
//!
//! The host runs on this thread, since a session's window needs the main one.
//! The router answers HTTP beside it: the UI's page, and MCP for a client with
//! the server's token. `concinnity mcp` speaks MCP over stdio to the client
//! that spawned it, carried to the running server when there is one, so every
//! client shares its sessions; otherwise it hosts sessions itself, and records
//! itself so a bare `concinnity` can open its page.
//!
//!   record   server.json, how a command finds the running server
//!   browser  opening the page

mod browser;
mod record;

use std::io::{self, BufRead, IsTerminal, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use concinnity_engine::launch::LaunchArgs;
use concinnity_host::store::paths::StateTree;
use concinnity_host::thread::{ThreadRole, set_current_thread_role};

use super::host::projects::Projects;
use super::host::tools::{self, Defaults};
use super::host::{Calls, Host};
use super::router::Router;
use super::router::gate::{DEV_PORT, Gate};
use super::router::listen::{self, Port};
use super::router::token::{Secrets, Token};
use super::transport::server::Server;
use super::transport::{forward, stdio, stdout};
use crate::config::{self, ToolConfig};
use crate::session::{Session, SessionSpec};

/// How the command line asks a server to host sessions.
#[derive(Debug, Clone)]
pub(crate) struct Hosting {
    /// What every session starts from: the flags over the config.
    pub(crate) launch: LaunchArgs,
    /// The port the command line names, which no other port stands in for.
    pub(crate) port: Option<u16>,
    pub(crate) config: ToolConfig,
}

impl Hosting {
    fn port(&self) -> Port {
        self.port.map_or(Port::From(self.config.port), Port::Exact)
    }
}

/// Run the server for the folder `tree` names and open its page in a browser
/// when `open`, or let the one already running open sessions in that folder
/// and open its page. `dev` also answers the page Vite's dev server serves,
/// and opens no browser. Call it from the main thread, before
/// the process starts another.
///
/// # Errors
///
/// When the server's port cannot be bound or its record cannot be written,
/// `dev` asks a running server that does not answer Vite's dev server, or the
/// running server does not take the folder.
pub(crate) fn serve(hosting: &Hosting, open: bool, dev: bool, tree: &StateTree) -> io::Result<()> {
    crate::log::install(hosting.launch.quiet);
    let record = crate::per_user::file(record::FILE)?;
    let startup = record::startup(&record)?;
    if let Some(mut running) = record::running(&record) {
        drop(startup);
        let port = running.client.port;
        if dev && !running.dev {
            return Err(io::Error::other(format!(
                "the Concinnity server running on port {port} does not answer Vite's dev \
                 server; stop it and run `concinnity serve --dev`"
            )));
        }
        let folder = tree.content_root();
        running.join(folder).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "the Concinnity server running on port {port} did not take {}: {e}",
                    folder.display()
                ),
            )
        })?;
        let url = page(port, &running.client.secrets.token, dev);
        println!("Concinnity is already running at {url}");
        if open && !dev {
            show(&url);
        }
        return Ok(());
    }
    let listener = listen::bind(hosting.port())?;
    let port = listener.local_addr()?.port();
    let secrets = Secrets::generate()?;
    let host = host(hosting, tree);
    serve_http(listener, &secrets, dev, hosting, &host)?;
    let _claim = record::claim(&record, port, &secrets, dev)?;
    drop(startup);

    let url = page(port, &secrets.token, dev);
    println!("Concinnity is running at {url} (Ctrl+C stops it)");
    if open && !dev {
        show(&url);
    }
    run(host, hosting);
    Ok(())
}

/// Serve the client on stdin until it closes it: through the running server
/// unless `standalone`, else with sessions hosted here. Call it from the main
/// thread, before the process starts another.
///
/// # Errors
///
/// When no client is on stdin, MCP is turned off, or the server cannot start.
pub(crate) fn mcp(hosting: &Hosting, standalone: bool, tree: &StateTree) -> io::Result<()> {
    if io::stdin().is_terminal() {
        return Err(io::Error::other(
            "no client on stdin: an MCP client spawns `concinnity mcp`, and `concinnity` \
             opens the UI",
        ));
    }
    if !hosting.config.mcp {
        return Err(io::Error::other(format!(
            "MCP is turned off in the tool's {}",
            config::FILE
        )));
    }
    crate::log::install(hosting.launch.quiet);
    let folder = tree.content_root().to_path_buf();
    let record = if standalone {
        None
    } else {
        crate::per_user::dir().map(|dir| dir.join(record::FILE))
    };
    let startup = record.as_deref().map(record::startup).transpose()?;
    if let Some(mut running) = record.as_deref().and_then(record::running) {
        drop(startup);
        // Named once, so the calls that follow do not need the folder to last.
        if let Err(e) = running.join(&folder) {
            eprintln!("The running server did not take {}: {e}", folder.display());
        }
        let mut client = running.client;
        client.project = None;
        let post = move |message: &str| client.post(message, None);
        forward::serve(post, &folder, io::stdin().lock(), io::stdout());
        return Ok(());
    }

    let listener = match record {
        Some(_) => listener(hosting)?,
        None => None,
    };
    let protocol = stdout::claim()?;
    let host = host(hosting, tree);
    let claim = match (listener, &record) {
        (Some(listener), Some(record)) => {
            let port = listener.local_addr()?.port();
            let secrets = Secrets::generate()?;
            serve_http(listener, &secrets, false, hosting, &host)?;
            let claim = record::claim(record, port, &secrets, false)?;
            // stderr, since stdout is the protocol's. The token stays out of
            // the client's log.
            eprintln!("Serving the Concinnity API on port {port}; `concinnity` opens its page");
            Some(claim)
        }
        _ => None,
    };
    drop(startup);
    let server = Server::new(tools::list(), host.calls());
    let calls = host.calls();
    std::thread::Builder::new()
        .name("api-stdio".to_string())
        .spawn(move || {
            set_current_thread_role(ThreadRole::Background);
            attend(&server, &calls, io::stdin().lock(), protocol);
        })?;
    run(host, hosting);
    drop(claim);
    Ok(())
}

// The listener `concinnity mcp` serves HTTP on beside stdio. Without a port the
// command line names, a port it cannot bind leaves stdio alone.
fn listener(hosting: &Hosting) -> io::Result<Option<TcpListener>> {
    match listen::bind(hosting.port()) {
        Ok(listener) => Ok(Some(listener)),
        Err(e) if hosting.port.is_none() => {
            eprintln!("Serving MCP on stdio alone, since no port could be bound: {e}");
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

// Serve the client on `input`, and hang up once it is gone.
pub(super) fn attend<R: BufRead, W: Write + Send + 'static>(
    server: &Server<Calls>,
    calls: &Calls,
    input: R,
    output: W,
) {
    stdio::serve(server, input, &Arc::new(Mutex::new(output)));
    calls.hang_up();
}

// A host for the sessions `hosting` asks for, in the projects it knows. The
// project is each session's own.
fn host(
    hosting: &Hosting,
    tree: &StateTree,
) -> Host<impl FnMut(SessionSpec) -> io::Result<Session>> {
    crate::project::close();
    let folder = tree.content_root().to_path_buf();
    let known = std::iter::once(folder.clone()).chain(hosting.config.projects.iter().cloned());
    Host::new(
        Defaults {
            project: folder,
            launch: hosting.launch.clone(),
            projects: Projects::new(known),
        },
        open,
    )
}

// Answer HTTP on `listener`, for the page and for MCP clients with the token.
fn serve_http<O: FnMut(SessionSpec) -> io::Result<Session>>(
    listener: TcpListener,
    secrets: &Secrets,
    dev: bool,
    hosting: &Hosting,
    host: &Host<O>,
) -> io::Result<()> {
    let port = listener.local_addr()?.port();
    let router = Router::new(
        Gate::new(port, secrets.token.clone(), dev),
        &secrets.proof,
        Server::new(tools::list(), host.calls()),
        hosting.config.mcp,
        host.projects(),
    );
    listen::spawn(listener, Arc::new(router))
}

// Answer calls until hung up on. Once the transports answer, since it may probe
// a device: sessions ask for what the process got, which is the native API when
// the one asked for cannot run here.
fn run<O: FnMut(SessionSpec) -> io::Result<Session>>(mut host: Host<O>, hosting: &Hosting) {
    if let Some(api) = hosting.launch.graphics_api {
        host.render_with(concinnity_runtime::platform::select(Some(api)));
    }
    host.run();
}

// The page's address, carrying the token in the fragment, which a browser
// never sends.
fn page(port: u16, token: &Token, dev: bool) -> String {
    let (host, port) = if dev {
        ("localhost", DEV_PORT)
    } else {
        ("127.0.0.1", port)
    };
    format!("http://{host}:{port}/#t={}", token.as_str())
}

fn show(url: &str) {
    if let Err(e) = browser::open(url) {
        eprintln!("Could not open a browser ({e}); open the address above");
    }
}

// A crash while a session is open is reported in its project.
fn open(spec: SessionSpec) -> io::Result<Session> {
    let tree = StateTree::at(&spec.project);
    concinnity_runtime::crash::install(Some(&tree.crash_log_path()));
    Session::open(spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_page_carries_the_token_where_no_request_sends_it() {
        let token = Token::from_hex("ab12".to_string());
        assert_eq!(page(9100, &token, false), "http://127.0.0.1:9100/#t=ab12");
        assert_eq!(page(9100, &token, true), "http://localhost:5173/#t=ab12");
    }

    #[test]
    fn a_named_port_stands_alone_and_the_config_port_moves_on() {
        let hosting = |port| Hosting {
            launch: LaunchArgs::NONE,
            port,
            config: ToolConfig::default(),
        };
        assert_eq!(hosting(Some(9100)).port(), Port::Exact(9100));
        assert_eq!(hosting(None).port(), Port::From(config::DEFAULT_PORT));
    }
}
