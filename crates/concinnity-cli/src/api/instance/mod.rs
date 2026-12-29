//! `cn serve` and `cn mcp`: the server that hosts sessions on this
//! machine, one per user, and the two ways in.
//!
//! The backend runs on this thread, and each session in a child process it
//! starts. The router answers HTTP beside it: the UI's page, which the server alone
//! opens and hands its own token, and MCP for a client with the token in the
//! server's record. `cn mcp` speaks MCP over stdio to the client that
//! spawned it, carried to the running server when there is one, so every
//! client shares its sessions; otherwise it hosts sessions itself, and records
//! itself so a bare `cn` can ask it to open its page.
//!
//!   record   server.json, how a command finds the running server
//!   browser  opening the page
//!   files    how many files the server may have open

mod browser;
mod files;
mod record;

use std::io::{self, BufRead, IsTerminal, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use concinnity_engine::launch::LaunchArgs;
use concinnity_host::thread::{ThreadRole, set_current_thread_role};

use super::agent::token::Token;
use super::backend::{Backend, Options, Services, Stopped};
use super::host::Calls;
use super::router::gate::{DEV_PORT, Gate};
use super::router::listen::{self, Port};
use super::router::peer;
use super::router::secrets::Secrets;
use super::router::{AGENT_PATH, Page, Router};
use super::transport::server::{Executor, Server};
use super::transport::{forward, stdio, stdout};
use crate::settings::{self, ToolSettings};
use browser::Handoff;

/// How the command line asks a server to host sessions.
#[derive(Debug, Clone)]
pub(crate) struct Hosting {
    /// What every session starts from: the command line's flags, which
    /// win over every setting.
    pub(crate) launch: LaunchArgs,
    /// The port the command line names, which no other port stands in for.
    pub(crate) port: Option<u16>,
    pub(crate) settings: ToolSettings,
    /// The file `settings` were read from and changes are kept in, `None` when
    /// there is nowhere to keep it.
    pub(crate) settings_path: Option<PathBuf>,
}

// The port Vite's dev server sends the page's calls to.
const PROXIED_PORT: u16 = settings::DEFAULT_PORT;

impl Hosting {
    fn port(&self) -> Port {
        self.port
            .map_or(Port::From(self.settings.port), Port::Exact)
    }

    // The port a server for Vite's dev server listens on: the one Vite sends
    // the page's calls to and no other, so the page's token reaches no other
    // listener.
    fn dev_port(&self) -> io::Result<Port> {
        match self.port {
            Some(port) if port != PROXIED_PORT => Err(io::Error::other(format!(
                "Vite's dev server sends the page's calls to port {PROXIED_PORT}, not {port}"
            ))),
            _ => Ok(Port::Exact(PROXIED_PORT)),
        }
    }
}

/// Run the server for the folder `tree` names and open its page in a browser
/// when `open`, or let the one already running open sessions in that folder
/// and open its page. The home directory is no project, so a server started
/// there has none until the person adds one. `dev` also answers the page Vite's
/// dev server serves, and opens no browser.
///
/// # Errors
///
/// When the server's port cannot be bound or its record cannot be written,
/// `dev` asks a running server that does not answer Vite's dev server, or the
/// running server does not take the folder.
pub(crate) fn serve(hosting: &Hosting, open: bool, dev: bool, folder: &Path) -> io::Result<()> {
    crate::log::install(hosting.launch.quiet);
    let record = crate::per_user::file(record::FILE)?;
    let startup = record::startup(&record)?;
    if let Some(mut running) = record::running(&record) {
        drop(startup);
        let port = running.client.port;
        if dev && !running.dev {
            return Err(io::Error::other(format!(
                "the Concinnity server running on port {port} does not answer Vite's dev \
                 server; stop it and run `cn serve --dev`"
            )));
        }
        // Started in the home directory or the tool's own folder, it brings the
        // server no project.
        if !crate::per_user::is_no_project(folder) {
            running.join(folder).map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!(
                        "the Concinnity server running on port {port} did not take {}: {e}",
                        folder.display()
                    ),
                )
            })?;
        }
        if open && !dev {
            println!("Concinnity is already running on port {port}; opening its page");
            if let Err(e) = running.show_page() {
                eprintln!("The server could not open its page: {e}");
            }
        } else {
            println!("Concinnity is already running on port {port}; `cn` opens its page");
        }
        return Ok(());
    }
    let port = if dev {
        hosting.dev_port()?
    } else {
        hosting.port()
    };
    let listener = listen::bind(port)?;
    let port = listener.local_addr()?.port();
    let secrets = Secrets::generate()?;
    let token = Token::generate()?;
    let url = address(port, &token, dev);
    let page = page(port, dev)?;
    let backend = backend(hosting, folder, Some(port));
    let gate = Gate::new(port, secrets.token.clone(), token, dev);
    let shown = Arc::clone(&page) as Arc<dyn Page>;
    serve_http(listener, gate, &secrets, backend.services().clone(), shown)?;
    let claim = record::claim(&record, port, &secrets, dev)?;
    drop(startup);

    // The person's own terminal, which may be the only way to the page.
    println!("Concinnity is running at {url} (Ctrl+C stops it)");
    if open
        && !dev
        && let Err(e) = page.show()
    {
        eprintln!("Could not open a browser ({e}); open the address above");
    }
    let stopped = run(backend);
    stopped.end();
    // Before `stopped`, so the feed carries the log until the record is gone.
    drop(claim);
    Ok(())
}

/// Serve the client on stdin until it closes it: through the running server
/// unless `standalone`, else with sessions hosted here. Call it before the
/// process starts a thread, since stdout is kept for the protocol.
///
/// # Errors
///
/// When no client is on stdin, MCP is turned off, or the server cannot start.
pub(crate) fn mcp(hosting: &Hosting, standalone: bool, folder: &Path) -> io::Result<()> {
    if io::stdin().is_terminal() {
        return Err(io::Error::other(
            "no client on stdin: an MCP client spawns `cn mcp`, and `cn` \
             opens the UI",
        ));
    }
    if !hosting.settings.mcp {
        return Err(io::Error::other(format!(
            "MCP is turned off in the tool's {}",
            settings::FILE
        )));
    }
    crate::log::install(hosting.launch.quiet);
    let folder = folder.to_path_buf();
    let record = if standalone {
        None
    } else {
        crate::per_user::dir().map(|dir| dir.join(record::FILE))
    };
    let startup = record.as_deref().map(record::startup).transpose()?;
    if let Some(mut running) = record.as_deref().and_then(record::running) {
        drop(startup);
        // Named once, so the calls that follow do not need the folder to last.
        if !crate::per_user::is_no_project(&folder)
            && let Err(e) = running.join(&folder)
        {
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
    let port = match &listener {
        Some(listener) => Some(listener.local_addr()?.port()),
        None => None,
    };
    let backend = backend(hosting, &folder, port);
    let claim = match (listener, port, &record) {
        (Some(listener), Some(port), Some(record)) => {
            let secrets = Secrets::generate()?;
            let token = Token::generate()?;
            let page = page(port, false)?;
            let gate = Gate::new(port, secrets.token.clone(), token, false);
            serve_http(listener, gate, &secrets, backend.services().clone(), page)?;
            let claim = record::claim(record, port, &secrets, false)?;
            // stderr, since stdout is the protocol's. The token stays out of
            // the client's log.
            eprintln!("Serving the Concinnity API on port {port}; `cn` opens its page");
            Some(claim)
        }
        _ => None,
    };
    drop(startup);
    let server = Arc::clone(&backend.services().mcp);
    let stopper = backend.stopper();
    std::thread::Builder::new()
        .name("api-stdio".to_string())
        .spawn(move || {
            set_current_thread_role(ThreadRole::Background);
            attend(&server, || stopper.stop(), io::stdin().lock(), protocol);
        })?;
    let stopped = run(backend);
    stopped.end_export();
    drop(claim);
    Ok(())
}

// The listener `cn mcp` serves HTTP on beside stdio. Without a port the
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

// Serve the client on `input`, and `stop` once it is gone.
pub(super) fn attend<E: Executor, R: BufRead, W: Write + Send + 'static>(
    server: &Server<E>,
    stop: impl FnOnce(),
    input: R,
    output: W,
) {
    stdio::serve(server, input, &Arc::new(Mutex::new(output)));
    stop();
}

// A backend for `folder`, whose agents reach their tools on `port`, the one
// this process serves HTTP on, if any.
fn backend(hosting: &Hosting, folder: &Path, port: Option<u16>) -> Backend {
    Backend::start(Options {
        folder: folder.to_path_buf(),
        launch: hosting.launch.clone(),
        settings: hosting.settings.clone(),
        settings_path: hosting.settings_path.clone(),
        agent_tools: port.map(|port| format!("http://127.0.0.1:{port}{AGENT_PATH}")),
    })
}

// Answer HTTP on `listener` for whom `gate` admits: MCP clients, and the page
// that `page` opens.
fn serve_http(
    listener: TcpListener,
    gate: Gate,
    secrets: &Secrets,
    services: Services<Calls>,
    page: Arc<dyn Page>,
) -> io::Result<()> {
    let router = Router::new(gate, &secrets.proof, services, page);
    files::allow();
    listen::spawn(listener, Arc::new(router))
}

// Answer calls until stopped, by the client or by Ctrl+C.
fn run(backend: Backend) -> Stopped {
    let stopper = backend.stopper();
    let _interrupts = concinnity_runtime::on_interrupt(move || stopper.stop());
    backend.run()
}

// Where the page is served.
fn origin(port: u16, dev: bool) -> String {
    let (host, port) = if dev {
        ("localhost", DEV_PORT)
    } else {
        ("127.0.0.1", port)
    };
    format!("http://{host}:{port}/")
}

// The page's address for the person who started the server, carrying its
// token in the fragment, which a browser never sends.
fn address(port: u16, token: &Token, dev: bool) -> String {
    format!("{}#t={}", origin(port, dev), token.as_str())
}

// The page, as the browser is handed it.
fn page(port: u16, dev: bool) -> io::Result<Arc<browser::Page>> {
    Ok(Arc::new(browser::Page::new(
        origin(port, dev),
        handoff(port, dev, peer::this_user(), crate::per_user::folder)?,
    )))
}

// The address itself where the server can tell `user` swaps its code, since a
// sandboxed browser may not read the per-user folder; a redirect page in
// `folder` elsewhere. Under `dev` the code is swapped through the UI's dev
// server, whose connection is all the server sees, so it takes the redirect
// page too.
fn handoff(
    port: u16,
    dev: bool,
    user: Option<u32>,
    folder: impl FnOnce() -> io::Result<PathBuf>,
) -> io::Result<Handoff> {
    if let Some(user) = user.filter(|_| !dev) {
        return Ok(Handoff::Address { user });
    }
    Ok(Handoff::File {
        dir: folder()?,
        // Named for the port, so two servers' pages never share a name.
        stem: format!("open-{port}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_address_is_handed_over_only_where_its_user_is_checked() {
        let folder = || Ok(PathBuf::from("/per-user"));
        let file = Handoff::File {
            dir: PathBuf::from("/per-user"),
            stem: "open-8777".to_string(),
        };
        let address = Handoff::Address { user: 1000 };
        assert_eq!(handoff(8777, false, Some(1000), folder).unwrap(), address);
        assert_eq!(handoff(8777, true, Some(1000), folder).unwrap(), file);
        assert_eq!(handoff(8777, false, None, folder).unwrap(), file);
        let none = || Err(io::Error::from(io::ErrorKind::NotFound));
        assert!(handoff(8777, false, Some(1000), none).is_ok());
        assert!(handoff(8777, false, None, none).is_err());
    }

    #[test]
    fn the_page_carries_the_token_where_no_request_sends_it() {
        let token = Token::from_hex("ab12".to_string());
        assert_eq!(
            address(9100, &token, false),
            "http://127.0.0.1:9100/#t=ab12"
        );
        assert_eq!(address(9100, &token, true), "http://localhost:5173/#t=ab12");
    }

    #[test]
    fn a_named_port_stands_alone_and_the_config_port_moves_on() {
        let hosting = |port| Hosting {
            launch: LaunchArgs::NONE,
            port,
            settings: ToolSettings::default(),
            settings_path: None,
        };
        assert_eq!(hosting(Some(9100)).port(), Port::Exact(9100));
        assert_eq!(hosting(None).port(), Port::From(settings::DEFAULT_PORT));
        assert_eq!(hosting(None).dev_port().unwrap(), Port::Exact(PROXIED_PORT));
        let proxied = hosting(Some(PROXIED_PORT)).dev_port().unwrap();
        assert_eq!(proxied, Port::Exact(PROXIED_PORT));
        assert!(hosting(Some(9100)).dev_port().is_err());
    }
}
