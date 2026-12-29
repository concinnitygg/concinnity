//! The record of the running server, `server.json` in the tool's per-user
//! folder: the port it listens on, its process, its secrets and whether it
//! answers Vite's dev server, readable by this user alone. A second
//! `cn serve` and every `cn mcp` read it to find the server, so
//! one runs per user. A server finds no other, starts and records itself under
//! the startup lock, and removes its record under it, so two starting at once
//! never both run.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::server::client::{Answer, Client};
use crate::server::router::OPEN_PATH;
use crate::server::router::secrets::Secrets;
use concinnity_api::agent::token::Token;

/// The record's file, in the tool's per-user folder.
pub(super) const FILE: &str = "server.json";

// How long a server the record names has to answer before it counts as gone.
const PATIENCE: Duration = Duration::from_secs(2);

const PING: &str = r#"{"jsonrpc":"2.0","id":0,"method":"ping"}"#;

// The status a server answers a folder it will not take with.
const REFUSED: u16 = 400;

#[derive(serde::Serialize, serde::Deserialize)]
struct Fields {
    port: u16,
    pid: u32,
    token: String,
    proof: String,
    dev: bool,
}

/// A running server, as its record names it.
#[derive(Debug, Clone)]
pub(super) struct Running {
    pub(super) client: Client,
    /// Whether it answers the page Vite's dev server serves.
    pub(super) dev: bool,
}

impl Running {
    /// Let the server's sessions open `folder`, the one this command was
    /// started in.
    ///
    /// # Errors
    ///
    /// When the server cannot be reached, no longer proves itself, or refuses
    /// the folder.
    pub(super) fn join(&mut self, folder: &Path) -> io::Result<()> {
        self.client.project = Some(folder.to_path_buf());
        match self.client.post(PING, Some(PATIENCE))? {
            Answer { proven: false, .. } => Err(io::Error::other("another server answered")),
            Answer {
                code: REFUSED,
                body,
                ..
            } => Err(io::Error::other(body)),
            Answer { .. } => Ok(()),
        }
    }

    /// Ask the server to open its page in the person's browser, since only
    /// the server holds the page's token.
    ///
    /// # Errors
    ///
    /// When the server cannot be reached, no longer proves itself, or could
    /// not open a browser.
    pub(super) fn show_page(&self) -> io::Result<()> {
        match self.client.post_to(OPEN_PATH, "", Some(PATIENCE))? {
            Answer { proven: false, .. } => Err(io::Error::other("another server answered")),
            Answer { code: 200, .. } => Ok(()),
            Answer { body, .. } => Err(io::Error::other(body)),
        }
    }
}

/// The server the record at `path` names, when it is running: it takes the
/// recorded token and answers with the recorded proof.
pub(super) fn running(path: &Path) -> Option<Running> {
    let text = std::fs::read_to_string(path).ok()?;
    let fields: Fields = serde_json::from_str(&text).ok()?;
    let client = Client {
        port: fields.port,
        secrets: Secrets {
            token: Token::from_hex(fields.token),
            proof: Token::from_hex(fields.proof),
        },
        project: None,
    };
    let answer = client.post(PING, Some(PATIENCE)).ok()?;
    answer.proven.then_some(Running {
        client,
        dev: fields.dev,
    })
}

/// The lock a server holds from finding no other until it has recorded itself.
#[derive(Debug)]
#[must_use = "the lock is held only while this lives"]
pub(super) struct Startup(#[expect(dead_code, reason = "open for the lock it carries")] File);

/// Take the startup lock beside the record at `path`, waiting while another
/// server starts.
///
/// # Errors
///
/// When the lock's file cannot be opened or locked.
pub(super) fn startup(path: &Path) -> io::Result<Startup> {
    let lock = path.with_extension("lock");
    let failed = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", lock.display()));
    if let Some(dir) = lock.parent() {
        std::fs::create_dir_all(dir).map_err(failed)?;
    }
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock)
        .map_err(failed)?;
    file.lock().map_err(failed)?;
    Ok(Startup(file))
}

/// This server's record, which goes when it is dropped unless another server
/// has recorded itself since.
#[derive(Debug)]
#[must_use = "the record is removed when this is dropped"]
pub(super) struct Claim {
    path: PathBuf,
    token: Token,
}

/// Record at `path` a server listening on `port` with `secrets`, which answers
/// Vite's dev server when `dev`.
///
/// # Errors
///
/// When the record cannot be written.
pub(super) fn claim(path: &Path, port: u16, secrets: &Secrets, dev: bool) -> io::Result<Claim> {
    let fields = Fields {
        port,
        pid: std::process::id(),
        token: secrets.token.as_str().to_string(),
        proof: secrets.proof.as_str().to_string(),
        dev,
    };
    let text = serde_json::to_string_pretty(&fields).map_err(io::Error::other)?;
    concinnity_api::per_user::write_private(path, text.as_bytes())
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    Ok(Claim {
        path: path.to_path_buf(),
        token: secrets.token.clone(),
    })
}

impl Drop for Claim {
    fn drop(&mut self) {
        // Under the lock, so no server starting now records itself between the
        // check and the removal.
        let _startup = startup(&self.path)
            .inspect_err(|e| tracing::debug!("{e}"))
            .ok();
        let ours = std::fs::read_to_string(&self.path)
            .ok()
            .and_then(|text| serde_json::from_str::<Fields>(&text).ok())
            .is_some_and(|fields| self.token.matches(&fields.token));
        if ours && let Err(e) = std::fs::remove_file(&self.path) {
            tracing::debug!("{}: {e}", self.path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc::Receiver;

    use concinnity_testing::TempTree;

    use super::*;
    use crate::http::{SERVER, encode_field, read_head};
    use crate::server::router::{PROJECT_HEADER, PROOF_HEADER};

    // A server on a free port that answers every request with `status` and
    // the header lines `fields`, and hands on the folder each request named.
    fn answering(status: &'static str, fields: String) -> (u16, Receiver<Option<String>>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (heads, received) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let stream = stream.unwrap();
                // The whole request is read, so hanging up resets nothing.
                let mut input = BufReader::new(stream.try_clone().unwrap());
                let head = read_head(&mut input).unwrap().unwrap();
                let length = head.header("content-length").unwrap().parse().unwrap();
                input.read_exact(&mut vec![0; length]).unwrap();
                // Handed on before the answer, so it is here once the client
                // has its answer.
                let named = head.header(PROJECT_HEADER).map(str::to_string);
                if heads.send(named).is_err() {
                    break;
                }
                let mut output = stream;
                write!(
                    output,
                    "HTTP/1.1 {status}\r\nServer: {SERVER}\r\n{fields}Content-Length: 0\r\n\r\n"
                )
                .unwrap();
            }
        });
        (port, received)
    }

    // The folders the requests so far named.
    fn folders(named: &Receiver<Option<String>>) -> Vec<Option<String>> {
        named.try_iter().collect()
    }

    fn proof(secrets: &Secrets) -> String {
        format!("{PROOF_HEADER}: {}\r\n", secrets.proof.as_str())
    }

    #[test]
    fn a_record_names_the_running_server_and_goes_with_it() {
        let dir = TempTree::new();
        let path = dir.join(FILE);
        let secrets = Secrets::generate().unwrap();
        let (port, heads) = answering("200 OK", proof(&secrets));
        let claim = claim(&path, port, &secrets, true).unwrap();
        let mut running = running(&path).expect("the server answers");
        assert_eq!(
            (running.client.port, &running.client.secrets, running.dev),
            (port, &secrets, true)
        );
        assert_eq!(folders(&heads), [None], "finding it names no folder");
        running.join(dir.path()).unwrap();
        let folder = encode_field(&dir.path().to_string_lossy());
        assert_eq!(folders(&heads), [Some(folder)]);
        drop(claim);
        assert!(!path.exists());
    }

    #[test]
    fn a_server_without_the_proof_is_not_running() {
        let dir = TempTree::new();
        let path = dir.join(FILE);
        let secrets = Secrets::generate().unwrap();
        let other = Secrets::generate().unwrap();
        for (status, fields) in [
            ("200 OK", String::new()),
            ("200 OK", proof(&other)),
            ("401 Unauthorized", String::new()),
        ] {
            let (port, heads) = answering(status, fields.clone());
            let _claim = claim(&path, port, &secrets, false).unwrap();
            assert!(running(&path).is_none(), "{status} with {fields:?}");
            assert_eq!(folders(&heads), [None]);
        }
        assert!(running(&dir.join("missing.json")).is_none());
    }

    #[test]
    fn a_folder_is_taken_unless_it_is_refused_or_the_server_is_gone() {
        let dir = TempTree::new();
        let secrets = Secrets::generate().unwrap();
        let joins = |port: u16| {
            let mut running = Running {
                client: Client {
                    port,
                    secrets: secrets.clone(),
                    project: None,
                },
                dev: false,
            };
            running.join(dir.path()).is_ok()
        };
        let (mcp_off, _heads) = answering("403 Forbidden", proof(&secrets));
        assert!(joins(mcp_off), "a server with MCP off still takes it");
        let (refusing, _refused) = answering("400 Bad Request", proof(&secrets));
        assert!(!joins(refusing));
        let (squatter, _squatted) = answering("200 OK", String::new());
        assert!(!joins(squatter));
        let gone = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let gone = gone.local_addr().unwrap().port();
        assert!(!joins(gone));
    }

    #[test]
    fn the_server_is_asked_to_open_its_page() {
        let secrets = Secrets::generate().unwrap();
        let shows = |status: &'static str, fields: String| {
            let (port, _heads) = answering(status, fields);
            let running = Running {
                client: Client {
                    port,
                    secrets: secrets.clone(),
                    project: None,
                },
                dev: false,
            };
            running.show_page().is_ok()
        };
        assert!(shows("200 OK", proof(&secrets)));
        assert!(!shows("500 Internal Server Error", proof(&secrets)));
        assert!(!shows("200 OK", String::new()));
    }

    #[test]
    fn one_server_starts_at_a_time() {
        let dir = TempTree::new();
        let path = dir.join(FILE);
        let held = startup(&path).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let waiting = std::thread::spawn(move || {
            let next = startup(&path).unwrap();
            tx.send(()).unwrap();
            next
        });
        assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
        drop(held);
        rx.recv().unwrap();
        drop(waiting.join().unwrap());
    }

    #[test]
    fn a_record_another_server_replaced_is_left() {
        let dir = TempTree::new();
        let path = dir.join(FILE);
        let first = claim(&path, 1, &Secrets::generate().unwrap(), false).unwrap();
        let _second = claim(&path, 2, &Secrets::generate().unwrap(), false).unwrap();
        drop(first);
        assert!(path.exists());
    }
}
