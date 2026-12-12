//! The record of the running server, `server.json` in the tool's per-user
//! folder: the port it listens on, its process, its secrets and whether it
//! answers Vite's dev server, readable by this user alone. A second
//! `concinnity ui` and every `concinnity mcp` read it to find the server, so
//! one runs per user.

use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::api::router::token::{Secrets, Token};
use crate::api::transport::client::Client;

/// The record's file, in the tool's per-user folder.
pub(super) const FILE: &str = "server.json";

// How long a server the record names has to answer before it counts as gone.
const PATIENCE: Duration = Duration::from_secs(2);

const PING: &str = r#"{"jsonrpc":"2.0","id":0,"method":"ping"}"#;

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
    crate::per_user::write_private(path, text.as_bytes())
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    Ok(Claim {
        path: path.to_path_buf(),
        token: secrets.token.clone(),
    })
}

impl Drop for Claim {
    fn drop(&mut self) {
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
    use std::io::{BufReader, Write};
    use std::net::TcpListener;

    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::router::PROOF_HEADER;
    use crate::http::{SERVER, read_head};

    // A server on a free port that answers one request with `status` and the
    // header lines `fields`.
    fn answering(status: &'static str, fields: String) -> u16 {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            read_head(&mut BufReader::new(stream.try_clone().unwrap())).unwrap();
            let mut output = stream;
            write!(
                output,
                "HTTP/1.1 {status}\r\nServer: {SERVER}\r\n{fields}Content-Length: 0\r\n\r\n"
            )
            .unwrap();
        });
        port
    }

    fn proof(secrets: &Secrets) -> String {
        format!("{PROOF_HEADER}: {}\r\n", secrets.proof.as_str())
    }

    #[test]
    fn a_record_names_the_running_server_and_goes_with_it() {
        let dir = TempTree::new();
        let path = dir.join(FILE);
        let secrets = Secrets::generate().unwrap();
        let port = answering("200 OK", proof(&secrets));
        let claim = claim(&path, port, &secrets, true).unwrap();
        let running = running(&path).expect("the server answers");
        assert_eq!(
            (running.client.port, running.client.secrets, running.dev),
            (port, secrets, true)
        );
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
            let _claim = claim(&path, answering(status, fields.clone()), &secrets, false).unwrap();
            assert!(running(&path).is_none(), "{status} with {fields:?}");
        }
        assert!(running(&dir.join("missing.json")).is_none());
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
