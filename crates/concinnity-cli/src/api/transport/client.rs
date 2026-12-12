//! The client end of the HTTP transport: one message posted to a running
//! server's `/mcp`, with its token and the folder this process was started in,
//! and the answer checked for the server's proof.

use std::io::{self, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::Duration;

use crate::api::router::token::Secrets;
use crate::api::router::{MCP_PATH, PROJECT_HEADER, PROOF_HEADER};
use crate::http::read_status;

/// What a server answered one message with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::api) struct Answer {
    pub(in crate::api) code: u16,
    /// Whether the answer carried the server's proof, so it came from the
    /// server that recorded it, not another that took its port.
    pub(in crate::api) proven: bool,
    pub(in crate::api) body: String,
}

/// A running server, and how to ask it.
#[derive(Debug, Clone)]
pub(in crate::api) struct Client {
    pub(in crate::api) port: u16,
    pub(in crate::api) secrets: Secrets,
    /// The folder sessions may open on this client's behalf.
    pub(in crate::api) project: Option<PathBuf>,
}

impl Client {
    /// Post `message` and read the answer, waiting at most `patience` for the
    /// connection and each read when it is given.
    ///
    /// # Errors
    ///
    /// When the server cannot be reached or its answer cannot be read.
    pub(in crate::api) fn post(
        &self,
        message: &str,
        patience: Option<Duration>,
    ) -> io::Result<Answer> {
        let address = SocketAddr::from(([127, 0, 0, 1], self.port));
        let mut stream = match patience {
            Some(patience) => TcpStream::connect_timeout(&address, patience)?,
            None => TcpStream::connect(address)?,
        };
        stream.set_read_timeout(patience)?;
        let project = self.project.as_ref().map_or_else(String::new, |folder| {
            format!("{PROJECT_HEADER}: {}\r\n", folder.display())
        });
        write!(
            stream,
            "POST {MCP_PATH} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\n\
             {project}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{message}",
            self.port,
            self.secrets.token.as_str(),
            message.len()
        )?;
        stream.flush()?;
        let mut input = BufReader::new(stream);
        let status = read_status(&mut input)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{e:?}")))?;
        let length = status
            .header("content-length")
            .and_then(|length| length.parse().ok())
            .unwrap_or(0);
        let mut body = String::new();
        input.take(length).read_to_string(&mut body)?;
        Ok(Answer {
            code: status.code,
            proven: status
                .header(PROOF_HEADER)
                .is_some_and(|proof| self.secrets.proof.matches(proof)),
            body,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use super::*;
    use crate::http::read_head;

    fn answered(client: &Client, proof: &str) -> Answer {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let client = Client {
            port: listener.local_addr().unwrap().port(),
            ..client.clone()
        };
        let proof = proof.to_string();
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            read_head(&mut BufReader::new(stream.try_clone().unwrap())).unwrap();
            let mut output = stream;
            write!(
                output,
                "HTTP/1.1 200 OK\r\n{proof}Content-Length: 0\r\n\r\n"
            )
            .unwrap();
        });
        client.post("ping", Some(Duration::from_secs(5))).unwrap()
    }

    #[test]
    fn only_the_recorded_proof_proves_the_server() {
        let client = Client {
            port: 0,
            secrets: Secrets::generate().unwrap(),
            project: None,
        };
        let ours = format!("{PROOF_HEADER}: {}\r\n", client.secrets.proof.as_str());
        assert!(answered(&client, &ours).proven);
        let other = Secrets::generate().unwrap();
        let theirs = format!("{PROOF_HEADER}: {}\r\n", other.proof.as_str());
        for proof in ["", theirs.as_str()] {
            assert!(!answered(&client, proof).proven, "{proof}");
        }
    }

    #[test]
    fn a_post_carries_the_token_and_folder_and_reads_the_answer() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let secrets = Secrets::generate().unwrap();
        let client = Client {
            port,
            secrets: secrets.clone(),
            project: Some(PathBuf::from("/work/arena")),
        };
        let proof = secrets.proof.as_str().to_string();
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut input = BufReader::new(stream.try_clone().unwrap());
            let head = read_head(&mut input).unwrap().unwrap();
            let length = head.header("content-length").unwrap().parse().unwrap();
            let mut body = vec![0; length];
            input.read_exact(&mut body).unwrap();
            let body = String::from_utf8(body).unwrap();
            let mut output = stream;
            write!(
                output,
                "HTTP/1.1 200 OK\r\n{PROOF_HEADER}: {proof}\r\nContent-Length: 4\r\n\r\npong"
            )
            .unwrap();
            (head, body)
        });

        let answer = client.post("ping", Some(Duration::from_secs(5))).unwrap();
        assert_eq!(
            answer,
            Answer {
                code: 200,
                proven: true,
                body: "pong".to_string()
            }
        );
        let (head, body) = server.join().unwrap();
        assert_eq!(body, "ping");
        assert_eq!(
            head.header("host"),
            Some(format!("127.0.0.1:{port}").as_str())
        );
        assert_eq!(
            head.header("authorization"),
            Some(format!("Bearer {}", secrets.token.as_str()).as_str())
        );
        assert_eq!(head.header(PROJECT_HEADER), Some("/work/arena"));
    }
}
