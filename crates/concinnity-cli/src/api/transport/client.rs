//! The client end of the HTTP transport: one message posted to a running
//! server's `/mcp` or `/open`, with its token and the folder this process was
//! started in, and the answer checked for the server's proof.

use std::io::{self, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::Duration;

use crate::api::router::secrets::Secrets;
use crate::api::router::{MCP_PATH, PROJECT_HEADER, PROOF_HEADER};
use crate::http::{encode_field, read_status};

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
    /// Post `message` to MCP and read the answer, waiting at most `patience`
    /// for the connection and each read when it is given.
    ///
    /// # Errors
    ///
    /// When the server cannot be reached or its answer cannot be read.
    pub(in crate::api) fn post(
        &self,
        message: &str,
        patience: Option<Duration>,
    ) -> io::Result<Answer> {
        self.post_to(MCP_PATH, message, patience)
    }

    /// Post `message` to `path`, as `post` does to MCP.
    ///
    /// # Errors
    ///
    /// When the server cannot be reached or its answer cannot be read.
    pub(in crate::api) fn post_to(
        &self,
        path: &str,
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
            let folder = encode_field(&folder.to_string_lossy());
            format!("{PROJECT_HEADER}: {folder}\r\n")
        });
        write!(
            stream,
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\n\
             {project}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{message}",
            self.port,
            self.secrets.token.as_str(),
            message.len()
        )?;
        stream.flush()?;
        let mut input = BufReader::new(stream);
        let status = read_status(&mut input)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{e:?}")))?;
        let proven = status
            .header(PROOF_HEADER)
            .is_some_and(|proof| self.secrets.proof.matches(proof));
        // A body from another server is never read, so it cannot be made
        // large enough to matter.
        let mut body = String::new();
        if proven {
            let length = status
                .header("content-length")
                .and_then(|length| length.parse().ok())
                .unwrap_or(0);
            let read = input.take(length).read_to_string(&mut body)?;
            if u64::try_from(read).ok() != Some(length) {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "the server's answer ended early",
                ));
            }
        }
        Ok(Answer {
            code: status.code,
            proven,
            body,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use super::*;
    use crate::http::read_head;

    // What `client` reads when a server answers with `fields` and `body`,
    // then hangs up.
    fn answered(client: &Client, fields: &str, body: &str) -> io::Result<Answer> {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let client = Client {
            port: listener.local_addr().unwrap().port(),
            ..client.clone()
        };
        let response = format!("HTTP/1.1 200 OK\r\n{fields}\r\n{body}");
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            // The whole request is read, so hanging up resets nothing.
            let mut input = BufReader::new(stream.try_clone().unwrap());
            let head = read_head(&mut input).unwrap().unwrap();
            let length = head.header("content-length").unwrap().parse().unwrap();
            input.read_exact(&mut vec![0; length]).unwrap();
            let mut output = stream;
            output.write_all(response.as_bytes()).unwrap();
        });
        client.post("ping", Some(Duration::from_secs(5)))
    }

    fn client() -> Client {
        Client {
            port: 0,
            secrets: Secrets::generate().unwrap(),
            project: None,
        }
    }

    fn proof(secrets: &Secrets) -> String {
        format!("{PROOF_HEADER}: {}\r\n", secrets.proof.as_str())
    }

    #[test]
    fn only_the_recorded_proof_proves_the_server() {
        let client = client();
        let ours = format!("{}Content-Length: 2\r\n", proof(&client.secrets));
        let answer = answered(&client, &ours, "{}").unwrap();
        assert!(answer.proven);
        assert_eq!(answer.body, "{}");
        let theirs = proof(&Secrets::generate().unwrap());
        for fields in ["", theirs.as_str()] {
            let answer = answered(&client, fields, "").unwrap();
            assert!(!answer.proven, "{fields}");
        }
    }

    #[test]
    fn another_servers_body_is_never_read() {
        let client = client();
        let answer = answered(&client, "Content-Length: 99999999999\r\n", "{}").unwrap();
        assert!(!answer.proven);
        assert!(answer.body.is_empty());
    }

    #[test]
    fn an_answer_that_ends_early_is_an_error() {
        let client = client();
        let fields = format!("{}Content-Length: 10\r\n", proof(&client.secrets));
        let ended = answered(&client, &fields, "{}").unwrap_err();
        assert_eq!(ended.kind(), io::ErrorKind::UnexpectedEof);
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
