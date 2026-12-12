//! The local HTTP server `concinnity serve` and `concinnity mcp` run: one
//! request per connection, checked by the gate and then routed to MCP at
//! `/mcp` or to the UI's own files.
//!
//! Everything here works over a `BufRead` / `Write` pair, so the whole surface
//! is exercised without a socket:
//!   gate    the Host, Origin and token checks
//!   token   the secrets each server start makes
//!   assets  the UI's files, built into the binary
//!   listen  the loopback listener that hands each connection here

mod assets;
pub(in crate::api) mod gate;
pub(in crate::api) mod listen;
pub(in crate::api) mod token;

use std::io::{self, BufRead, Write};
use std::path::Path;

use gate::Gate;
use token::Token;

use super::host::projects::Projects;
use super::transport::server::{Executor, Server};
use crate::http::{HeadError, decode_field, path_of, read_head, write_text};

/// The path MCP is served at.
pub(in crate::api) const MCP_PATH: &str = "/mcp";

/// The header a `concinnity mcp` that joined the server names the folder it
/// was started in with, so sessions may open it.
pub(in crate::api) const PROJECT_HEADER: &str = "concinnity-project";

/// The header the server proves itself with to a client that presented its
/// token.
pub(in crate::api) const PROOF_HEADER: &str = "concinnity-proof";

/// What the server answers each request with.
pub(in crate::api) struct Router<E> {
    gate: Gate,
    // The proof header's line, sent with every answer to a token holder.
    proven: String,
    mcp: Server<E>,
    // Whether MCP clients are admitted at all.
    mcp_on: bool,
    projects: Projects,
}

impl<E: Executor> Router<E> {
    pub(in crate::api) fn new(
        gate: Gate,
        proof: &Token,
        mcp: Server<E>,
        mcp_on: bool,
        projects: Projects,
    ) -> Self {
        Self {
            gate,
            proven: format!("{PROOF_HEADER}: {}\r\n", proof.as_str()),
            mcp,
            mcp_on,
            projects,
        }
    }

    /// Answer the one request on `input`.
    pub(in crate::api) fn respond<R: BufRead, W: Write>(
        &self,
        input: &mut R,
        output: &mut W,
    ) -> io::Result<()> {
        let head = match read_head(input) {
            Ok(Some(head)) => head,
            Ok(None) => return Ok(()),
            Err(HeadError::Malformed) => return write_text(output, 400, "", "not an HTTP request"),
            Err(HeadError::TooLarge) => {
                return write_text(output, 431, "", "the head is too large");
            }
        };
        if !self.gate.admits_host(head.header("host")) {
            return write_text(output, 403, "", "the Host names another server");
        }
        if !self.gate.admits_origin(head.header("origin")) {
            return write_text(output, 403, "", "a page from another origin");
        }
        if path_of(&head.target) != MCP_PATH {
            return assets::respond(assets::FILES, &head, output);
        }
        if !self.gate.authorizes(head.header("authorization")) {
            return write_text(
                output,
                401,
                "WWW-Authenticate: Bearer\r\n",
                "MCP needs this server's token",
            );
        }
        let proven = self.proven.as_str();
        // Naming a folder is for any token holder, whether or not MCP is on.
        if let Some(named) = head.header(PROJECT_HEADER) {
            let added = decode_field(named)
                .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidData))
                .and_then(|folder| self.projects.add(Path::new(&folder)));
            if let Err(e) = added {
                return write_text(
                    output,
                    400,
                    proven,
                    &format!("the folder cannot be opened: {e}"),
                );
            }
        }
        if !self.mcp_on {
            return write_text(
                output,
                403,
                proven,
                "MCP is turned off in the tool's config",
            );
        }
        if head.method != "POST" {
            let fields = format!("{proven}Allow: POST\r\n");
            return write_text(output, 405, &fields, "MCP takes a POST");
        }
        super::transport::http::serve(&self.mcp, &head, proven, input, output)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use concinnity_testing::TempTree;
    use serde_json::{Map, Value, json};

    use super::super::transport::server::Reply;
    use super::super::transport::tools::text_result;
    use super::token::Secrets;
    use super::*;

    struct Always;

    impl Executor for Always {
        fn call(&self, _name: &str, _arguments: Map<String, Value>, reply: Reply) {
            reply.send(text_result(r#"{"ok":true}"#, false));
        }
    }

    const PING: &str = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;

    struct Fixture {
        router: Router<Always>,
        secrets: Secrets,
        projects: Projects,
    }

    fn fixture(mcp_on: bool) -> Fixture {
        let secrets = Secrets::generate().unwrap();
        let projects = Projects::default();
        let router = Router::new(
            Gate::new(8777, secrets.token.clone(), false),
            &secrets.proof,
            Server::new(vec![json!({ "name": "ping" })], Always),
            mcp_on,
            projects.clone(),
        );
        Fixture {
            router,
            secrets,
            projects,
        }
    }

    impl Fixture {
        fn answer(&self, request: &str) -> String {
            let mut output = Vec::new();
            self.router
                .respond(&mut Cursor::new(request.to_string()), &mut output)
                .unwrap();
            String::from_utf8(output).unwrap()
        }

        fn post(&self, headers: &str) -> String {
            self.answer(&format!(
                "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:8777\r\n{headers}Content-Length: {}\r\n\r\n{PING}",
                PING.len()
            ))
        }

        fn bearer(&self) -> String {
            format!("Authorization: Bearer {}\r\n", self.secrets.token.as_str())
        }

        fn proven(&self, response: &str) -> bool {
            let line = format!("{PROOF_HEADER}: {}\r\n", self.secrets.proof.as_str());
            response.contains(&line)
        }
    }

    fn status(response: &str) -> &str {
        &response[9..12]
    }

    #[test]
    fn an_authorized_post_reaches_mcp() {
        let fixture = fixture(true);
        let response = fixture.post(&fixture.bearer());
        assert_eq!(status(&response), "200", "{response}");
        assert!(response.ends_with(r#""result":{}}"#), "{response}");
        assert!(fixture.proven(&response), "{response}");
        let from_page = format!("{}Origin: http://localhost:8777\r\n", fixture.bearer());
        assert_eq!(status(&fixture.post(&from_page)), "200");
    }

    #[test]
    fn mcp_without_the_token_is_unauthorized() {
        let fixture = fixture(true);
        for headers in ["", "Authorization: Bearer nope\r\n"] {
            let response = fixture.post(headers);
            assert_eq!(status(&response), "401", "{response}");
            assert!(response.contains("WWW-Authenticate: Bearer\r\n"));
            assert!(!fixture.proven(&response), "{response}");
        }
    }

    #[test]
    fn another_host_or_another_page_is_forbidden_before_anything_else() {
        let fixture = fixture(true);
        let rebound = fixture.answer(&format!(
            "POST /mcp HTTP/1.1\r\nHost: evil.example:8777\r\n{}\r\n",
            fixture.bearer()
        ));
        assert_eq!(status(&rebound), "403", "{rebound}");
        let page = format!("{}Origin: http://localhost:3000\r\n", fixture.bearer());
        assert_eq!(status(&fixture.post(&page)), "403");
        let no_host = fixture.answer("GET / HTTP/1.1\r\n\r\n");
        assert_eq!(status(&no_host), "403", "{no_host}");
    }

    #[test]
    fn mcp_turned_off_refuses_even_the_token() {
        let fixture = fixture(false);
        let response = fixture.post(&fixture.bearer());
        assert_eq!(status(&response), "403", "{response}");
        assert!(response.contains("turned off"), "{response}");
        assert!(fixture.proven(&response), "{response}");
    }

    #[test]
    fn mcp_takes_only_a_post() {
        let fixture = fixture(true);
        let response = fixture.answer(&format!(
            "GET /mcp HTTP/1.1\r\nHost: localhost:8777\r\n{}\r\n",
            fixture.bearer()
        ));
        assert_eq!(status(&response), "405", "{response}");
        assert!(response.contains("Allow: POST\r\n"));
    }

    #[test]
    fn the_page_loads_without_the_token() {
        let fixture = fixture(true);
        let response = fixture.answer("GET / HTTP/1.1\r\nHost: localhost:8777\r\n\r\n");
        assert_eq!(status(&response), "200", "{response}");
        assert!(response.contains("Content-Type: text/html"), "{response}");
        assert!(!fixture.proven(&response), "{response}");
    }

    #[test]
    fn a_client_names_its_folder_only_with_the_token() {
        let fixture = fixture(true);
        let dir = TempTree::new();
        dir.write("arena/app.jsonl", b"");
        let folder = crate::http::encode_field(&dir.join("arena").to_string_lossy());
        let named = format!("{PROJECT_HEADER}: {folder}\r\n");
        fixture.post(&named);
        assert!(!fixture.projects.admits(&dir.join("arena")));
        fixture.post(&format!("{}{named}", fixture.bearer()));
        assert!(fixture.projects.admits(&dir.join("arena")));
    }

    #[test]
    fn a_folder_is_taken_with_mcp_off_and_a_bad_one_refused() {
        let fixture = fixture(false);
        let dir = TempTree::new();
        dir.write("arena/app.jsonl", b"");
        let folder = crate::http::encode_field(&dir.join("arena").to_string_lossy());
        let response = fixture.post(&format!(
            "{}{PROJECT_HEADER}: {folder}\r\n",
            fixture.bearer()
        ));
        assert_eq!(status(&response), "403", "{response}");
        assert!(fixture.projects.admits(&dir.join("arena")));
        for bad in [
            dir.join("missing").to_string_lossy().into_owned(),
            "%zz".to_string(),
        ] {
            let named = format!("{PROJECT_HEADER}: {bad}\r\n");
            let response = fixture.post(&format!("{}{named}", fixture.bearer()));
            assert_eq!(status(&response), "400", "{response}");
            assert!(fixture.proven(&response), "{response}");
        }
    }

    #[test]
    fn a_closed_connection_is_not_answered_and_a_broken_one_is_refused() {
        let fixture = fixture(true);
        assert!(fixture.answer("").is_empty());
        assert_eq!(status(&fixture.answer("GET\r\n\r\n")), "400");
        let padded = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(1 << 16));
        assert_eq!(status(&fixture.answer(&padded)), "431");
    }
}
