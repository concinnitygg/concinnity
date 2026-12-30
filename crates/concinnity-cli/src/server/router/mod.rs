//! The local HTTP server `cn serve` and `cn mcp` run: one
//! request per connection, checked by the gate and then routed to MCP at
//! `/mcp`, a client's ask to open the page at `/open`, the opened page's swap
//! of its one-time code for its token at `/claim`, the page's calls at `/api`,
//! its feed at `/events`, the page agent's tools at `/agent`, the page's
//! uploads at `/upload`, or the UI's own files.
//!
//! Everything here works over a `BufRead` / `Write` pair, so the whole surface
//! is exercised without a socket:
//!   gate    the Host, Origin and token checks
//!   secrets the secrets each server start makes
//!   assets  the UI's files, built into the binary
//!   events  the feed, sent to the page as it grows
//!   websocket  the connection the page reads the feed on
//!   listen  the loopback listener that hands each connection here
//!   peer    which user opened a connection

mod assets;
mod events;
pub(crate) mod gate;
pub(crate) mod listen;
pub(crate) mod peer;
pub(crate) mod secrets;
mod websocket;

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::Arc;

use super::upload::{self, UPLOAD_PATH};
use gate::{Gate, Holder};
use peer::Peer;

use crate::server::rpc::read_body;
use concinnity_api::agent::token::Token;
use concinnity_api::backend::Services;
use concinnity_api::console::announce;
use concinnity_api::host::projects::Grant;
use concinnity_api::transport::server::Executor;
#[cfg(test)]
use concinnity_api::{
    agent::{Agents, sessions::Sessions},
    console::settings::LiveSettings,
    feed::Feed,
    host::projects::Projects,
    settings::ToolSettings,
    transport::server::{Reply, Server},
};
#[cfg(test)]
use serde_json::{Map, Value};

use crate::http::{Head, HeadError, decode_field, path_of, read_head, write_text};

/// The path MCP is served at.
pub(crate) const MCP_PATH: &str = "/mcp";

/// The path a client asks the server to open its page at.
pub(crate) const OPEN_PATH: &str = "/open";

/// The path the page the server opened swaps its one-time code for its token
/// at.
pub(crate) const CLAIM_PATH: &str = "/claim";

/// The path the page makes its calls at.
pub(crate) const API_PATH: &str = "/api";

/// The path the prompt's agents reach their tools at.
pub(crate) const AGENT_PATH: &str = "/agent";

/// The path the page reads the feed at.
pub(crate) const EVENTS_PATH: &str = "/events";

/// The header a `cn mcp` that joined the server names the folder it
/// was started in with, so sessions may open it.
pub(crate) const PROJECT_HEADER: &str = "concinnity-project";

/// The header the server proves itself with to a client that presented its
/// token.
pub(crate) const PROOF_HEADER: &str = "concinnity-proof";

/// The server's page, opened with a one-time code it swaps for its token.
pub(crate) trait Page: Send + Sync {
    /// Open the page in the person's browser with a new code.
    ///
    /// # Errors
    ///
    /// When no browser could be started.
    fn show(&self) -> io::Result<()>;

    /// Whether `code`, from `peer`, is the page's current one, which it uses
    /// up.
    fn claim(&self, code: &str, peer: Peer) -> bool;
}

#[cfg(test)]
pub(crate) struct NoPage;

#[cfg(test)]
impl Page for NoPage {
    fn show(&self) -> io::Result<()> {
        Err(io::Error::other("no browser here"))
    }

    fn claim(&self, _code: &str, _peer: Peer) -> bool {
        false
    }
}

// The host's sessions, once the host is gone.
#[cfg(test)]
fn no_sessions() -> Sessions {
    struct Gone;
    impl Executor for Gone {
        fn call(&self, _: &str, _: Map<String, Value>, _: Reply) {}
    }
    Sessions::new(Gone, Gone)
}

// `mcp` and `console` with MCP admitted, no folder known, and the default
// settings kept nowhere.
#[cfg(test)]
fn admitting<E>(mcp: Server<E>, console: Server<E>) -> Services<E> {
    crate::test_support::keep_out_of_home();
    let feed = Feed::default();
    let settings = Arc::new(LiveSettings::new(ToolSettings::default(), None));
    let projects = Projects::default();
    let agents = Agents::new(
        feed.clone(),
        Arc::clone(&settings),
        projects.clone(),
        None,
        None,
        no_sessions(),
    );
    Services {
        mcp: Arc::new(mcp),
        console: Arc::new(console),
        feed,
        settings,
        projects,
        agents,
    }
}

/// What the server answers each request with.
pub(crate) struct Router<E> {
    gate: Gate,
    // The proof header's line, sent with every answer to a token holder.
    proven: String,
    services: Services<E>,
    page: Arc<dyn Page>,
}

impl<E: Executor> Router<E> {
    pub(crate) fn new(
        gate: Gate,
        proof: &Token,
        services: Services<E>,
        page: Arc<dyn Page>,
    ) -> Self {
        Self {
            gate,
            proven: format!("{PROOF_HEADER}: {}\r\n", proof.as_str()),
            services,
            page,
        }
    }

    /// Answer the one request on `input`, from `peer`.
    pub(crate) fn respond<R: BufRead + Send, W: Write>(
        &self,
        peer: Peer,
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
        let path = path_of(&head.target);
        let needs = match path {
            CLAIM_PATH => return self.claim(&head, peer, input, output),
            AGENT_PATH => return self.agent(&head, input, output),
            MCP_PATH | OPEN_PATH => Holder::Client,
            EVENTS_PATH => return self.events(&head, input, output),
            API_PATH | UPLOAD_PATH => Holder::Page,
            _ => return assets::respond(concinnity_api::page::FILES, &head, output),
        };
        if self.gate.holder(head.header("authorization")) != Some(needs) {
            return unauthorized(needs, output);
        }
        match path {
            MCP_PATH => self.mcp(&head, input, output),
            OPEN_PATH => self.open(&head, output),
            API_PATH if head.method == "POST" => {
                crate::server::rpc::serve(&self.services.console, &head, "", input, output)
            }
            API_PATH => write_text(output, 405, "Allow: POST\r\n", "the API takes a POST"),
            _ => {
                // Held until the file is in, so no prompt or undo overlaps it.
                let landing = self.services.agents.uploading();
                let busy = landing.as_ref().err().copied();
                upload::serve(
                    &head,
                    &self.services.projects,
                    busy,
                    &self.services.settings,
                    input,
                    output,
                )
            }
        }
    }

    // The page's feed, over a WebSocket that offers the page's token.
    fn events<R: BufRead + Send, W: Write>(
        &self,
        head: &Head,
        input: &mut R,
        output: &mut W,
    ) -> io::Result<()> {
        let token = websocket::token(head);
        if !token.is_some_and(|token| self.gate.page_token().matches(token)) {
            return unauthorized(Holder::Page, output);
        }
        if head.method != "GET" {
            return write_text(output, 405, "Allow: GET\r\n", "the events take a GET");
        }
        let Some(key) = websocket::key(head) else {
            return write_text(
                output,
                426,
                websocket::WANTED,
                "the events are read over a WebSocket",
            );
        };
        websocket::accept(key, output)?;
        events::serve(&self.services.feed, events::KEEP_ALIVE, input, output)
    }

    // The page the server opened, swapping its one-time code for its token.
    fn claim<R: BufRead, W: Write>(
        &self,
        head: &Head,
        peer: Peer,
        input: &mut R,
        output: &mut W,
    ) -> io::Result<()> {
        if head.method != "POST" {
            return write_text(
                output,
                405,
                "Allow: POST\r\n",
                "a code is swapped by a POST",
            );
        }
        let code = match read_body(head, input) {
            Ok(code) => code,
            Err((status, why)) => return write_text(output, status, "", why),
        };
        if self.page.claim(code.trim(), peer) {
            let token = self.gate.page_token().as_str();
            write_text(output, 200, "Cache-Control: no-store\r\n", token)
        } else {
            write_text(
                output,
                403,
                "",
                "this code was used or has expired; run `cn` to open the page again",
            )
        }
    }

    // A client's ask to open the page, whether or not MCP is on.
    fn open<W: Write>(&self, head: &Head, output: &mut W) -> io::Result<()> {
        let proven = self.proven.as_str();
        if head.method != "POST" {
            let fields = format!("{proven}Allow: POST\r\n");
            return write_text(output, 405, &fields, "opening the page takes a POST");
        }
        match self.page.show() {
            Ok(()) => write_text(output, 200, proven, "the page is opening"),
            Err(e) => write_text(
                output,
                500,
                proven,
                &format!("could not open a browser: {e}"),
            ),
        }
    }

    // The live run's agent, calling its tools with the run's token.
    fn agent<R: BufRead, W: Write>(
        &self,
        head: &Head,
        input: &mut R,
        output: &mut W,
    ) -> io::Result<()> {
        let token = head
            .header("authorization")
            .and_then(|field| field.split_once(' '))
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
            .map(|(_, token)| token.trim());
        let Some(tools) = token.and_then(|token| self.services.agents.tools(token)) else {
            return write_text(
                output,
                401,
                "WWW-Authenticate: Bearer\r\n",
                "this needs the live prompt's token",
            );
        };
        if head.method != "POST" {
            return write_text(
                output,
                405,
                "Allow: POST\r\n",
                "the agent's tools take a POST",
            );
        }
        crate::server::rpc::serve(&tools, head, "", input, output)
    }

    // A request at `/mcp` from a token holder.
    fn mcp<R: BufRead, W: Write>(
        &self,
        head: &Head,
        input: &mut R,
        output: &mut W,
    ) -> io::Result<()> {
        let proven = self.proven.as_str();
        // Naming a folder is for any token holder, whether or not MCP is on.
        if let Some(named) = head.header(PROJECT_HEADER) {
            let projects = &self.services.projects;
            let added = decode_field(named)
                .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidData))
                .and_then(|folder| projects.add(Path::new(&folder), Grant::Client));
            match added {
                Ok(true) => announce(&self.services.feed, projects),
                Ok(false) => {}
                Err(e) => {
                    return write_text(
                        output,
                        400,
                        proven,
                        &format!("the folder cannot be opened: {e}"),
                    );
                }
            }
        }
        if !self.services.settings.admits_mcp() {
            return write_text(
                output,
                403,
                proven,
                "MCP is turned off in the tool's settings",
            );
        }
        if head.method != "POST" {
            let fields = format!("{proven}Allow: POST\r\n");
            return write_text(output, 405, &fields, "MCP takes a POST");
        }
        crate::server::rpc::serve(&self.services.mcp, head, proven, input, output)
    }
}

// The answer to a request without the token `needs` holds.
fn unauthorized<W: Write>(needs: Holder, output: &mut W) -> io::Result<()> {
    let message = match needs {
        Holder::Client => "this needs the server's token",
        Holder::Page => "this needs the token of the page the server opened",
    };
    write_text(output, 401, "WWW-Authenticate: Bearer\r\n", message)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use concinnity_testing::TempTree;
    use serde_json::json;

    use super::secrets::Secrets;
    use super::*;
    use concinnity_api::console::Console;
    use concinnity_api::export::Exports;
    use concinnity_api::feed::Event;
    use concinnity_api::transport::tools::text_result;

    struct Always;

    impl Executor for Always {
        fn call(&self, _name: &str, _arguments: Map<String, Value>, reply: Reply) {
            reply.send(text_result(r#"{"ok":true}"#, false));
        }
    }

    const PING: &str = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;

    // What a browser asks for a WebSocket with.
    const WEBSOCKET: &str = "Connection: Upgrade\r\nUpgrade: websocket\r\n\
                             Sec-WebSocket-Version: 13\r\n\
                             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n";

    // Counts the asks to open the page, and takes the code `CODE` once.
    #[derive(Clone, Default)]
    struct Shown(Arc<std::sync::Mutex<(u32, bool)>>);

    const CODE: &str = "c0de";

    impl Page for Shown {
        fn show(&self) -> io::Result<()> {
            self.0.lock().unwrap().0 += 1;
            Ok(())
        }

        fn claim(&self, code: &str, _peer: Peer) -> bool {
            let mut shown = self.0.lock().unwrap();
            let fresh = code == CODE && !shown.1;
            shown.1 |= fresh;
            fresh
        }
    }

    struct Fixture {
        router: Router<Always>,
        secrets: Secrets,
        page: Token,
        projects: Projects,
        shown: Shown,
    }

    fn fixture(mcp_on: bool) -> Fixture {
        crate::test_support::keep_out_of_home();
        let secrets = Secrets::generate().unwrap();
        let projects = Projects::default();
        let feed = Feed::default();
        let settings = Arc::new(LiveSettings::new(
            ToolSettings {
                mcp: mcp_on,
                ..ToolSettings::default()
            },
            None,
        ));
        let agents = Agents::new(
            feed.clone(),
            Arc::clone(&settings),
            projects.clone(),
            None,
            None,
            no_sessions(),
        );
        let console = Console::new(
            Arc::clone(&settings),
            projects.clone(),
            feed.clone(),
            "/home".into(),
            agents.clone(),
            Exports::new(
                feed.clone(),
                Arc::clone(&settings),
                projects.clone(),
                agents.clone(),
            ),
        );
        let tools = || vec![json!({ "name": "ping" })];
        let shown = Shown::default();
        let services = Services {
            mcp: Arc::new(Server::new(tools(), Always)),
            console: Arc::new(Server::new(tools(), Always).with_methods(console)),
            feed,
            settings,
            projects: projects.clone(),
            agents,
        };
        let page = Token::generate().unwrap();
        let router = Router::new(
            Gate::new(8777, secrets.token.clone(), page.clone(), false),
            &secrets.proof,
            services,
            Arc::new(shown.clone()),
        );
        Fixture {
            router,
            secrets,
            page,
            projects,
            shown,
        }
    }

    impl Fixture {
        fn answer(&self, request: &str) -> String {
            let mut output = Vec::new();
            self.router
                .respond(
                    Peer::Unknown,
                    &mut Cursor::new(request.to_string()),
                    &mut output,
                )
                .unwrap();
            String::from_utf8(output).unwrap()
        }

        fn post(&self, headers: &str) -> String {
            self.post_to(MCP_PATH, headers, PING)
        }

        fn post_to(&self, path: &str, headers: &str, body: &str) -> String {
            self.answer(&format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:8777\r\n{headers}Content-Length: {}\r\n\r\n{body}",
                body.len()
            ))
        }

        fn bearer(&self) -> String {
            format!("Authorization: Bearer {}\r\n", self.secrets.token.as_str())
        }

        // The page's own token, from the page the server's origin serves.
        fn page(&self) -> String {
            format!(
                "Authorization: Bearer {}\r\nOrigin: http://127.0.0.1:8777\r\n",
                self.page.as_str()
            )
        }

        // A page of `origin` opening the events with `token`, asking for the
        // WebSocket with `fields`.
        fn events_request(token: &str, origin: &str, fields: &str) -> String {
            format!(
                "GET {EVENTS_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8777\r\nOrigin: {origin}\r\n\
                 Sec-WebSocket-Protocol: concinnity, bearer.{token}\r\n{fields}\r\n"
            )
        }

        fn ask_events(&self, token: &str, origin: &str, fields: &str) -> String {
            self.answer(&Self::events_request(token, origin, fields))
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
    fn the_page_calls_its_methods_and_the_tools_with_its_token_even_with_mcp_off() {
        let fixture = fixture(false);
        let info = r#"{"jsonrpc":"2.0","id":1,"method":"server/info"}"#;
        let response = fixture.post_to(API_PATH, &fixture.page(), info);
        assert_eq!(status(&response), "200", "{response}");
        assert!(response.contains(r#""folder":"/home""#), "{response}");
        assert!(!fixture.proven(&response), "{response}");
        let call = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ping"}}"#;
        let response = fixture.post_to(API_PATH, &fixture.page(), call);
        assert!(response.contains(r#"\"ok\":true"#), "{response}");

        let from_elsewhere = fixture.page().replace("127.0.0.1:8777", "localhost:3000");
        assert_eq!(
            status(&fixture.post_to(API_PATH, &from_elsewhere, info)),
            "403"
        );
    }

    // A client token is for MCP alone: it neither turns MCP back on through
    // the page's methods nor reads the feed.
    #[test]
    fn the_page_needs_its_own_token_and_mcp_the_clients() {
        let fixture = fixture(false);
        let set =
            r#"{"jsonrpc":"2.0","id":1,"method":"settings/set","params":{"values":{"mcp":true}}}"#;
        for headers in [String::new(), fixture.bearer()] {
            let response = fixture.post_to(API_PATH, &headers, set);
            assert_eq!(status(&response), "401", "{response}");
        }
        for token in ["nope", fixture.secrets.token.as_str()] {
            let events = fixture.ask_events(token, "http://127.0.0.1:8777", WEBSOCKET);
            assert_eq!(status(&events), "401", "{events}");
        }
        assert!(!fixture.router.services.settings.admits_mcp());
        let response = fixture.post(&fixture.page());
        assert_eq!(status(&response), "401", "{response}");
        assert!(!fixture.proven(&response), "{response}");
    }

    #[test]
    fn a_client_asks_the_server_to_open_its_page_even_with_mcp_off() {
        let fixture = fixture(false);
        let response = fixture.post_to(OPEN_PATH, &fixture.bearer(), "");
        assert_eq!(status(&response), "200", "{response}");
        assert!(fixture.proven(&response), "{response}");
        assert_eq!(fixture.shown.0.lock().unwrap().0, 1);
        for headers in [String::new(), fixture.page()] {
            let response = fixture.post_to(OPEN_PATH, &headers, "");
            assert_eq!(status(&response), "401", "{response}");
        }
        let get = fixture.answer(&format!(
            "GET {OPEN_PATH} HTTP/1.1\r\nHost: localhost:8777\r\n{}\r\n",
            fixture.bearer()
        ));
        assert_eq!(status(&get), "405", "{get}");
        assert_eq!(fixture.shown.0.lock().unwrap().0, 1);
    }

    #[test]
    fn the_page_only_posts_to_the_api_and_reads_the_events_with_its_token() {
        let fixture = fixture(true);
        let get = |path: &str, headers: &str| {
            fixture.answer(&format!(
                "GET {path} HTTP/1.1\r\nHost: localhost:8777\r\n{headers}\r\n"
            ))
        };
        assert_eq!(status(&get(API_PATH, &fixture.page())), "405");
        // The token opens the events only as a WebSocket offers it.
        assert_eq!(status(&get(EVENTS_PATH, &fixture.page())), "401");
        let offered = format!(
            "Sec-WebSocket-Protocol: bearer.{}\r\n",
            fixture.page.as_str()
        );
        let posted = fixture.post_to(EVENTS_PATH, &offered, "{}");
        assert_eq!(status(&posted), "405", "{posted}");
    }

    #[test]
    fn the_events_open_only_as_a_websocket_from_the_servers_own_page() {
        let fixture = fixture(false);
        let (token, own) = (fixture.page.as_str(), "http://127.0.0.1:8777");
        for origin in ["http://localhost:3000", "http://evil.example", "null"] {
            let refused = fixture.ask_events(token, origin, WEBSOCKET);
            assert_eq!(status(&refused), "403", "{refused}");
        }
        for (from, to) in [
            ("Upgrade: websocket\r\n", ""),
            ("Version: 13", "Version: 8"),
        ] {
            let refused = fixture.ask_events(token, own, &WEBSOCKET.replace(from, to));
            assert_eq!(status(&refused), "426", "{refused}");
        }
        // The page goes once the handshake is answered, which ends the events.
        let request = Fixture::events_request(token, own, WEBSOCKET);
        let mut answer = [0; 512];
        let mut output = &mut answer[..];
        fixture.router.services.feed.publish(&Event::Settings {
            values: json!("x".repeat(512)),
        });
        let input = &mut Cursor::new(request);
        assert!(
            fixture
                .router
                .respond(Peer::Unknown, input, &mut output)
                .is_err()
        );
        let answer = String::from_utf8_lossy(&answer);
        assert_eq!(status(&answer), "101", "{answer}");
        assert!(!answer.contains(token), "{answer}");
    }

    #[test]
    fn the_opened_page_swaps_its_code_once_for_its_token() {
        let fixture = fixture(false);
        let origin = "Origin: http://127.0.0.1:8777\r\n";
        let wrong = fixture.post_to(CLAIM_PATH, origin, "nope");
        assert_eq!(status(&wrong), "403", "{wrong}");
        let elsewhere = fixture.post_to(CLAIM_PATH, "Origin: http://localhost:3000\r\n", CODE);
        assert_eq!(status(&elsewhere), "403", "{elsewhere}");
        let swapped = fixture.post_to(CLAIM_PATH, origin, CODE);
        assert_eq!(status(&swapped), "200", "{swapped}");
        assert!(swapped.ends_with(fixture.page.as_str()), "{swapped}");
        assert!(swapped.contains("Cache-Control: no-store\r\n"), "{swapped}");
        let again = fixture.post_to(CLAIM_PATH, origin, CODE);
        assert_eq!(status(&again), "403", "{again}");
        let get = fixture.answer(&format!(
            "GET {CLAIM_PATH} HTTP/1.1\r\nHost: localhost:8777\r\n\r\n"
        ));
        assert_eq!(status(&get), "405", "{get}");
    }

    #[test]
    fn a_folder_a_client_names_is_announced_once() {
        let fixture = fixture(true);
        let dir = TempTree::new();
        dir.write("arena/app.jsonl", b"");
        let folder = crate::http::encode_field(&dir.join("arena").to_string_lossy());
        let named = format!("{}{PROJECT_HEADER}: {folder}\r\n", fixture.bearer());
        fixture.post(&named);
        fixture.post(&named);
        let announced = fixture.router.services.feed.subscribe().backlog;
        assert_eq!(announced.len(), 1);
        assert!(
            announced[0].contains(r#""kind":"projects""#),
            "{}",
            announced[0]
        );
    }

    #[test]
    fn a_closed_connection_is_not_answered_and_a_broken_one_is_refused() {
        let fixture = fixture(true);
        assert!(fixture.answer("").is_empty());
        assert_eq!(status(&fixture.answer("GET\r\n\r\n")), "400");
        let padded = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(1 << 16));
        assert_eq!(status(&fixture.answer(&padded)), "431");
    }

    use concinnity_api::host::projects::Grant;

    // Hands out `first`, then holds the next read, saying so on `reached`,
    // until `go` lets the rest through.
    struct Held {
        first: Cursor<Vec<u8>>,
        rest: Cursor<Vec<u8>>,
        reached: std::sync::mpsc::Sender<()>,
        go: std::sync::mpsc::Receiver<()>,
        waited: bool,
    }

    impl io::Read for Held {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.first.read(buf)?;
            if n > 0 {
                return Ok(n);
            }
            if !self.waited {
                self.waited = true;
                self.reached.send(()).unwrap();
                self.go.recv().unwrap();
            }
            self.rest.read(buf)
        }
    }

    impl Fixture {
        // An upload of `body` as `name` into `folder`, as the page sends it.
        fn upload(&self, folder: &Path, name: &str, body: &str, replace: bool) -> String {
            format!(
                "POST {UPLOAD_PATH} HTTP/1.1\r\nHost: 127.0.0.1:8777\r\n{}\
                 concinnity-folder: {}\r\nconcinnity-file: {name}\r\n{}Content-Length: {}\r\n\r\n{body}",
                self.page(),
                crate::http::encode_field(&folder.to_string_lossy()),
                if replace {
                    "concinnity-replace: 1\r\n"
                } else {
                    ""
                },
                body.len()
            )
        }

        // Answer `request` with its body held halfway until `go` says, on a
        // thread of `scope`, telling `held` once it is.
        fn held<'s>(
            &'s self,
            scope: &'s std::thread::Scope<'s, '_>,
            request: &str,
        ) -> (
            std::thread::ScopedJoinHandle<'s, String>,
            std::sync::mpsc::Sender<()>,
        ) {
            let (held, reached) = std::sync::mpsc::channel();
            let (go, wait) = std::sync::mpsc::channel();
            let cut = request.len() - 4;
            let reader = Held {
                first: Cursor::new(request.as_bytes()[..cut].to_vec()),
                rest: Cursor::new(request.as_bytes()[cut..].to_vec()),
                reached: held,
                go: wait,
                waited: false,
            };
            let answer = scope.spawn(move || {
                let mut input = io::BufReader::with_capacity(16, reader);
                let mut output = Vec::new();
                self.router
                    .respond(Peer::Unknown, &mut input, &mut output)
                    .unwrap();
                String::from_utf8(output).unwrap()
            });
            reached.recv().unwrap();
            (answer, go)
        }
    }

    // A project with an application that includes `props.jsonl`.
    fn lamp(fixture: &Fixture) -> TempTree {
        let tree = TempTree::new();
        tree.write(
            "app.jsonl",
            "[\"AppConfig\",{\"name\":\"lamp\"}]\n[\"Include\",{\"path\":\"assets/props.jsonl\"}]\n",
        );
        tree.write(
            "assets/props.jsonl",
            "[\"TextLabel\",{\"content\":\"Hi\"}]\n",
        );
        fixture.projects.add(tree.path(), Grant::Client).unwrap();
        tree
    }

    #[test]
    fn a_second_upload_is_refused_while_one_lands() {
        let fixture = fixture(false);
        let tree = lamp(&fixture);
        let first = fixture.upload(tree.path(), "a.txt", "Alpha text\n", false);
        let second = fixture.upload(tree.path(), "b.txt", "Beta\n", false);
        std::thread::scope(|scope| {
            let (answer, go) = fixture.held(scope, &first);
            let refused = fixture.answer(&second);
            assert_eq!(status(&refused), "409", "{refused}");
            assert!(refused.contains("another file is being added"), "{refused}");
            assert!(!tree.join("assets/b.txt").exists());
            go.send(()).unwrap();
            let answer = answer.join().unwrap();
            assert_eq!(status(&answer), "200", "{answer}");
        });
        let added = fixture.answer(&second);
        assert_eq!(status(&added), "200", "{added}");
        let app = std::fs::read_to_string(tree.join("app.jsonl")).unwrap();
        assert!(app.contains("Alpha") && app.contains("Beta"), "{app}");
    }

    #[test]
    fn a_failed_replace_puts_back_only_what_it_changed() {
        let fixture = fixture(false);
        let tree = lamp(&fixture);
        let broken = fixture.upload(tree.path(), "props.jsonl", "[\"NoSuchType\",{}]\n", true);
        let other = fixture.upload(tree.path(), "b.txt", "Beta\n", false);
        std::thread::scope(|scope| {
            let (answer, go) = fixture.held(scope, &broken);
            assert_eq!(status(&fixture.answer(&other)), "409");
            go.send(()).unwrap();
            let answer = answer.join().unwrap();
            assert_eq!(status(&answer), "422", "{answer}");
        });
        assert_eq!(status(&fixture.answer(&other)), "200");
        let app = std::fs::read_to_string(tree.join("app.jsonl")).unwrap();
        assert!(app.contains("Beta") && app.contains("props.jsonl"), "{app}");
        let props = std::fs::read_to_string(tree.join("assets/props.jsonl")).unwrap();
        assert!(props.contains("Hi"), "{props}");
    }
}
