//! Who the server answers: a request must name this server as its host, come
//! from no page but its own, and carry the token for anything past the UI's
//! own files.

use super::token::Token;

/// The port Vite's dev server serves the UI from, whose page the server
/// answers under `--dev`.
pub(in crate::api) const DEV_PORT: u16 = 5173;

/// The checks every request passes before it is routed.
#[derive(Debug)]
pub(in crate::api) struct Gate {
    port: u16,
    token: Token,
    dev: bool,
}

impl Gate {
    /// The checks for a server on `port` whose token is `token`. `dev` also
    /// admits the page Vite's dev server serves.
    pub(in crate::api) fn new(port: u16, token: Token, dev: bool) -> Self {
        Self { port, token, dev }
    }

    /// Whether a request's `Host` names this server, so a page whose name
    /// was rebound to this machine cannot reach it.
    pub(in crate::api) fn admits_host(&self, host: Option<&str>) -> bool {
        host.is_some_and(|host| is_loopback(host, self.port))
    }

    /// Whether a request's `Origin`, when it has one, is this server's page.
    /// A request without one did not come from a page.
    pub(in crate::api) fn admits_origin(&self, origin: Option<&str>) -> bool {
        let Some(origin) = origin else {
            return true;
        };
        origin.strip_prefix("http://").is_some_and(|authority| {
            is_loopback(authority, self.port) || (self.dev && is_loopback(authority, DEV_PORT))
        })
    }

    /// Whether a request's `Authorization` presents this server's token.
    pub(in crate::api) fn authorizes(&self, authorization: Option<&str>) -> bool {
        authorization
            .and_then(|value| value.split_once(' '))
            .is_some_and(|(scheme, token)| {
                scheme.eq_ignore_ascii_case("bearer") && self.token.matches(token.trim())
            })
    }
}

// HTTP's port, which an authority leaves out.
const HTTP_PORT: u16 = 80;

// Whether `authority` is this machine's loopback name or address with `port`.
fn is_loopback(authority: &str, port: u16) -> bool {
    let (host, named) = match authority.rsplit_once(':') {
        Some((host, named)) => (host, named.parse().ok()),
        None => (authority, Some(HTTP_PORT)),
    };
    named == Some(port) && (host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PORT: u16 = 8777;

    fn gate(dev: bool) -> (Gate, Token) {
        let token = Token::generate().unwrap();
        (Gate::new(PORT, token.clone(), dev), token)
    }

    #[test]
    fn only_this_servers_own_host_is_admitted() {
        let (gate, _) = gate(false);
        for host in ["127.0.0.1:8777", "localhost:8777", "LOCALHOST:8777"] {
            assert!(gate.admits_host(Some(host)), "{host}");
        }
        for host in [
            "127.0.0.1",
            "localhost",
            "127.0.0.1:8778",
            "evil.example:8777",
            "localhost.evil.example:8777",
            "[::1]:8777",
            "",
        ] {
            assert!(!gate.admits_host(Some(host)), "{host}");
        }
        assert!(!gate.admits_host(None));
        let http = Gate::new(HTTP_PORT, Token::generate().unwrap(), false);
        for host in ["127.0.0.1", "localhost:80"] {
            assert!(http.admits_host(Some(host)), "{host}");
        }
        assert!(http.admits_origin(Some("http://localhost")));
    }

    // Another server on this machine is another page: a dev server on another
    // port must not drive this one.
    #[test]
    fn only_this_servers_own_page_is_an_admitted_origin() {
        let (gate, _) = gate(false);
        assert!(gate.admits_origin(None));
        for origin in ["http://127.0.0.1:8777", "http://localhost:8777"] {
            assert!(gate.admits_origin(Some(origin)), "{origin}");
        }
        for origin in [
            "http://localhost:3000",
            "http://localhost:5173",
            "https://127.0.0.1:8777",
            "http://evil.example",
            "http://127.0.0.1:8777.evil.example",
            "null",
            "file://",
        ] {
            assert!(!gate.admits_origin(Some(origin)), "{origin}");
        }
    }

    #[test]
    fn dev_also_admits_the_vite_page() {
        let (gate, _) = gate(true);
        for origin in ["http://localhost:5173", "http://127.0.0.1:5173"] {
            assert!(gate.admits_origin(Some(origin)), "{origin}");
        }
        assert!(!gate.admits_origin(Some("http://localhost:3000")));
        assert!(!gate.admits_host(Some("localhost:5173")));
    }

    #[test]
    fn only_the_token_as_a_bearer_authorizes() {
        let (gate, token) = gate(false);
        for value in [
            format!("Bearer {}", token.as_str()),
            format!("bearer {}", token.as_str()),
        ] {
            assert!(gate.authorizes(Some(&value)), "{value}");
        }
        for value in [
            token.as_str().to_string(),
            format!("Basic {}", token.as_str()),
            "Bearer ".to_string(),
            format!("Bearer {}0", token.as_str()),
        ] {
            assert!(!gate.authorizes(Some(&value)), "{value}");
        }
        assert!(!gate.authorizes(None));
    }
}
