//! Who the server answers: a request must name this server as its host, come
//! from no page but its own, and carry a token for anything past the UI's own
//! files: the client token for MCP, the page token for the page's calls.

use crate::api::agent::token::Token;

/// The port Vite's dev server serves the UI from, whose page the server
/// answers under `--dev`.
pub(in crate::api) const DEV_PORT: u16 = 5173;

/// Who presented a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::api) enum Holder {
    /// A client that read the server's record.
    Client,
    /// The page the server opened.
    Page,
}

/// The checks every request passes before it is routed.
#[derive(Debug)]
pub(in crate::api) struct Gate {
    port: u16,
    token: Token,
    page: Token,
    dev: bool,
}

impl Gate {
    /// The checks for a server on `port` whose clients present `token` and
    /// whose page presents `page`. `dev` also admits the page Vite's dev
    /// server serves.
    pub(in crate::api) fn new(port: u16, token: Token, page: Token, dev: bool) -> Self {
        Self {
            port,
            token,
            page,
            dev,
        }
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

    /// The token the page presents.
    pub(in crate::api) fn page_token(&self) -> &Token {
        &self.page
    }

    /// Whose token a request's `Authorization` presents, if either.
    pub(in crate::api) fn holder(&self, authorization: Option<&str>) -> Option<Holder> {
        let (scheme, token) = authorization?.split_once(' ')?;
        if !scheme.eq_ignore_ascii_case("bearer") {
            return None;
        }
        let token = token.trim();
        if self.token.matches(token) {
            Some(Holder::Client)
        } else if self.page.matches(token) {
            Some(Holder::Page)
        } else {
            None
        }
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

    fn gate(dev: bool) -> (Gate, Token, Token) {
        let (token, page) = (Token::generate().unwrap(), Token::generate().unwrap());
        (
            Gate::new(PORT, token.clone(), page.clone(), dev),
            token,
            page,
        )
    }

    #[test]
    fn only_this_servers_own_host_is_admitted() {
        let (gate, ..) = gate(false);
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
        let token = Token::generate().unwrap();
        let http = Gate::new(HTTP_PORT, token.clone(), token, false);
        for host in ["127.0.0.1", "localhost:80"] {
            assert!(http.admits_host(Some(host)), "{host}");
        }
        assert!(http.admits_origin(Some("http://localhost")));
    }

    // Another server on this machine is another page: a dev server on another
    // port must not drive this one.
    #[test]
    fn only_this_servers_own_page_is_an_admitted_origin() {
        let (gate, ..) = gate(false);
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
        let (gate, ..) = gate(true);
        for origin in ["http://localhost:5173", "http://127.0.0.1:5173"] {
            assert!(gate.admits_origin(Some(origin)), "{origin}");
        }
        assert!(!gate.admits_origin(Some("http://localhost:3000")));
        assert!(!gate.admits_host(Some("localhost:5173")));
    }

    #[test]
    fn each_token_as_a_bearer_names_its_holder() {
        let (gate, token, page) = gate(false);
        for (value, holder) in [
            (format!("Bearer {}", token.as_str()), Holder::Client),
            (format!("bearer {}", token.as_str()), Holder::Client),
            (format!("Bearer {}", page.as_str()), Holder::Page),
        ] {
            assert_eq!(gate.holder(Some(&value)), Some(holder), "{value}");
        }
        for value in [
            token.as_str().to_string(),
            format!("Basic {}", token.as_str()),
            "Bearer ".to_string(),
            format!("Bearer {}0", token.as_str()),
            format!("Bearer {}0", page.as_str()),
        ] {
            assert_eq!(gate.holder(Some(&value)), None, "{value}");
        }
        assert_eq!(gate.holder(None), None);
    }
}
