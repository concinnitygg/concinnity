//! Fetching over HTTPS, verified against the system's certificate store.

use std::fmt::Write;
use std::io::{self, Read};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use sha2::{Digest, Sha256};
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};
use ureq::{Agent, ResponseExt};

/// How many times a request that fails for a passing reason is tried.
const ATTEMPTS: u32 = 3;

/// How long a request waits on a server that has gone quiet before it fails.
const STALL: Duration = Duration::from_secs(30);

/// The body at `url`, following redirects.
///
/// # Errors
///
/// When the request fails.
pub(crate) fn get(url: &str) -> io::Result<Vec<u8>> {
    get_reporting(url, &mut |_| {})
}

/// How much of a download has arrived.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Received {
    pub(crate) bytes: u64,
    /// The body's size, when the server says.
    pub(crate) total: Option<u64>,
}

/// [`get`], handing `received` the download's progress as it arrives.
///
/// # Errors
///
/// When the request fails.
pub(crate) fn get_reporting(url: &str, received: &mut dyn FnMut(Received)) -> io::Result<Vec<u8>> {
    let agent = agent();
    // The body is read inside the retry, so a connection dropped part way
    // through a large download starts it again.
    retried(url, || {
        let response = agent.get(url).call()?;
        let body = response.into_body();
        let total = body.content_length();
        read_reporting(&mut body.into_reader(), total, received).map_err(ureq::Error::Io)
    })
}

// How much is read at a time, and so how often progress is handed on.
const CHUNK: usize = 64 * 1024;

// Everything `reader` holds, handing `received` the count after each read.
fn read_reporting(
    reader: &mut dyn Read,
    total: Option<u64>,
    received: &mut dyn FnMut(Received),
) -> io::Result<Vec<u8>> {
    let capacity = total.and_then(|t| usize::try_from(t).ok()).unwrap_or(0);
    let mut body = Vec::with_capacity(capacity);
    let mut chunk = vec![0; CHUNK];
    loop {
        let read = match reader.read(&mut chunk) {
            Ok(0) => return Ok(body),
            Ok(read) => read,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        body.extend_from_slice(&chunk[..read]);
        received(Received {
            bytes: body.len() as u64,
            total,
        });
    }
}

/// The URL that `url` redirects to, or `url` itself when it does not.
///
/// # Errors
///
/// When the request fails.
pub(crate) fn redirect_target(url: &str) -> io::Result<String> {
    let agent = agent();
    let response = retried(url, || agent.head(url).call())?;
    Ok(response.get_uri().to_string())
}

/// `bytes`' SHA-256, as lowercase hex.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::new(), |mut hex, b| {
            let _infallible = write!(hex, "{b:02x}");
            hex
        })
}

// HTTPS only, redirects included, verified against the system's certificate
// store, so a proxy that the machine trusts is trusted here too. Each wait on
// the network is bounded, so a stalled download fails and no size of download
// is cut short.
fn agent() -> Agent {
    let tls = TlsConfig::builder()
        .provider(TlsProvider::Rustls)
        .unversioned_rustls_crypto_provider(Arc::new(rustls::crypto::aws_lc_rs::default_provider()))
        .root_certs(RootCerts::PlatformVerifier)
        .build();
    Agent::config_builder()
        .tls_config(tls)
        .https_only(true)
        .timeout_resolve(Some(STALL))
        .timeout_connect(Some(STALL))
        .timeout_per_read(Some(STALL))
        .timeout_per_write(Some(STALL))
        .build()
        .new_agent()
}

// Run `request`, trying again after a pause when it fails for a reason that
// may pass.
fn retried<T>(url: &str, mut request: impl FnMut() -> Result<T, ureq::Error>) -> io::Result<T> {
    let mut attempt = 1;
    loop {
        match request() {
            Err(e) if attempt < ATTEMPTS && passing(&e) => {
                thread::sleep(Duration::from_secs(u64::from(attempt)));
                attempt += 1;
            }
            done => return done.map_err(|e| io::Error::other(format!("{url}: {e}"))),
        }
    }
}

// Whether a failure may not happen again: a dropped connection, a timeout, or
// a server that is busy or failing.
fn passing(e: &ureq::Error) -> bool {
    match e {
        ureq::Error::StatusCode(code) => matches!(code, 408 | 429 | 500..=599),
        ureq::Error::Io(_) | ureq::Error::Timeout(_) | ureq::Error::ConnectionFailed => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digests_are_lowercase_hex() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn a_body_is_read_whole_with_its_progress() {
        let bytes = vec![7_u8; CHUNK * 2 + 5];
        let mut seen = Vec::new();
        let body = read_reporting(&mut bytes.as_slice(), Some(bytes.len() as u64), &mut |r| {
            seen.push(r);
        })
        .unwrap();
        assert_eq!(body, bytes);
        let counts: Vec<u64> = seen.iter().map(|r| r.bytes).collect();
        assert_eq!(counts.last(), Some(&(bytes.len() as u64)));
        assert!(counts.windows(2).all(|w| w[0] < w[1]), "{counts:?}");
        assert!(seen.iter().all(|r| r.total == Some(bytes.len() as u64)));
    }

    #[test]
    fn only_failures_that_may_pass_are_tried_again() {
        assert!(passing(&ureq::Error::StatusCode(503)));
        assert!(passing(&ureq::Error::StatusCode(429)));
        assert!(passing(&ureq::Error::ConnectionFailed));
        assert!(passing(&ureq::Error::Io(io::Error::from(
            io::ErrorKind::ConnectionReset
        ))));
        assert!(!passing(&ureq::Error::StatusCode(404)));
        assert!(!passing(&ureq::Error::HostNotFound));
    }

    #[test]
    fn a_failure_that_stands_is_not_retried() {
        let mut calls = 0;
        let failed = retried("https://example.invalid/a", || {
            calls += 1;
            Err::<(), _>(ureq::Error::StatusCode(404))
        })
        .unwrap_err();
        assert_eq!(calls, 1);
        assert!(
            failed
                .to_string()
                .starts_with("https://example.invalid/a: "),
            "{failed}"
        );
    }

    #[test]
    fn a_passing_failure_is_tried_again_until_it_succeeds() {
        let mut calls = 0;
        let done = retried("https://example.invalid/a", || {
            calls += 1;
            if calls == 1 {
                Err(ureq::Error::StatusCode(503))
            } else {
                Ok(calls)
            }
        })
        .unwrap();
        assert_eq!(done, 2);
    }
}
