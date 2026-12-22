//! What the tests that talk to a running `cn serve` share.

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

// How long a server may take to answer, so one that hangs fails its test.
const ANSWER: Duration = Duration::from_mins(1);

/// Every per-user folder a platform names, with `home` the home directory.
pub(crate) fn homed(home: &Path) -> [(&'static str, PathBuf); 4] {
    ["HOME", "XDG_DATA_HOME", "USERPROFILE", "LOCALAPPDATA"].map(|key| (key, home.to_path_buf()))
}

/// The address and the page's token in the `lines` a server prints as it
/// starts.
///
/// # Errors
///
/// When it ends without printing its page, or prints one without a token.
pub(crate) fn served(
    lines: impl IntoIterator<Item = String>,
) -> Result<(String, String), &'static str> {
    let page = lines
        .into_iter()
        .find_map(|line| {
            let page = line.split_once("http://")?.1.split_whitespace().next()?;
            Some(page.to_string())
        })
        .ok_or("the server ended without printing its page")?;
    let (address, token) = page
        .split_once("/#t=")
        .ok_or("the page does not carry its token")?;
    Ok((address.to_string(), token.to_string()))
}

/// Post `body` to `path` at `address` with the extra header `fields`, and
/// return the response, head and all.
pub(crate) fn post(address: &str, path: &str, fields: &str, body: &str) -> io::Result<String> {
    let mut stream = TcpStream::connect(address)?;
    stream.set_read_timeout(Some(ANSWER))?;
    write!(
        stream,
        "POST {path} HTTP/1.1\r\nHost: {address}\r\n{fields}Content-Length: {}\r\n\r\n{body}",
        body.len()
    )?;
    let mut response = String::new();
    stream.read_to_string(&mut response)?;
    Ok(response)
}
