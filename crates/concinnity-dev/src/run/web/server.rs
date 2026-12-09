//! The static server a web run plays in a browser from. Every response carries
//! the cross-origin isolation headers a threaded web build needs, and asks the
//! browser to check back before reusing what it fetched, so a fresh export shows
//! on a reload. A request must name this machine as its host, so a page from
//! elsewhere cannot reach the folder through a name that resolves here.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use concinnity_engine::shutdown::ShutdownToken;

use crate::http::{HeadError, is_local_host, path_of, read_head};

// The port to serve on, unless something else is on it.
const PORT: u16 = 8000;

// How often the serving thread looks for a shutdown.
const SHUTDOWN_POLL: Duration = Duration::from_millis(100);

// A client that opens a connection and stalls lets go of its thread after this.
const CONNECTION_TIMEOUT: Duration = Duration::from_secs(10);

// Sent with every response: cross-origin isolation for a threaded build, and a
// check with the server before a cached file is reused.
const HEADERS: &str = "Cross-Origin-Opener-Policy: same-origin\r\n\
     Cross-Origin-Embedder-Policy: require-corp\r\n\
     Cache-Control: no-cache\r\n\
     Connection: close\r\n";

/// Serve `dir` at `http://127.0.0.1:8000/`, or on a free port when that one is
/// taken, until `shutdown` is canceled.
///
/// # Errors
///
/// Returns an error if `dir` is not a directory or no port can be bound.
pub(super) fn serve(dir: &Path, shutdown: &ShutdownToken) -> io::Result<()> {
    let root = dir
        .canonicalize()
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", dir.display())))?;
    if !root.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotADirectory,
            format!("{} is not a folder", dir.display()),
        ));
    }
    let listener =
        TcpListener::bind(("127.0.0.1", PORT)).or_else(|_| TcpListener::bind(("127.0.0.1", 0)))?;
    println!(
        "Serving {} at http://127.0.0.1:{}/ (Ctrl+C stops it)",
        root.display(),
        listener.local_addr()?.port()
    );
    std::thread::Builder::new()
        .name("cn-web".into())
        .spawn(move || accept(&root, &listener))?;
    while !shutdown.is_canceled() {
        std::thread::sleep(SHUTDOWN_POLL);
    }
    Ok(())
}

fn accept(root: &Path, listener: &TcpListener) {
    for stream in listener.incoming() {
        let stream = match stream {
            Ok(stream) => stream,
            Err(e) => {
                tracing::debug!("web run: a connection failed: {e}");
                continue;
            }
        };
        let root = root.to_path_buf();
        let spawned = std::thread::Builder::new()
            .name("cn-web-reply".into())
            .spawn(move || {
                if let Err(e) = answer(&root, stream) {
                    tracing::debug!("web run: a response failed: {e}");
                }
            });
        if let Err(e) = spawned {
            tracing::warn!("web run: could not answer a connection: {e}");
        }
    }
}

fn answer(root: &Path, stream: TcpStream) -> io::Result<()> {
    stream.set_read_timeout(Some(CONNECTION_TIMEOUT))?;
    stream.set_write_timeout(Some(CONNECTION_TIMEOUT))?;
    let mut input = BufReader::new(stream.try_clone()?);
    let mut output = io::BufWriter::new(stream);
    respond(root, &mut input, &mut output)?;
    output.flush()
}

// Answer one request read from `input` with the file under `root` it names.
fn respond<R: BufRead, W: Write>(root: &Path, input: &mut R, output: &mut W) -> io::Result<()> {
    let head = match read_head(input) {
        Ok(Some(head)) => head,
        Ok(None) => return Ok(()),
        Err(HeadError::Malformed) => return refuse(output, 400, "Bad Request", ""),
        Err(HeadError::TooLarge) => {
            return refuse(output, 431, "Request Header Fields Too Large", "");
        }
    };
    if !head.header("host").is_some_and(is_local_host) {
        return refuse(output, 403, "Forbidden", "");
    }
    let with_body = match head.method.as_str() {
        "GET" => true,
        "HEAD" => false,
        _ => return refuse(output, 405, "Method Not Allowed", "Allow: GET, HEAD\r\n"),
    };
    let Some(path) = resolve(root, path_of(&head.target)) else {
        return refuse(output, 404, "Not Found", "");
    };
    let Ok(mut file) = File::open(&path) else {
        return refuse(output, 404, "Not Found", "");
    };
    let length = file.metadata()?.len();
    write!(
        output,
        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {length}\r\n{HEADERS}\r\n",
        content_type(&path)
    )?;
    if with_body {
        io::copy(&mut file, output)?;
    }
    Ok(())
}

// A response with no body, carrying the header `fields` (each line ended)
// beside the usual ones.
fn refuse<W: Write>(output: &mut W, code: u16, reason: &str, fields: &str) -> io::Result<()> {
    write!(
        output,
        "HTTP/1.1 {code} {reason}\r\n{fields}Content-Length: 0\r\n{HEADERS}\r\n"
    )
}

// The file under `root` (a canonical path) a request path names: its segments
// percent-decoded, a folder standing for its `index.html`. `None` for a path
// that would leave `root`, through `..` or a link, or names nothing there.
fn resolve(root: &Path, path: &str) -> Option<PathBuf> {
    let relative = PathBuf::from(percent_decode(path.trim_start_matches('/'))?);
    if relative
        .components()
        .any(|part| !matches!(part, Component::Normal(_)))
    {
        return None;
    }
    let mut file = root.join(relative);
    if file.is_dir() {
        file.push("index.html");
    }
    let file = file.canonicalize().ok()?;
    (file.is_file() && file.starts_with(root)).then_some(file)
}

// `text` with each `%XX` replaced by its byte, or `None` when an escape is
// broken or the result is not UTF-8.
fn percent_decode(text: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(text.len());
    let mut rest = text.as_bytes();
    while let Some((&byte, tail)) = rest.split_first() {
        if byte == b'%' {
            let hex = std::str::from_utf8(tail.get(..2)?).ok()?;
            bytes.push(u8::from_str_radix(hex, 16).ok()?);
            rest = &tail[2..];
        } else {
            bytes.push(byte);
            rest = tail;
        }
    }
    String::from_utf8(bytes).ok()
}

// The media type a browser needs for a file, by its extension. A module must be
// `application/wasm` for the browser to compile it as it downloads.
fn content_type(path: &Path) -> &'static str {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match extension.as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "wasm" => "application/wasm",
        "json" => "application/json",
        "css" => "text/css; charset=utf-8",
        "png" => "image/png",
        "svg" => "image/svg+xml",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    // A served folder, canonical as `serve` hands it over.
    fn site() -> (concinnity_testing::TempTree, PathBuf) {
        let tree = concinnity_testing::TempTree::new();
        tree.write("index.html", b"<p>page</p>");
        tree.write("player.js", b"run()");
        tree.write("data/0", b"blob");
        tree.write("my game/a b.txt", b"spaced");
        let root = tree.path().canonicalize().unwrap();
        (tree, root)
    }

    // Answer `request`, a request line whose head names this machine.
    fn get(root: &Path, request: &str) -> String {
        let request = request.replacen("\r\n", "\r\nHost: 127.0.0.1:8000\r\n", 1);
        answer_raw(root, &request)
    }

    fn answer_raw(root: &Path, request: &str) -> String {
        let mut output = Vec::new();
        respond(root, &mut Cursor::new(request.to_string()), &mut output).unwrap();
        String::from_utf8(output).unwrap()
    }

    #[test]
    fn a_file_is_served_with_its_type_and_the_isolation_headers() {
        let (_tree, root) = site();
        let response = get(&root, "GET /player.js HTTP/1.1\r\n\r\n");
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
        assert!(response.contains("Content-Type: text/javascript"));
        assert!(response.contains("Content-Length: 5\r\n"));
        assert!(response.contains("Cross-Origin-Opener-Policy: same-origin"));
        assert!(response.contains("Cross-Origin-Embedder-Policy: require-corp"));
        assert!(response.ends_with("\r\n\r\nrun()"));
    }

    #[test]
    fn a_folder_serves_its_index_and_a_head_request_has_no_body() {
        let (_tree, root) = site();
        let response = get(&root, "GET /?v=2 HTTP/1.1\r\n\r\n");
        assert!(response.ends_with("<p>page</p>"), "{response}");
        let response = get(&root, "HEAD /data/0 HTTP/1.1\r\n\r\n");
        assert!(response.contains("Content-Length: 4\r\n"));
        assert!(response.ends_with("\r\n\r\n"));
    }

    #[test]
    fn escapes_decode_and_paths_out_of_the_folder_are_not_found() {
        let (_tree, root) = site();
        let response = get(&root, "GET /my%20game/a%20b.txt HTTP/1.1\r\n\r\n");
        assert!(response.ends_with("spaced"), "{response}");
        for target in [
            "/../secret",
            "/data/../../x",
            "/missing.js",
            "/%zz",
            "/%2e%2e/x",
        ] {
            let response = get(&root, &format!("GET {target} HTTP/1.1\r\n\r\n"));
            assert!(response.starts_with("HTTP/1.1 404"), "{target}: {response}");
        }
    }

    #[test]
    fn other_methods_and_broken_requests_are_refused() {
        let (_tree, root) = site();
        let refused = get(&root, "POST / HTTP/1.1\r\n\r\n");
        assert!(refused.starts_with("HTTP/1.1 405"), "{refused}");
        assert!(refused.contains("Allow: GET, HEAD\r\n"));
        assert!(answer_raw(&root, "GET\r\n\r\n").starts_with("HTTP/1.1 400"));
        assert!(answer_raw(&root, "").is_empty());
    }

    // A host that is not this machine (a rebound name) or no host is refused.
    #[test]
    fn only_requests_for_this_machine_are_answered() {
        let (_tree, root) = site();
        for host in ["Host: example.com\r\n", "Host: evil.test:8000\r\n", ""] {
            let response = answer_raw(&root, &format!("GET / HTTP/1.1\r\n{host}\r\n"));
            assert!(response.starts_with("HTTP/1.1 403"), "{host}: {response}");
        }
        let local = answer_raw(&root, "GET / HTTP/1.1\r\nHost: localhost:8000\r\n\r\n");
        assert!(local.starts_with("HTTP/1.1 200"), "{local}");
    }

    // A link out of the folder is not followed.
    #[cfg(unix)]
    #[test]
    fn a_link_out_of_the_folder_is_not_found() {
        let (tree, root) = site();
        let outside = concinnity_testing::TempTree::new();
        outside.write("secret", b"no");
        std::os::unix::fs::symlink(outside.join("secret"), tree.join("link")).unwrap();
        let response = get(&root, "GET /link HTTP/1.1\r\n\r\n");
        assert!(response.starts_with("HTTP/1.1 404"), "{response}");
    }

    #[test]
    fn a_module_is_served_as_wasm() {
        assert_eq!(content_type(Path::new("a/b_bg.wasm")), "application/wasm");
        assert_eq!(
            content_type(Path::new("INDEX.HTML")),
            "text/html; charset=utf-8"
        );
        assert_eq!(
            content_type(Path::new("data/0")),
            "application/octet-stream"
        );
    }
}
