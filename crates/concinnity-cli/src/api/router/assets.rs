//! The UI's own files, built into the binary gzipped, and served to any page
//! that names this server as its host: the page needs no token to load, only to
//! call.
//!
//! Vite's hashed files under `/assets/` never change under their names, so a
//! browser keeps them; anything else is checked again on each load. A path the
//! files do not hold and that names no file is one of the page's own routes,
//! and is answered with the page.

use std::borrow::Cow;
use std::io::{self, Read, Write};
use std::path::Path;

use flate2::read::GzDecoder;

use crate::http::{Head, content_type, path_of, write_head, write_text};

/// One file: the path it is served at, and its bytes gzipped.
pub(super) type File = (&'static str, &'static [u8]);

/// The files `build.rs` gathered: the built UI, or a placeholder page when the
/// checkout has none.
pub(super) static FILES: &[File] = include!(concat!(env!("OUT_DIR"), "/ui_files.rs"));

const INDEX: &str = "/index.html";

/// Where the page keeps its address for each application.
const APP_ROUTE: &str = "/app/";

/// Answer a request for one of `files`.
pub(super) fn respond<W: Write>(files: &[File], head: &Head, output: &mut W) -> io::Result<()> {
    let with_body = match head.method.as_str() {
        "GET" => true,
        "HEAD" => false,
        _ => return write_text(output, 405, "Allow: GET, HEAD\r\n", "the page takes a GET"),
    };
    let Some((name, gzipped)) = find(files, path_of(&head.target)) else {
        return write_text(output, 404, "", "no such file");
    };
    let gzip = head.header("accept-encoding").is_some_and(accepts_gzip);
    let body = if gzip {
        Cow::Borrowed(*gzipped)
    } else {
        let mut plain = Vec::new();
        GzDecoder::new(*gzipped).read_to_end(&mut plain)?;
        Cow::Owned(plain)
    };
    let cache = if name.starts_with("/assets/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    let fields = format!(
        "Content-Type: {}\r\nCache-Control: {cache}\r\nVary: Accept-Encoding\r\n{}",
        content_type(Path::new(name)),
        if gzip {
            "Content-Encoding: gzip\r\n"
        } else {
            ""
        }
    );
    write_head(output, 200, &fields, body.len())?;
    if with_body {
        output.write_all(&body)?;
    }
    output.flush()
}

// The file `path` names: `/` is the page, and so is a route that names no file.
// An application's route ends in the name of the file that declares it, so
// every path under `APP_ROUTE` is the page.
fn find<'a>(files: &'a [File], path: &str) -> Option<&'a File> {
    let path = if path == "/" { INDEX } else { path };
    let named = |name: &str| files.iter().find(|(file, _)| *file == name);
    named(path).or_else(|| {
        let last = path.rsplit('/').next().unwrap_or_default();
        if last.contains('.') && !path.starts_with(APP_ROUTE) {
            None
        } else {
            named(INDEX)
        }
    })
}

fn accepts_gzip(value: &str) -> bool {
    value.split(',').any(|coding| {
        let mut parts = coding.split(';');
        let name = parts.next().unwrap_or_default().trim();
        let refused = parts.any(|param| {
            let (key, weight) = param.split_once('=').unwrap_or((param, ""));
            key.trim().eq_ignore_ascii_case("q")
                && weight
                    .trim()
                    .parse::<f32>()
                    .is_ok_and(|weight| weight <= 0.0)
        });
        name.eq_ignore_ascii_case("gzip") && !refused
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use flate2::Compression;
    use flate2::write::GzEncoder;

    use super::*;
    use crate::http::read_head;

    fn gzip(bytes: &[u8]) -> &'static [u8] {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(bytes).unwrap();
        encoder.finish().unwrap().leak()
    }

    fn files() -> Vec<File> {
        vec![
            (INDEX, gzip(b"<p>page</p>")),
            ("/assets/index-abc.js", gzip(b"run()")),
            ("/favicon.svg", gzip(b"<svg/>")),
        ]
    }

    fn answer(request: &str) -> String {
        let mut input = Cursor::new(request.to_string());
        let head = read_head(&mut input).unwrap().unwrap();
        let mut output = Vec::new();
        respond(&files(), &head, &mut output).unwrap();
        String::from_utf8_lossy(&output).into_owned()
    }

    #[test]
    fn the_page_is_served_at_the_root_and_checked_again_on_each_load() {
        let response = answer("GET / HTTP/1.1\r\n\r\n");
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
        assert!(response.contains("Content-Type: text/html; charset=utf-8\r\n"));
        assert!(response.contains("Cache-Control: no-cache\r\n"));
        assert!(response.ends_with("\r\n\r\n<p>page</p>"), "{response}");
    }

    #[test]
    fn a_hashed_asset_is_kept_and_sent_gzipped_to_a_browser_that_takes_it() {
        let response = answer(
            "GET /assets/index-abc.js HTTP/1.1\r\nAccept-Encoding: gzip, deflate, br\r\n\r\n",
        );
        assert!(
            response.contains("Content-Type: text/javascript"),
            "{response}"
        );
        assert!(response.contains("immutable\r\n"), "{response}");
        assert!(
            response.contains("Content-Encoding: gzip\r\n"),
            "{response}"
        );
        assert!(!response.ends_with("run()"), "{response}");
    }

    #[test]
    fn a_route_is_the_page_and_a_missing_file_is_not_found() {
        for target in ["/sessions/3?x=1", "/app/3f9a/arena.jsonl"] {
            let response = answer(&format!("GET {target} HTTP/1.1\r\n\r\n"));
            assert!(response.ends_with("<p>page</p>"), "{target}: {response}");
        }
        for target in ["/assets/gone.js", "/robots.txt"] {
            let response = answer(&format!("GET {target} HTTP/1.1\r\n\r\n"));
            assert!(
                response.starts_with("HTTP/1.1 404 "),
                "{target}: {response}"
            );
        }
    }

    #[test]
    fn a_head_request_has_no_body_and_a_post_is_refused() {
        let response = answer("HEAD /favicon.svg HTTP/1.1\r\n\r\n");
        assert!(response.contains("Content-Length: 6\r\n"), "{response}");
        assert!(response.ends_with("\r\n\r\n"), "{response}");
        let refused = answer("POST / HTTP/1.1\r\n\r\n");
        assert!(refused.starts_with("HTTP/1.1 405 "), "{refused}");
    }

    #[test]
    fn gzip_is_sent_only_where_it_is_taken() {
        for value in ["gzip", "br, GZIP", "gzip;q=1.0", "deflate, gzip ; q=0.5"] {
            assert!(accepts_gzip(value), "{value}");
        }
        for value in [
            "",
            "br",
            "gzip;q=0",
            "gzip; q=0.0",
            "gzip;Q=0.000",
            "x-gzip",
        ] {
            assert!(!accepts_gzip(value), "{value}");
        }
    }

    #[test]
    fn the_built_in_files_hold_a_page() {
        let (_, page) = find(FILES, "/").expect("a page");
        let mut text = String::new();
        GzDecoder::new(*page).read_to_string(&mut text).unwrap();
        assert!(text.contains("<html"), "{text}");
    }
}
