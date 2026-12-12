//! Opening the server's page in the person's browser.
//!
//! The page's address carries the token, and a command line is readable by
//! every user of this machine, so the browser is handed a page in the per-user
//! folder, readable by this user alone, that moves on to the address.

use std::io;
use std::path::Path;
use std::process::{Command, Stdio};

// The page the browser is handed, in the tool's per-user folder.
const FILE: &str = "open.html";

/// Open `url` in the default browser, without waiting for the opener, which
/// may stay with the browser it starts.
///
/// # Errors
///
/// When the page cannot be written or no opener could be started.
pub(super) fn open(url: &str) -> io::Result<()> {
    let page = crate::per_user::file(FILE)?;
    crate::per_user::write_private(&page, redirect(url).as_bytes())?;
    let mut opener = opener(&page)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    std::thread::Builder::new()
        .name("browser-opener".to_string())
        .spawn(move || match opener.wait() {
            Ok(status) if !status.success() => {
                eprintln!("The browser did not open ({status}); open the address above");
            }
            Ok(_) => {}
            Err(e) => tracing::debug!("the browser's opener: {e}"),
        })?;
    Ok(())
}

// A page that moves straight on to `url`.
fn redirect(url: &str) -> String {
    let url = url.replace('&', "&amp;").replace('"', "&quot;");
    format!(
        "<!DOCTYPE html>\n<meta charset=\"utf-8\">\n\
         <meta http-equiv=\"refresh\" content=\"0;url={url}\">\n\
         <title>Concinnity</title>\n<a href=\"{url}\">Open Concinnity</a>\n"
    )
}

#[cfg(target_os = "macos")]
fn opener(page: &Path) -> Command {
    let mut command = Command::new("open");
    command.arg(page);
    command
}

#[cfg(windows)]
fn opener(page: &Path) -> Command {
    let mut command = Command::new("rundll32");
    command.arg("url.dll,FileProtocolHandler").arg(page);
    command
}

#[cfg(all(unix, not(target_os = "macos")))]
fn opener(page: &Path) -> Command {
    let mut command = Command::new("xdg-open");
    command.arg(page);
    command
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_page_moves_on_to_the_address_with_its_fragment() {
        let page = redirect("http://127.0.0.1:8777/#t=ab12");
        assert!(
            page.contains(r#"content="0;url=http://127.0.0.1:8777/#t=ab12""#),
            "{page}"
        );
        assert!(redirect("http://x/?a=\"&b").contains("?a=&quot;&amp;b"));
    }
}
