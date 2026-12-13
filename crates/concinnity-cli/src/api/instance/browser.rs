//! Opening the server's page in the person's browser.
//!
//! A command line is readable by every user of this machine, so the browser is
//! handed a page in the per-user folder, readable by this user alone, that
//! moves on to the server's page. That address carries a one-time code the
//! page swaps for its token, and the redirect page goes with the swap or once
//! the code expires, so one left behind opens nothing. Each opening has its
//! own code and redirect page, so a later one leaves an earlier browser's code
//! to swap.

use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::api::router;
use crate::api::router::token::Token;

// How long the browser has to reach the page with its code.
const CODE_LIFETIME: Duration = Duration::from_secs(60);

// The most codes waiting to be swapped; a newer one drops the oldest.
const MAX_CODES: usize = 8;

// A code waiting to be swapped, and the redirect page that holds it.
struct Code {
    token: Token,
    redirect: PathBuf,
}

#[derive(Default)]
struct Pending {
    // Oldest first.
    codes: Vec<Code>,
    // How many codes were issued, which numbers each one's redirect page.
    issued: u64,
}

// The redirect page that holds a code just issued, and the thread that
// expires the code.
struct Issued {
    redirect: PathBuf,
    expiry: JoinHandle<()>,
}

/// The server's page, and the codes it was opened with.
pub(super) struct Page {
    // The page's address, without a fragment.
    origin: String,
    // The folder the redirect pages go in, each named from `stem`.
    dir: PathBuf,
    stem: String,
    pending: Arc<Mutex<Pending>>,
}

impl Page {
    /// The page at `origin`, handed to the browser through redirect pages in
    /// `dir` whose names start with `stem`.
    pub(super) fn new(origin: String, dir: PathBuf, stem: String) -> Self {
        Self {
            origin,
            dir,
            stem,
            pending: Arc::default(),
        }
    }

    // Write a redirect page of its own to the page with `token`, a new code.
    // The code and its redirect page go after `lifetime`, on the thread
    // returned, unless the page swaps the code first.
    fn issue(&self, token: Token, lifetime: Duration) -> io::Result<Issued> {
        let url = format!("{}#c={}", self.origin, token.as_str());
        let redirect = {
            let mut pending = lock(&self.pending);
            let number = pending.issued + 1;
            let redirect = self.dir.join(format!("{}-{number}.html", self.stem));
            crate::per_user::write_private(&redirect, page_to(&url).as_bytes())?;
            pending.issued = number;
            if pending.codes.len() == MAX_CODES {
                remove(&pending.codes.remove(0));
            }
            pending.codes.push(Code {
                token,
                redirect: redirect.clone(),
            });
            redirect
        };
        // Each code has a redirect page of its own, which names it here.
        let (pending, expiring) = (Arc::clone(&self.pending), redirect.clone());
        let expiry = std::thread::Builder::new()
            .name("page-code".to_string())
            .spawn(move || {
                std::thread::sleep(lifetime);
                spend(&pending, |code| code.redirect == expiring);
            });
        match expiry {
            Ok(expiry) => Ok(Issued { redirect, expiry }),
            // A code nothing would expire is not left to be swapped.
            Err(e) => {
                spend(&self.pending, |code| code.redirect == redirect);
                Err(e)
            }
        }
    }
}

impl router::Page for Page {
    fn show(&self) -> io::Result<()> {
        let issued = self.issue(Token::generate()?, CODE_LIFETIME)?;
        // The thread expires the code by itself.
        drop(issued.expiry);
        open(&issued.redirect)
    }

    fn claim(&self, code: &str) -> bool {
        spend(&self.pending, |pending| pending.token.matches(code))
    }
}

// Forget the code `is` says is the one meant, with its redirect page. Returns
// whether there was one.
fn spend(pending: &Mutex<Pending>, is: impl Fn(&Code) -> bool) -> bool {
    let mut pending = lock(pending);
    let Some(at) = pending.codes.iter().position(is) else {
        return false;
    };
    remove(&pending.codes.remove(at));
    true
}

fn remove(code: &Code) {
    if let Err(e) = std::fs::remove_file(&code.redirect) {
        tracing::debug!("the browser's redirect page: {e}");
    }
}

fn lock(pending: &Mutex<Pending>) -> MutexGuard<'_, Pending> {
    pending.lock().unwrap_or_else(PoisonError::into_inner)
}

// Open the page at `redirect` in the default browser, without waiting for the
// opener, which may stay with the browser it starts.
fn open(redirect: &Path) -> io::Result<()> {
    let mut opener = opener(redirect)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    std::thread::Builder::new()
        .name("browser-opener".to_string())
        .spawn(move || match opener.wait() {
            Ok(status) if !status.success() => {
                eprintln!("The browser did not open ({status})");
            }
            Ok(_) => {}
            Err(e) => tracing::debug!("the browser's opener: {e}"),
        })?;
    Ok(())
}

// A page that moves straight on to `url`.
fn page_to(url: &str) -> String {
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
    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::router::Page as _;

    const LONG: Duration = Duration::from_secs(3600);

    fn page(dir: &TempTree) -> Page {
        let origin = "http://127.0.0.1:8777/".to_string();
        Page::new(origin, dir.path().to_path_buf(), "open".to_string())
    }

    // A new code and its redirect page, with its expiry left to run.
    fn issued(page: &Page) -> (String, PathBuf) {
        let (code, issued) = issue(page, LONG);
        (code, issued.redirect)
    }

    fn issue(page: &Page, lifetime: Duration) -> (String, Issued) {
        let token = Token::generate().unwrap();
        let code = token.as_str().to_string();
        (code, page.issue(token, lifetime).unwrap())
    }

    #[test]
    fn the_code_is_swapped_once_and_takes_its_redirect_page_with_it() {
        let dir = TempTree::new();
        let page = page(&dir);
        assert!(!page.claim("anything"), "nothing was issued yet");
        let (code, redirect) = issued(&page);
        let written = std::fs::read_to_string(&redirect).unwrap();
        assert!(written.contains(&format!("#c={code}")), "{written}");
        assert!(!page.claim("nope"));
        assert!(redirect.exists());
        assert!(page.claim(&code));
        assert!(!redirect.exists());
        assert!(!page.claim(&code));
    }

    // A later opening writes a page of its own, so an earlier browser still
    // reads its own code.
    #[test]
    fn each_opening_has_its_own_code_and_redirect_page() {
        let dir = TempTree::new();
        let page = page(&dir);
        let (first, first_page) = issued(&page);
        let (second, second_page) = issued(&page);
        assert_ne!(first_page, second_page);
        let written = std::fs::read_to_string(&first_page).unwrap();
        assert!(written.contains(&format!("#c={first}")), "{written}");
        assert!(page.claim(&first));
        assert!(!first_page.exists());
        assert!(second_page.exists());
        assert!(page.claim(&second));
        assert!(!second_page.exists());
    }

    #[test]
    fn only_the_newest_codes_are_kept() {
        let dir = TempTree::new();
        let page = page(&dir);
        let (oldest, oldest_page) = issued(&page);
        let rest: Vec<(String, PathBuf)> = (1..=MAX_CODES).map(|_| issued(&page)).collect();
        assert!(!page.claim(&oldest));
        assert!(!oldest_page.exists(), "dropped with its code");
        assert!(rest.iter().all(|(code, _)| page.claim(code)));
    }

    #[test]
    fn an_unswapped_code_expires_with_its_redirect_page() {
        let dir = TempTree::new();
        let page = page(&dir);
        let (code, issued) = issue(&page, Duration::ZERO);
        issued.expiry.join().unwrap();
        assert!(!issued.redirect.exists());
        assert!(!page.claim(&code));
    }

    // An earlier code's expiry leaves a later one and its page alone.
    #[test]
    fn an_old_codes_expiry_leaves_the_new_one() {
        let dir = TempTree::new();
        let page = page(&dir);
        let (_, old) = issue(&page, Duration::from_millis(50));
        let (code, redirect) = issued(&page);
        old.expiry.join().unwrap();
        assert!(redirect.exists());
        assert!(page.claim(&code));
    }

    #[test]
    fn the_page_moves_on_to_the_address_with_its_fragment() {
        let page = page_to("http://127.0.0.1:8777/#t=ab12");
        assert!(
            page.contains(r#"content="0;url=http://127.0.0.1:8777/#t=ab12""#),
            "{page}"
        );
        assert!(page_to("http://x/?a=\"&b").contains("?a=&quot;&amp;b"));
    }
}
