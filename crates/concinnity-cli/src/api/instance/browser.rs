//! Opening the server's page in the person's browser.
//!
//! A command line is readable by every user of this machine, so the browser is
//! handed a page in the per-user folder, readable by this user alone, that
//! moves on to the server's page. That address carries a one-time code the
//! page swaps for its token, and the redirect page goes with the swap or once
//! the code expires, so one left behind opens nothing. Each opening has its
//! own code, so a later one leaves an earlier browser's code to swap.

use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::api::router;
use crate::api::router::token::Token;

/// The page the browser is handed, in the tool's per-user folder.
pub(super) const FILE: &str = "open.html";

// How long the browser has to reach the page with its code.
const CODE_LIFETIME: Duration = Duration::from_secs(60);

// The most codes waiting to be swapped; a newer one drops the oldest.
const MAX_CODES: usize = 8;

// The codes not yet swapped or expired, oldest first. The redirect page, while
// it is there, holds the newest.
type Codes = Mutex<Vec<Token>>;

/// The server's page, and the codes it was opened with.
pub(super) struct Page {
    // The page's address, without a fragment.
    origin: String,
    // The page that moves the browser on to the page with its code.
    redirect: PathBuf,
    codes: Arc<Codes>,
}

impl Page {
    /// The page at `origin`, handed to the browser through `redirect`.
    pub(super) fn new(origin: String, redirect: PathBuf) -> Self {
        Self {
            origin,
            redirect,
            codes: Arc::default(),
        }
    }

    // Write the redirect page to the page with a new code and return the
    // code. The code, and the redirect page while it holds it, go after
    // `lifetime`, on the thread returned, unless the page swaps the code first.
    fn issue(&self, lifetime: Duration) -> io::Result<(Token, JoinHandle<()>)> {
        let code = Token::generate()?;
        let url = format!("{}#c={}", self.origin, code.as_str());
        {
            // Held across both, so an earlier code's expiry cannot remove the
            // new redirect page before the new code is in place.
            let mut codes = lock(&self.codes);
            crate::per_user::write_private(&self.redirect, redirect(&url).as_bytes())?;
            if codes.len() == MAX_CODES {
                codes.remove(0);
            }
            codes.push(code.clone());
        }
        let (codes, path, issued) = (Arc::clone(&self.codes), self.redirect.clone(), code.clone());
        let expiry = std::thread::Builder::new()
            .name("page-code".to_string())
            .spawn(move || {
                std::thread::sleep(lifetime);
                spend(&codes, &path, |current| *current == issued);
            });
        match expiry {
            Ok(expiry) => Ok((code, expiry)),
            // A code nothing would expire is not left to be swapped.
            Err(e) => {
                spend(&self.codes, &self.redirect, |current| *current == code);
                Err(e)
            }
        }
    }
}

impl router::Page for Page {
    fn show(&self) -> io::Result<()> {
        // The thread expires the code by itself.
        drop(self.issue(CODE_LIFETIME)?.1);
        open(&self.redirect)
    }

    fn claim(&self, code: &str) -> bool {
        spend(&self.codes, &self.redirect, |current| current.matches(code))
    }
}

// Forget the code `is` says is the one meant, and remove the redirect page at
// `path` when it holds that code. Returns whether there was one.
fn spend(codes: &Codes, path: &Path, is: impl Fn(&Token) -> bool) -> bool {
    let mut codes = lock(codes);
    let Some(at) = codes.iter().position(is) else {
        return false;
    };
    codes.remove(at);
    if at == codes.len()
        && let Err(e) = std::fs::remove_file(path)
    {
        tracing::debug!("the browser's redirect page: {e}");
    }
    true
}

fn lock(codes: &Codes) -> MutexGuard<'_, Vec<Token>> {
    codes.lock().unwrap_or_else(PoisonError::into_inner)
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
    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::router::Page as _;

    const LONG: Duration = Duration::from_secs(3600);

    fn page(dir: &TempTree) -> Page {
        Page::new("http://127.0.0.1:8777/".to_string(), dir.join(FILE))
    }

    // A new code, with its expiry left to run.
    fn issued(page: &Page) -> String {
        page.issue(LONG).unwrap().0.as_str().to_string()
    }

    #[test]
    fn the_code_is_swapped_once_and_takes_the_redirect_page_with_it() {
        let dir = TempTree::new();
        let page = page(&dir);
        assert!(!page.claim("anything"), "nothing was issued yet");
        let code = issued(&page);
        let redirect = std::fs::read_to_string(dir.join(FILE)).unwrap();
        assert!(redirect.contains(&format!("#c={code}")), "{redirect}");
        assert!(!page.claim("nope"));
        assert!(dir.join(FILE).exists());
        assert!(page.claim(&code));
        assert!(!dir.join(FILE).exists());
        assert!(!page.claim(&code));
    }

    // A later opening leaves an earlier browser's code to swap, and the
    // redirect page goes with the code it holds.
    #[test]
    fn each_opening_keeps_its_own_code() {
        let dir = TempTree::new();
        let page = page(&dir);
        let first = issued(&page);
        let second = issued(&page);
        assert!(page.claim(&first));
        assert!(dir.join(FILE).exists(), "it holds the second code");
        assert!(page.claim(&second));
        assert!(!dir.join(FILE).exists());
    }

    #[test]
    fn only_the_newest_codes_are_kept() {
        let dir = TempTree::new();
        let page = page(&dir);
        let oldest = issued(&page);
        let rest: Vec<String> = (1..=MAX_CODES).map(|_| issued(&page)).collect();
        assert!(!page.claim(&oldest));
        assert!(rest.iter().all(|code| page.claim(code)));
    }

    #[test]
    fn an_unswapped_code_expires_with_its_redirect_page() {
        let dir = TempTree::new();
        let page = page(&dir);
        let (code, expiry) = page.issue(Duration::ZERO).unwrap();
        expiry.join().unwrap();
        assert!(!dir.join(FILE).exists());
        assert!(!page.claim(code.as_str()));
    }

    // An earlier code's expiry leaves a later one and its page alone.
    #[test]
    fn an_old_codes_expiry_leaves_the_new_one() {
        let dir = TempTree::new();
        let page = page(&dir);
        let (_, old) = page.issue(Duration::from_millis(50)).unwrap();
        let code = issued(&page);
        old.join().unwrap();
        assert!(dir.join(FILE).exists());
        assert!(page.claim(&code));
    }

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
