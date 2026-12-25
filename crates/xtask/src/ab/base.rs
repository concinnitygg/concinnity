// The files of the commit a comparison starts from, checked out beside the
// checkout's own: no branch moves, no worktree is registered, and git's index
// and the person's files are not touched. The folder is kept, so the next
// comparison with the same commit builds nothing.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::app::App;
use crate::cmd;
use crate::launch::removed;

// Where the versions of the third-party tools `cn vendor` fetches are.
const VENDOR_PINS: &str = "crates/concinnity-cli/src/vendor";

// The reference page of every flag, which the checks keep up to date, and the
// flags of `cn bench` a comparison runs it with.
const CLI_PAGE: &str = "docs/user/cli.md";
const FLAGS: [&str; 2] = ["--state-dir <", "--report <"];
// The flag that keeps a run's window in the background, which only a run in
// the foreground does without.
const BACKGROUND: &str = "--background";

/// A commit's files, and where they build to.
pub(super) struct Base {
    pub(super) commit: String,
    /// The folder that holds all of this, for a person to delete.
    pub(super) folder: PathBuf,
    pub(super) tree: PathBuf,
    pub(super) target: PathBuf,
    /// The app to run from the tree: its own copy, or the one there is.
    pub(super) app: App,
}

impl Base {
    /// Check out the commit `name` names, in the repository at `root`, under
    /// `folder`, to run `app` from, with its windows in the `background` or not.
    pub(super) fn check_out(
        root: &Path,
        folder: &Path,
        name: &str,
        app: &App,
        background: bool,
    ) -> io::Result<Self> {
        let commit = format!("{name}^{{commit}}");
        let commit = cmd::git(
            root,
            &["rev-parse", "--verify", "--end-of-options", &commit],
        )?;
        let mut base = Self {
            commit: commit.trim().to_string(),
            app: app.clone(),
            folder: folder.to_path_buf(),
            tree: folder.join("tree"),
            target: folder.join("target"),
        };
        base.check_flags(root, name, background)?;
        base.fill(root)?;
        base.app = app.in_tree(root, &base.tree);
        base.vendor(root, Self::fetch)?;
        Ok(base)
    }

    // Refuse a commit whose `cn` a comparison cannot run, before it is built.
    fn check_flags(&self, root: &Path, name: &str, background: bool) -> io::Result<()> {
        let page = cmd::git(root, &["show", &format!("{}:{CLI_PAGE}", self.commit)]);
        let page = page.unwrap_or_default();
        if !FLAGS.iter().all(|flag| page.contains(flag)) {
            return Err(io::Error::other(format!(
                "{name} is too old to compare with: its `cn bench` has no `--state-dir` and `--report`"
            )));
        }
        if background && !page.contains(BACKGROUND) {
            return Err(io::Error::other(format!(
                "{name} is from before `cn bench` took `{BACKGROUND}`: pass --foreground to \
                 compare with it"
            )));
        }
        Ok(())
    }

    // Make the tree hold the commit's files. The record of what it holds is
    // there only while that is so, and a tree without one is made afresh.
    fn fill(&self, root: &Path) -> io::Result<()> {
        let (record, index) = (self.folder.join("commit"), self.folder.join("index"));
        match fs::read_to_string(&record) {
            Ok(held) if self.tree.is_dir() => {
                if held == self.commit {
                    return Ok(());
                }
                fs::remove_file(&record)?;
            }
            _ => {
                removed(fs::remove_file(&record))?;
                removed(fs::remove_dir_all(&self.tree))?;
                removed(fs::remove_file(&index))?;
                removed(fs::remove_file(index.with_extension("lock")))?;
            }
        }
        fs::create_dir_all(&self.tree)?;
        // The index is this folder's own, so the person's stays as it is. Only
        // files that differ are written, so a build after it is incremental.
        cmd::printed(
            Command::new("git")
                .arg("--work-tree")
                .arg(&self.tree)
                .args(["read-tree", "--reset", "-u", &self.commit])
                .env("GIT_INDEX_FILE", &index)
                .current_dir(root),
        )?;
        fs::write(&record, &self.commit)
    }

    // Link the tree to the third-party tools it runs with: the checkout's, or
    // when the commit pins other versions, a folder for those pins alone, which
    // `fetch` fills. The newest version found is used, so no two mix.
    fn vendor(&self, root: &Path, fetch: impl Fn(&Self) -> io::Result<()>) -> io::Result<()> {
        let plain = ["diff", "--no-ext-diff", "--no-color"];
        let changes = cmd::git(
            root,
            &[&plain[..], &[&self.commit, "--", VENDOR_PINS]].concat(),
        )?;
        // A file whose time alone is new gets a heading with nothing under it.
        let same = changes.lines().all(|line| line.starts_with("diff --git "));
        let tools = if same {
            root.join("vendor")
        } else {
            // `cn` takes its tools from the folder it is run in, the app's.
            if !self.app.file.starts_with(&self.tree) {
                return Err(io::Error::other(format!(
                    "{} pins other third-party tools and does not have {}, so both sides \
                     would run it with the same ones",
                    self.commit,
                    self.app.file.display()
                )));
            }
            let pins = format!("{}:{VENDOR_PINS}", self.commit);
            let pins = cmd::git(root, &["rev-parse", &pins])?;
            let tools = self.folder.join(format!("vendor-{}", pins.trim()));
            fs::create_dir_all(&tools)?;
            tools
        };
        let vendor = self.tree.join("vendor");
        if vendor.is_symlink() {
            unlink(&vendor)?;
        }
        if tools.is_dir() {
            link(&tools, &vendor)?;
        }
        if same { Ok(()) } else { fetch(self) }
    }

    // Quick when the tools are there already.
    fn fetch(&self) -> io::Result<()> {
        println!("fetching the third-party tools {} pins", self.commit);
        let target = self.target.to_string_lossy();
        let args = ["run", "--locked", "--all-features", "--target-dir", &target];
        cmd::run(
            &self.tree,
            "cargo",
            &[&args[..], &["--", "vendor"]].concat(),
        )
    }
}

#[cfg(unix)]
fn link(to: &Path, at: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(to, at)
}

// A junction, which unlike a symlink takes no privilege to make.
#[cfg(windows)]
fn link(to: &Path, at: &Path) -> io::Result<()> {
    use std::os::windows::process::CommandExt;

    let made = format!("mklink /J \"{}\" \"{}\"", at.display(), to.display());
    cmd::printed(Command::new("cmd").arg("/C").raw_arg(made)).map(drop)
}

#[cfg(unix)]
fn unlink(at: &Path) -> io::Result<()> {
    fs::remove_file(at)
}

#[cfg(windows)]
fn unlink(at: &Path) -> io::Result<()> {
    fs::remove_dir(at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_testing::TempTree;

    fn git(repo: &Path, args: &[&str]) -> String {
        let who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"];
        cmd::output(repo, "git", &[&who[..], args].concat()).unwrap()
    }

    // A repository at `repo` in `dir` with `files` committed.
    fn repository(dir: &TempTree, files: &[(&str, &str)]) -> PathBuf {
        let repo = dir.join("repo");
        dir.write("repo/.gitignore", "vendor/\n");
        for (name, text) in files {
            dir.write(&format!("repo/{name}"), text);
        }
        git(&repo, &["init", "-q", "-b", "main"]);
        git(&repo, &["add", "-f", "."]);
        git(&repo, &["commit", "-q", "-m", "one"]);
        repo
    }

    // An app in the repository, or nowhere when it has no such file.
    fn app(repo: &Path, file: &str) -> App {
        App {
            file: repo.join(file),
            project: repo.to_path_buf(),
        }
    }

    const PAGE: (&str, &str) = (CLI_PAGE, "`--state-dir <DIR>` `--report <FILE>`");

    // The checkout has staged, unstaged and untracked work throughout, and
    // none of it, its branch or its worktrees moves.
    #[test]
    fn a_base_is_checked_out_beside_a_checkout_that_stays_as_it_is() {
        let dir = TempTree::new();
        let folder = dir.join("base");
        let repo = repository(&dir, &[PAGE, ("kept.txt", "one"), ("gone.txt", "one")]);
        dir.write("repo/kept.txt", "two");
        git(&repo, &["rm", "-q", "gone.txt"]);
        git(&repo, &["commit", "-q", "-a", "-m", "two"]);
        dir.write("repo/kept.txt", "staged");
        git(&repo, &["add", "."]);
        dir.write("repo/kept.txt", "edited");
        dir.write("repo/new.txt", "mine");
        dir.write("repo/vendor/tool", "ours");
        let state = || {
            [
                &["status", "--porcelain=v2", "--branch"][..],
                &["diff"],
                &["diff", "--cached"],
                &["worktree", "list"],
            ]
            .map(|args| git(&repo, args))
        };
        let before = state();
        let holds = |name: &str| {
            let app = app(&repo, "kept.txt");
            let base = Base::check_out(&repo, &folder, name, &app, false).unwrap();
            let read = |file: &str| fs::read_to_string(base.tree.join(file)).ok();
            assert_eq!(read("vendor/tool").as_deref(), Some("ours"));
            (read("kept.txt"), read("gone.txt"), read("new.txt"))
        };

        let one = (Some("one".to_string()), Some("one".to_string()), None);
        assert_eq!(holds("main"), (Some("two".to_string()), None, None));
        assert_eq!(holds("main~1"), one);
        // A checkout that did not finish has no record, and is made again.
        fs::remove_file(folder.join("commit")).unwrap();
        fs::remove_file(folder.join("tree/kept.txt")).unwrap();
        fs::write(folder.join("index.lock"), "").unwrap();
        assert_eq!(holds("main~1"), one);

        assert_eq!(state(), before);
        assert_eq!(fs::read_to_string(repo.join("kept.txt")).unwrap(), "edited");
        assert_eq!(
            fs::read_to_string(repo.join("vendor/tool")).unwrap(),
            "ours"
        );
        let any = app(&repo, "kept.txt");
        assert!(Base::check_out(&repo, &folder, "no-such-ref", &any, false).is_err());
    }

    // Git keeps each file's time in its index and brings it up to date as it
    // looks, which a person's own git command may be in the middle of.
    #[test]
    fn a_comparison_never_writes_the_checkouts_index() {
        let dir = TempTree::new();
        let pins = format!("{VENDOR_PINS}/sdks.rs");
        let repo = repository(&dir, &[PAGE, (&pins, "dxc 1")]);
        let touched = fs::File::options().append(true).open(repo.join(&pins));
        let long_ago = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_hours(9000);
        touched.unwrap().set_modified(long_ago).unwrap();
        let index = || fs::read(repo.join(".git/index")).unwrap();
        let before = index();

        let any = app(&repo, &pins);
        Base::check_out(&repo, &dir.join("base"), "main", &any, false).unwrap();
        super::super::checkout(&repo).unwrap();
        assert!(index() == before, "the index was rewritten");

        git(&repo, &["status"]);
        assert!(index() != before, "nothing was out of date to begin with");
    }

    // The checkout's tools when the pins are the same, else ones of the
    // commit's own, whatever the comparison before it used.
    #[test]
    fn a_base_has_the_tools_its_commit_pins_and_no_others() {
        let dir = TempTree::new();
        let pins = format!("{VENDOR_PINS}/sdks.rs");
        let repo = repository(&dir, &[(&pins, "dxc-9")]);
        for version in ["dxc-8", "dxc-1"] {
            dir.write(&format!("repo/{pins}"), version);
            git(&repo, &["commit", "-q", "-a", "-m", version]);
        }
        dir.write("repo/vendor/dxc-1", "ours");
        let folder = dir.join("base");
        let mut base = Base {
            commit: String::new(),
            tree: folder.join("tree"),
            target: folder.join("target"),
            folder,
            app: app(&repo, &pins),
        };
        base.app.file = base.tree.join(&pins);
        for (name, tools) in [
            ("main", "dxc-1"),
            ("main~2", "dxc-9"),
            ("main~1", "dxc-8"),
            ("main~2", "dxc-9"),
            ("main", "dxc-1"),
        ] {
            base.commit = git(&repo, &["rev-parse", name]).trim().to_string();
            base.fill(&repo).unwrap();
            let vendor = base.tree.join("vendor");
            base.vendor(&repo, |_| fs::write(vendor.join(tools), "fetched"))
                .unwrap();
            let held = fs::read_dir(&vendor).unwrap();
            let held: Vec<_> = held.map(|entry| entry.unwrap().file_name()).collect();
            assert_eq!(held, [tools], "{name}");
        }
        assert_eq!(fs::read(repo.join("vendor/dxc-1")).unwrap(), b"ours");
    }

    // `cn` run on an app the commit does not have finds the checkout's tools,
    // which are the wrong ones only when the commit pins others.
    #[test]
    fn a_commit_with_other_pins_has_to_have_the_app() {
        let dir = TempTree::new();
        let pins = format!("{VENDOR_PINS}/sdks.rs");
        let repo = repository(&dir, &[PAGE, (&pins, "dxc 1")]);
        dir.write("repo/new.jsonl", "");
        dir.write("else/a.jsonl", "");
        let check_out = |file: &str| {
            let app = app(&repo, file);
            Base::check_out(&repo, &dir.join("base"), "main", &app, false)
        };
        for file in ["new.jsonl", "../else/a.jsonl"] {
            assert!(check_out(file).is_ok(), "{file}");
        }
        dir.write(&format!("repo/{pins}"), "dxc 2");
        for file in ["new.jsonl", "../else/a.jsonl"] {
            let refused = check_out(file).err().unwrap().to_string();
            assert!(
                refused.contains("pins other third-party tools"),
                "{refused}"
            );
        }
    }

    #[test]
    fn a_commit_without_the_flags_is_refused_before_it_is_checked_out() {
        let dir = TempTree::new();
        let repo = repository(&dir, &[(CLI_PAGE, "`--state-dir <DIR>`")]);
        let any = app(&repo, CLI_PAGE);
        let refused = Base::check_out(&repo, &dir.join("base"), "main", &any, false).err();
        let refused = refused.unwrap().to_string();
        assert!(refused.starts_with("main is too old"), "{refused}");
        assert!(!dir.join("base").exists());
    }

    // A base from before the flag runs in the foreground or not at all.
    #[test]
    fn a_commit_without_the_background_flag_is_refused_unless_it_runs_in_front() {
        let dir = TempTree::new();
        let repo = repository(&dir, &[PAGE]);
        let any = app(&repo, CLI_PAGE);
        let refused = Base::check_out(&repo, &dir.join("base"), "main", &any, true).err();
        let refused = refused.unwrap().to_string();
        assert!(refused.contains("pass --foreground"), "{refused}");
        assert!(!dir.join("base").exists());
    }
}
