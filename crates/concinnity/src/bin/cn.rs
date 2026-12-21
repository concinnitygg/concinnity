//! cn: the dev CLI binary, built by the `cli` feature.
//!
//! One file, owning what a process owns -- where the project keeps its state,
//! and the crash hooks. The command line it reads and every command's actual
//! work live in concinnity-cli.

use std::path::PathBuf;

use concinnity::player;

fn main() -> std::process::ExitCode {
    // Parses argv, and on macOS may replace this process image to bring up
    // Metal validation, so nothing above it may spawn a thread.
    // SAFETY: the first thing `main` does, before any thread starts.
    let invocation = unsafe { concinnity_cli::cli::Invocation::from_args() };

    // Where this run reads and writes. Resolved before the crash hooks, so a
    // report written from here on lands in the project rather than nowhere,
    // and handed to the dev library, which builds and runs against it.
    let tree = project_tree();
    // The home directory is no project: a server started there has none until
    // the person opens one, and every command that needs one has refused.
    let project = !concinnity_cli::project::is_home(&tree);
    // A project whose links lead what it generates elsewhere gets no report.
    let crash_log = (project && tree.check_generated().is_ok()).then(|| tree.crash_log_path());
    player::install_crash_hooks(crash_log.as_deref());
    if project {
        concinnity_cli::project::open(tree.clone());
    }

    // Printed with Display rather than the Debug a returned error gets, so a
    // multi-line report such as a shader diagnostic reads as written.
    match invocation.dispatch(&tree) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

// The project tree rooted at the working directory, resolved once for every
// subcommand. Falls back to a relative path if it cannot be read.
fn project_tree() -> player::StateTree {
    let root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    player::StateTree::at(root)
}

#[cfg(test)]
mod tests {
    // `cn mcp` reports heap figures through the API's memory and profile
    // verbs, which the probe harness reads. They come from the library's
    // counting allocator; without it the CLI would run correctly while
    // reporting no memory at all.
    #[test]
    fn the_dev_cli_tracks_its_own_heap() {
        const MIB: usize = 1 << 20;

        let before = concinnity::memory::stats()
            .expect("this binary declares the tracking allocator")
            .alloc_count;
        let held: Vec<u8> = core::hint::black_box(vec![0; MIB]);
        let after = concinnity::memory::stats().expect("the allocator stays installed");

        assert!(
            after.alloc_count > before,
            "allocation count did not move ({before} -> {}) across a megabyte",
            after.alloc_count
        );
        assert!(after.peak_bytes >= after.live_bytes);
        drop(core::hint::black_box(held));
    }

    // The project's roots are anchored under the working directory, not left
    // relative: every subcommand resolves the same tree however it chdirs.
    #[test]
    fn the_project_roots_are_anchored_absolutely() {
        let tree = super::project_tree();
        assert!(
            tree.content_root().is_absolute(),
            "{:?} should be anchored to the cwd",
            tree.content_root()
        );
    }

    // What the CLI's layout is: authored content and every byte a build or run
    // writes share the working directory.
    #[test]
    fn every_output_lands_in_the_working_directory() {
        let tree = super::project_tree();
        let root = tree.content_root();

        assert_eq!(tree.build_root(), root);
        assert_eq!(tree.writable_root(), root);
        assert_eq!(tree.assets_dir(), root.join("assets"));
        assert_eq!(tree.data_dir(), root.join("data"));
        assert_eq!(tree.cook_lock_path().parent(), Some(root));
        assert_eq!(tree.settings_path(), root.join("settings"));
        assert_eq!(tree.crash_log_path(), root.join("crash.log"));
        assert_eq!(tree.build_cache_path(), root.join("cache").join("1"));
        assert_eq!(tree.runtime_cache_path(), root.join("cache").join("0"));
    }
}
