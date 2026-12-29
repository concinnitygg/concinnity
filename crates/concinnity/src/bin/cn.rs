//! cn: the dev CLI binary, built by the `cli` feature.
//!
//! One file, owning what a process owns -- where the project keeps its state,
//! and the crash hooks. The command line it reads and every command's actual
//! work live in concinnity-cli and concinnity-api.

use std::path::PathBuf;

use concinnity::player;

fn main() -> std::process::ExitCode {
    // A server starts this program again for each app it plays, exports or
    // cooks, and for each agent it watches.
    // SAFETY: the first thing `main` does, before any thread starts.
    if let Some(exit) = unsafe { concinnity_api::child::run() } {
        return exit;
    }

    // Parses argv, and on macOS may replace this process image to bring up
    // Metal validation, so nothing above it may spawn a thread.
    // SAFETY: nothing above starts a thread unless it ends the process.
    let invocation = unsafe { concinnity_cli::cli::Invocation::from_args() };

    // Where this run reads and writes. Resolved before the crash hooks, so a
    // report written from here on lands with the project's outputs, not nowhere,
    // and handed to the dev library, which builds and runs against it.
    let folder = project_folder();
    // A project whose settings cannot be used is not guessed at: they name
    // the folder its content is in. A command that opens no project runs
    // without one, as in the home directory.
    let (tree, usable) = match invocation.tree_for(&folder) {
        Ok(tree) => (tree, true),
        Err(e) if invocation.opens_project() => {
            eprintln!("Error: {e}");
            return std::process::ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("Warning: {e}; no project is opened here");
            (concinnity_api::project::tree_apart(&folder), false)
        }
    };
    // The home directory is no project: a server started there has none until
    // the person opens one, and every command that needs one has refused.
    let project = usable && !concinnity_api::project::is_home(&folder);
    // A project whose links lead what it generates elsewhere gets no report.
    let crash_log = (project && tree.check_generated().is_ok()).then(|| tree.crash_log_path());
    player::install_crash_hooks(crash_log.as_deref());
    if project {
        concinnity_api::project::open(tree.clone());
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

// The folder of the project in the working directory, resolved once for
// every subcommand. Falls back to a relative path if it cannot be read.
fn project_folder() -> PathBuf {
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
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

    // What the CLI's layout is: the working directory holds what a person
    // authors, and every byte a build or run writes goes to one folder that is
    // not in it. The roots are anchored, not left relative, so every subcommand
    // resolves the same tree however it chdirs.
    #[test]
    fn no_output_lands_in_the_working_directory() {
        let home = concinnity_testing::TempTree::new();
        concinnity_api::keep_tool_files_in(home.path());
        let tree = concinnity_api::project::tree_for(&super::project_folder()).unwrap();
        let (root, outputs) = (tree.content_root(), tree.build_root());

        assert!(root.is_absolute(), "{root:?} should be anchored to the cwd");
        assert!(outputs.starts_with(home.join("projects")), "{outputs:?}");
        assert_eq!(root, super::project_folder());
        assert_eq!(tree.writable_root(), outputs);
        assert_eq!(tree.data_dir(), outputs.join("data"));
        assert_eq!(tree.cook_lock_path().parent(), Some(outputs));
        assert_eq!(tree.settings_path(), outputs.join("settings"));
        assert_eq!(tree.crash_log_path(), outputs.join("crash.log"));
        assert_eq!(tree.build_cache_path(), outputs.join("cache").join("1"));
        assert_eq!(tree.runtime_cache_path(), outputs.join("cache").join("0"));
    }
}
