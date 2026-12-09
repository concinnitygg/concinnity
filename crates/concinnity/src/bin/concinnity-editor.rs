//! concinnity-editor: the in-engine editor binary, built by the `editor`
//! feature. It is the executable a packaged Concinnity app runs.
//!
//! One file, owning what a process owns: the crash hooks. The editor takes no
//! arguments and sets no environment variables; what it opens, and where its
//! state lives, comes from its per-user directory, read in concinnity-dev.

use concinnity::player;

fn main() -> std::process::ExitCode {
    let app = match concinnity_dev::EditorApp::resolve() {
        Ok(app) => app,
        Err(e) => {
            eprintln!("Error: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };

    // Where the session reads and writes. Resolved before the crash hooks, so
    // a report written from here on lands in the tree rather than nowhere.
    let tree = app.tree();
    player::install_crash_hooks(Some(&tree.crash_log_path()));

    match app.run(&tree) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    // The editor reports heap figures through its Health panel. They come from
    // the library's counting allocator; without it the editor would run
    // correctly while reporting no memory at all.
    #[test]
    fn the_editor_tracks_its_own_heap() {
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
        drop(core::hint::black_box(held));
    }
}
