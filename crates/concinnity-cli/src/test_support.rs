//! Tests that touch process-global state: the session's open project and the
//! working directory. Each owns its process, which cargo-nextest gives it.

use std::path::Path;

use concinnity_api::project;
use concinnity_host::store::paths::StateTree;

// Own the process for this test, with test logging, no windows, and the tool's
// folder kept apart from the person's.
#[expect(
    clippy::let_underscore_must_use,
    reason = "the first install of the test subscriber wins"
)]
pub(crate) fn own_process() {
    // Route tracing output through the harness's per-test capture so expected
    // ERROR logs stay hidden on pass but replay on failure.
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();
    // Nothing in this crate's tests has a window to open, so a call that
    // reaches one is a regression: panic naming the backend rather than block.
    concinnity_testing::forbid_windows();
    keep_out_of_home();
    concinnity_testing::own_process();
}

// Keep the tool's folder apart from the person's `~/.concinnity`, which the
// code this crate calls would otherwise look in.
pub(crate) fn keep_out_of_home() {
    concinnity_api::keep_tool_files_in(&concinnity_testing::shared_state_dir(
        "concinnity-cli-tools",
    ));
}

// Open the project in `folder`.
pub(crate) fn open_at(folder: &Path) {
    project::open(project::tree_for(folder).expect("the project's settings"));
}

// Open a project away from the working directory. The cache root is shared
// across tests; content and writable roots are per process and start empty.
pub(crate) fn isolate_state_dir() {
    own_process();
    project::open(
        StateTree::at(concinnity_testing::shared_state_dir("concinnity-cli-tests")).with_cache(
            concinnity_testing::shared_cache_dir("concinnity-cli-tests-cache"),
        ),
    );
}
