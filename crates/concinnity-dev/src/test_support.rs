//! Tests that touch process-global state: the session's open project and the
//! working directory. Each owns its process, which cargo-nextest gives it.

use concinnity_host::store::paths::StateTree;

// Own the process for this test, with test logging and no windows.
pub(crate) fn own_process() {
    prepare();
    concinnity_testing::own_process();
}

// The working directory moved into a fresh tree, put back on drop.
//
// The one way a test here moves the working directory: never call
// `set_current_dir` by hand.
pub(crate) fn in_temp_cwd() -> concinnity_testing::TempCwd {
    prepare();
    concinnity_testing::TempCwd::enter()
}

// What every test here that owns its process sets up.
#[expect(
    clippy::let_underscore_must_use,
    reason = "the first install of the test subscriber wins"
)]
fn prepare() {
    // Route tracing output through the harness's per-test capture so expected
    // ERROR logs stay hidden on pass but replay on failure.
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();
    // Nothing in this crate's tests has a window to open, so a call that
    // reaches one is a regression: panic naming the backend rather than block.
    concinnity_testing::forbid_windows();
}

// Open a project away from the working directory, with the caches on a root of
// their own.
//
// The cache root persists and is shared, so a shader that has not changed is
// compiled once for the machine rather than once per test. The content and
// writable roots are this process's own directory, emptied when it first asks:
// the blobs, the editor's session store, the saves and the settings are state,
// not cache, and a test that inherited them would assert against what another
// left. Per process rather than per machine, since each test owns its process.
pub(crate) fn isolate_state_dir() {
    own_process();
    crate::project::open(
        StateTree::at(concinnity_testing::shared_state_dir("concinnity-dev-tests")).with_cache(
            concinnity_testing::shared_cache_dir("concinnity-dev-tests-cache"),
        ),
    );
}
