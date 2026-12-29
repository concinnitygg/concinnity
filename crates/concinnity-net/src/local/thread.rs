use std::future::Future;
use std::thread::JoinHandle;

use tokio::runtime::Builder;
use tracing::dispatcher::{Dispatch, with_default};

use super::LocalError;

/// Runs `work` on a thread of its own, with logging off: quinn's most detailed
/// logs contain addresses.
pub(super) fn run<F, W>(work: W) -> Result<JoinHandle<()>, LocalError>
where
    F: Future<Output = ()>,
    W: FnOnce() -> F + Send + 'static,
{
    let runtime = Builder::new_current_thread().enable_all().build()?;
    let quietly = move || {
        with_default(&Dispatch::none(), || {
            runtime.block_on(async { work().await });
        });
    };
    let thread = std::thread::Builder::new().name("concinnity-net".to_string());
    Ok(thread.spawn(quietly)?)
}
