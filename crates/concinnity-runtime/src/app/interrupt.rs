//! Ctrl+C, for a process that runs one app after another: the signal has one
//! handler for the life of the process, and each run points it at its own
//! shutdown token for as long as it lasts.

use concinnity_engine::shutdown::ShutdownToken;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

// What an interrupt does to the run it reaches, `None` between runs.
type Handler = Arc<dyn Fn() + Send + Sync>;

// The run an interrupt reaches, `None` between runs.
struct Target(Mutex<Option<Handler>>);

impl Target {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }

    fn lock(&self) -> MutexGuard<'_, Option<Handler>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn point_at(&'static self, handler: Handler) -> Interrupts {
        *self.lock() = Some(handler);
        Interrupts(self)
    }

    // Cancel the current run. False when there is none.
    #[cfg(not(target_family = "wasm"))]
    fn interrupt(&self) -> bool {
        // Cloned out, so the handler runs under no lock.
        let handler = self.lock().clone();
        if let Some(handler) = &handler {
            handler();
        }
        handler.is_some()
    }
}

/// Ctrl+C cancels one run for as long as this lives. Once it is dropped, Ctrl+C
/// ends the process again.
#[must_use = "Ctrl+C reaches the run only while this lives"]
pub struct Interrupts(&'static Target);

impl Drop for Interrupts {
    fn drop(&mut self) {
        *self.0.lock() = None;
    }
}

static CURRENT: Target = Target::new();

/// Have Ctrl+C cancel `token` while the returned guard lives. A host that
/// already owns the signal keeps its handler, and the failure is logged.
/// WebAssembly has no process signals, so there nothing is installed.
pub fn cancel_on_interrupt(token: ShutdownToken) -> Interrupts {
    on_interrupt(move || token.cancel())
}

/// Have Ctrl+C call `handler` while the returned guard lives, as
/// [`cancel_on_interrupt`] does.
pub fn on_interrupt(handler: impl Fn() + Send + Sync + 'static) -> Interrupts {
    let interrupts = CURRENT.point_at(Arc::new(handler));
    #[cfg(not(target_family = "wasm"))]
    install();
    interrupts
}

#[cfg(not(target_family = "wasm"))]
fn install() {
    // What a shell reports for a process an interrupt ended.
    const INTERRUPTED: i32 = 130;
    static INSTALLED: std::sync::Once = std::sync::Once::new();

    INSTALLED.call_once(|| {
        let installed = ctrlc::set_handler(|| {
            if CURRENT.interrupt() {
                tracing::info!("CTRL+C received, canceling all subsystems");
            } else {
                std::process::exit(INTERRUPTED);
            }
        });
        if let Err(e) = installed {
            tracing::warn!("CTRL+C handler not installed: {e}");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cancels(token: &ShutdownToken) -> Handler {
        let token = token.clone();
        Arc::new(move || token.cancel())
    }

    #[test]
    fn an_interrupt_cancels_the_current_run_only() {
        static TARGET: Target = Target::new();
        assert!(!TARGET.interrupt(), "no run yet");

        let first = ShutdownToken::new();
        let guard = TARGET.point_at(cancels(&first));
        drop(guard);
        assert!(!TARGET.interrupt(), "the first run is over");
        assert!(!first.is_canceled());

        let second = ShutdownToken::new();
        let _guard = TARGET.point_at(cancels(&second));
        assert!(TARGET.interrupt());
        assert!(second.is_canceled() && !first.is_canceled());
    }
}
