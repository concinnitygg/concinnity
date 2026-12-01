//! The process panic hook: writes the crash log (and a minidump where
//! supported), then chains to the previously installed hook so the standard
//! stderr message and unwind behavior are unchanged. A reentry guard plus
//! `catch_unwind` keep a fault inside the reporting path from recursing; its
//! allocations are bounded by the report caps.

use std::panic::PanicHookInfo;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};

use super::report::{CrashReport, MAX_MESSAGE_BYTES, ReportKind};
use super::write;

static INSTALL: Once = Once::new();
static IN_HOOK: AtomicBool = AtomicBool::new(false);

#[expect(
    clippy::let_underscore_must_use,
    reason = "a panic while reporting must not replace the panic being reported"
)]
pub(crate) fn install() {
    INSTALL.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !IN_HOOK.swap(true, Ordering::SeqCst) {
                #[cfg(all(target_family = "wasm", target_os = "unknown"))]
                report_to_console(info);
                let body = std::panic::AssertUnwindSafe(|| report_panic(info));
                let _ = std::panic::catch_unwind(body);
                IN_HOOK.store(false, Ordering::SeqCst);
            }
            prev(info);
        }));
    });
}

// The standard hook writes to stderr, which a browser does not show, so the
// panic goes to the console before the crash report, which may fail.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
fn report_to_console(info: &PanicHookInfo<'_>) {
    let message = payload_message(info);
    let line = match info.location() {
        Some(at) => format!("panicked at {at}: {message}"),
        None => format!("panicked: {message}"),
    };
    concinnity_host::console::write(concinnity_host::console::Level::Error, &line);
}

fn report_panic(info: &PanicHookInfo<'_>) {
    let mut report = CrashReport::gather(ReportKind::Panic, payload_message(info));
    report.thread = std::thread::current().name().map(str::to_owned);
    report.location = info.location().map(ToString::to_string);
    report.backtrace = Some(std::backtrace::Backtrace::force_capture().to_string());

    let Some(log) = super::log_path() else {
        return;
    };
    let mode = write::LOG.log_write();
    if write::write_report(&log, &report, mode).is_ok() && write::DUMP.claim() {
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        super::minidump::write_self_dump(&log);
    }
}

// The panic payload as text: the `&str` / `String` payloads every `panic!`
// produces, or a placeholder for a `panic_any` value.
fn payload_message(info: &PanicHookInfo<'_>) -> String {
    let payload = info.payload();
    let text = if let Some(s) = payload.downcast_ref::<&str>() {
        s
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.as_str()
    } else {
        "<non-string panic payload>"
    };
    text[..text.floor_char_boundary(MAX_MESSAGE_BYTES)].to_string()
}
