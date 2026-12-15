//! Bringing a window to the front with keyboard focus.
//!
//! Windows refuses `SetForegroundWindow` to a process the user is not
//! interacting with, such as one a background server started for a click in a
//! browser. A thread that shares the foreground thread's input state may take
//! the foreground, so the request is made while attached to it.

use windows::Win32::Foundation::HWND;
use windows::Win32::System::Threading::{AttachThreadInput, GetCurrentThreadId};
use windows::Win32::UI::Input::KeyboardAndMouse::SetFocus;
use windows::Win32::UI::WindowsAndMessaging::{
    BringWindowToTop, GetForegroundWindow, GetWindowThreadProcessId, IsHungAppWindow,
    SetForegroundWindow,
};

/// Make `hwnd`, a window of this thread, the foreground window and give it
/// keyboard focus. Best effort: when Windows still refuses, the window's
/// taskbar button flashes instead.
pub(crate) fn bring_to_front(hwnd: HWND) {
    // SAFETY: a query of the system's foreground window; it borrows nothing.
    let foreground = unsafe { GetForegroundWindow() };
    if foreground != hwnd {
        // SAFETY: `foreground` is a handle the system just returned, or null,
        // for which the call returns 0; no process id is asked for.
        let theirs = unsafe { GetWindowThreadProcessId(foreground, None) };
        // SAFETY: a query of this thread's own id; it borrows nothing.
        let ours = unsafe { GetCurrentThreadId() };
        // SAFETY: `foreground` is a handle the system just returned, or null,
        // which is not a hung window.
        let hung = unsafe { IsHungAppWindow(foreground) }.as_bool();
        let joined = input_to_join(theirs, ours, hung).filter(|&theirs| {
            // SAFETY: plain thread ids; if either thread has exited the attach
            // fails and nothing is joined. A joined attachment is undone below.
            unsafe { AttachThreadInput(ours, theirs, true) }.as_bool()
        });
        // SAFETY: `hwnd` is a live window of this thread; raising it borrows nothing.
        if let Err(e) = unsafe { BringWindowToTop(hwnd) } {
            tracing::debug!("BringWindowToTop failed: {e}");
        }
        // SAFETY: the same live handle; the request borrows nothing.
        if !unsafe { SetForegroundWindow(hwnd) }.as_bool() {
            tracing::debug!("Windows kept another window in the foreground");
        }
        if let Some(theirs) = joined {
            // SAFETY: undoes the attachment made above, between the same threads.
            if !unsafe { AttachThreadInput(ours, theirs, false) }.as_bool() {
                tracing::debug!("detaching from the foreground thread's input failed");
            }
        }
    }
    // SAFETY: `hwnd` belongs to this thread, the one `SetFocus` requires.
    if let Err(e) = unsafe { SetFocus(Some(hwnd)) } {
        tracing::debug!("SetFocus failed: {e}");
    }
}

// The thread whose input to share while taking the foreground: the foreground
// window's, unless there is none, it is this thread, or it is hung, since a
// hung thread's shared input would block the foreground request.
fn input_to_join(foreground_thread: u32, own_thread: u32, hung: bool) -> Option<u32> {
    (foreground_thread != 0 && foreground_thread != own_thread && !hung)
        .then_some(foreground_thread)
}

#[cfg(test)]
mod tests {
    use super::input_to_join;

    #[test]
    fn joins_another_threads_foreground_window() {
        assert_eq!(input_to_join(7, 3, false), Some(7));
    }

    #[test]
    fn joins_nothing_without_a_foreground_window() {
        assert_eq!(input_to_join(0, 3, false), None);
    }

    #[test]
    fn joins_nothing_when_this_thread_is_in_front() {
        assert_eq!(input_to_join(3, 3, false), None);
    }

    #[test]
    fn joins_nothing_when_the_foreground_window_is_hung() {
        assert_eq!(input_to_join(7, 3, true), None);
    }
}
