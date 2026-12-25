//! Win32 window creation, the window proc, cursor capture/release, and the
//! message pump, shared by the DirectX backend and the Vulkan backend's
//! Windows window (vulkan/window/win32.rs).

use std::cell::Cell;
use std::marker::PhantomData;

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::WindowMode;
use concinnity_engine::input::snapshot::{InputSnapshot, wheel_notches_to_scroll_delta};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    ClientToScreen, GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{VK_ESCAPE, VK_MENU};
use windows::Win32::UI::WindowsAndMessaging::*;

use super::chrome::windowed_style;
use super::foreground::bring_to_front;
use super::input::{KeyState, MouseSnapshot, hi_word, lo_word, vk_from_wparam};

// A live world swap can rebuild the backend on the same thread. While a
// `KeepWindow` is held, the outgoing `WindowState` parks its HWND here and the
// next `create_window` adopts it, so the swap keeps the same OS window. At any
// other time a dropped window is destroyed.
thread_local! {
    static PARKED_WINDOW: Cell<Option<HWND>> = const { Cell::new(None) };
    static KEEPING: Cell<bool> = const { Cell::new(false) };
}

// Park `hwnd`, returning a window parked before it that nothing adopted.
fn park_window(hwnd: HWND) -> Option<HWND> {
    PARKED_WINDOW.with(|p| p.replace(Some(hwnd)))
}

fn take_parked_window() -> Option<HWND> {
    PARKED_WINDOW.with(Cell::take)
}

fn destroy_window(hwnd: HWND) {
    // SAFETY: `hwnd` is a window this thread created whose state pointer has been cleared, so
    // the messages that destroy it reach only the default procedure.
    if let Err(e) = unsafe { DestroyWindow(hwnd) } {
        tracing::warn!("DestroyWindow failed: {e}");
    }
}

/// Keeps the OS window of a backend dropped on this thread while held, for the
/// next backend built here to adopt. A kept window that nothing adopted is
/// destroyed when this drops.
pub struct KeepWindow {
    was_keeping: bool,
    // Parking is per thread, so the guard stays on the thread that took it.
    _thread: PhantomData<*const ()>,
}

impl KeepWindow {
    /// Start keeping dropped windows on this thread.
    pub fn hold() -> Self {
        Self {
            was_keeping: KEEPING.with(|k| k.replace(true)),
            _thread: PhantomData,
        }
    }
}

impl Drop for KeepWindow {
    fn drop(&mut self) {
        KEEPING.with(|k| k.set(self.was_keeping));
        if !self.was_keeping
            && let Some(hwnd) = take_parked_window()
        {
            destroy_window(hwnd);
        }
    }
}

// Because Win32 window procs are global C callbacks, we stash the mutable input
// state as a raw pointer in the window's GWLP_USERDATA slot so the proc can
// reach it without unsafe global statics.

#[expect(
    clippy::struct_excessive_bools,
    reason = "independent input, cursor and chrome states of the OS window"
)]
pub(crate) struct WindowState {
    // The window this state belongs to. Stored so the DxContext cursor methods
    // (which only hold the WindowState) can reach the client rect for a
    // menu-driven recapture; the wnd_proc gets the same handle as a parameter.
    pub(crate) hwnd: HWND,
    pub(crate) key: KeyState,
    pub(crate) mouse_dx: f32,
    pub(crate) mouse_dy: f32,
    pub(crate) mouse_x: f32,
    pub(crate) mouse_y: f32,
    pub(crate) left_click_pending: bool,
    // True while the left button is held with the cursor free (a UI drag, e.g. a
    // settings Slider handle). Set on WM_LBUTTONDOWN, cleared on WM_LBUTTONUP;
    // unlike `left_click_pending` it persists across take_input() so a drag can
    // track the cursor.
    pub(crate) left_button_down: bool,
    // Set on WM_RBUTTONDOWN with the cursor free; a one-shot cleared by
    // take_input().
    pub(crate) right_click_pending: bool,
    // Accumulated vertical scroll-wheel delta since the last take_input(), in
    // scroll_delta units (WM_MOUSEWHEEL notches scaled via
    // `wheel_notches_to_scroll_delta`). Reset each take_input().
    pub(crate) scroll_delta: f32,
    pub(crate) cursor_captured: bool,
    // Set when the cursor is released via Escape so the next left-click in the
    // content area recaptures it instead of firing a UI click.
    pub(crate) recapture_on_click: bool,
    // Whether the OS cursor is currently hidden for an in-engine UI cursor
    // (e.g. a MainMenu). Tracked so `set_ui_cursor_hidden` only flips Win32's
    // ShowCursor display count on a transition, keeping it balanced against
    // capture's own hide/show.
    pub(crate) ui_cursor_hidden: bool,
    // A togglable menu coexists with a captured camera (a MainMenu over a
    // Camera3D world). When set, Escape routes to the ECS and clicks never
    // recapture; GraphicsSystem drives capture from the active menu instead.
    pub(crate) menu_mode: bool,
    // The current window mode. Tracked so the per-frame cursor confinement
    // knows whether to confine (Fullscreen) or hide the in-engine arrow on
    // leave (Windowed / Borderless). The window is always created windowed;
    // `set_window_mode` keeps this in sync as the settings menu cycles it.
    pub(crate) window_mode: WindowMode,
    // The world's authored `Window.title_bar`. Held because `set_window_mode`
    // rebuilds the style every time the settings menu cycles back to Windowed
    // and has to reinstate the authored chrome, not a standard caption.
    pub(crate) title_bar: bool,
    // Whether the real cursor has left the window content area while the cursor
    // is free (windowed / borderless). Recomputed each frame by
    // `update_ui_cursor_confinement`; the renderer hides the in-engine cursor
    // when set. False while captured or in fullscreen (which confines instead).
    pub(crate) cursor_outside_window: bool,
    // Whether the per-frame confinement currently holds a `ClipCursor` clip for
    // a fullscreen menu (distinct from capture's own clip). Tracked so the clip
    // is released exactly once when the confining condition ends (mode change or
    // capture engaging), keeping it balanced against capture's clip.
    pub(crate) menu_clip_active: bool,
    pub(crate) closed: bool,
    pub(crate) width: i32,
    pub(crate) height: i32,
}

impl Drop for WindowState {
    fn drop(&mut self) {
        // Clear the userdata pointer first so no message can reach this freed
        // `WindowState`.
        // SAFETY: `self.hwnd` is this window's live handle, and the call only stores an integer in
        // a per-window slot.
        unsafe { SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0) };
        if !KEEPING.with(Cell::get) {
            destroy_window(self.hwnd);
        } else if let Some(unadopted) = park_window(self.hwnd) {
            destroy_window(unadopted);
        }
    }
}

// Cursor capture/release helpers shared by the wnd_proc and the backends'
// context methods. Both callers need them, and the wnd_proc cannot reach the
// context because it only has the WindowState pointer stored in GWLP_USERDATA.
pub(crate) fn capture_cursor(hwnd: HWND, state: &mut WindowState) {
    // Capture only while foreground: the OS ignores a background ClipCursor. Callers
    // retry until focus arrives.
    // SAFETY: a read of the foreground window handle; it borrows nothing.
    if unsafe { GetForegroundWindow() } != hwnd {
        return;
    }
    state.cursor_captured = true;
    state.recapture_on_click = false;
    // SAFETY: adjusts this thread's cursor display count; it borrows nothing.
    unsafe { ShowCursor(false) };
    if let Some(rect) = client_screen_rect(hwnd) {
        set_cursor_clip(Some(&rect));
    }
    // Discard any spurious deltas accumulated before capture.
    state.mouse_dx = 0.0;
    state.mouse_dy = 0.0;
}

pub(crate) fn release_cursor(state: &mut WindowState) {
    if !state.cursor_captured {
        return;
    }
    state.cursor_captured = false;
    state.recapture_on_click = true;
    set_cursor_clip(None);
    // SAFETY: adjusts this thread's cursor display count; it borrows nothing.
    unsafe { ShowCursor(true) };
}

// Hide or show the OS cursor for an in-engine UI cursor (e.g. a MainMenu),
// without engaging camera capture. Edge-triggered on `ui_cursor_hidden`: Win32
// keeps a per-thread cursor display count, so we flip ShowCursor only on a
// transition to keep it balanced against capture's own hide/show.
pub(crate) fn set_ui_cursor_hidden(state: &mut WindowState, hidden: bool) {
    if hidden == state.ui_cursor_hidden {
        return;
    }
    state.ui_cursor_hidden = hidden;
    // SAFETY: adjusts this thread's cursor display count; it borrows nothing.
    unsafe { ShowCursor(!hidden) };
}

// The window's client area in screen coordinates (top-left origin, y down),
// or None if the rect query fails. Shared by the confinement's content-area
// test and its fullscreen `ClipCursor` bounds.
// Whether the window is minimized to the taskbar.
pub(crate) fn is_minimized(hwnd: HWND) -> bool {
    // SAFETY: `hwnd` is this window's live handle, and the call only reads its show state.
    unsafe { IsIconic(hwnd) }.as_bool()
}

fn client_screen_rect(hwnd: HWND) -> Option<RECT> {
    let mut rect = RECT::default();
    // SAFETY: `hwnd` is this window's live handle, and `rect` is a live local the call fills.
    if unsafe { GetClientRect(hwnd, &raw mut rect) }.is_err() {
        return None;
    }
    let mut tl = POINT {
        x: rect.left,
        y: rect.top,
    };
    let mut br = POINT {
        x: rect.right,
        y: rect.bottom,
    };
    // SAFETY: `hwnd` is this window's live handle, and `tl` is a live local converted in place.
    if !unsafe { ClientToScreen(hwnd, &raw mut tl) }.as_bool() {
        return None;
    }
    // SAFETY: the same live handle, converting the bottom-right corner `br` in place.
    if !unsafe { ClientToScreen(hwnd, &raw mut br) }.as_bool() {
        return None;
    }
    Some(RECT {
        left: tl.x,
        top: tl.y,
        right: br.x,
        bottom: br.y,
    })
}

// Per-frame bookkeeping for an in-engine UI cursor (a menu), mirroring the
// Metal `update_ui_cursor_confinement`: report whether the real cursor has left
// the window content area so the renderer can stop drawing the in-engine cursor
// in windowed / borderless modes, and confine the cursor to the window while in
// fullscreen so it cannot stray onto another display. A no-op while the cursor
// is captured (a gameplay camera owns the pointer). Called each frame after the
// message pump; `cursor_outside_window` is read by GraphicsSystem the same frame.
pub(crate) fn update_ui_cursor_confinement(state: &mut WindowState) {
    // While captured the pointer is already clipped + hidden for the camera, so
    // there is no in-engine arrow to hide and nothing to confine here. Capture
    // owns the clip now (`capture_cursor` set its own), so just relinquish our
    // flag without releasing -- releasing would undo capture's clip.
    if state.cursor_captured {
        state.menu_clip_active = false;
        state.cursor_outside_window = false;
        return;
    }
    let mut cursor = POINT::default();
    let (Ok(()), Some(rect)) = (
        // SAFETY: `cursor` is a live local the call fills.
        unsafe { GetCursorPos(&raw mut cursor) },
        client_screen_rect(state.hwnd),
    ) else {
        release_menu_clip(state);
        state.cursor_outside_window = false;
        return;
    };
    if matches!(state.window_mode, WindowMode::Fullscreen) {
        // Confine the cursor to the fullscreen window only while it is foreground, since
        // ClipCursor is desktop-global and Windows drops it on deactivation. Released by
        // `release_menu_clip`.
        // SAFETY: a read of the foreground window handle; it borrows nothing.
        if unsafe { GetForegroundWindow() } == state.hwnd {
            set_cursor_clip(Some(&rect));
            state.menu_clip_active = true;
        } else {
            state.menu_clip_active = false;
        }
        state.cursor_outside_window = false;
        return;
    }
    // Windowed / borderless: the in-engine cursor shows only while the real
    // cursor is over the content area. Drop any fullscreen menu clip first (the
    // mode may have just changed out of fullscreen).
    release_menu_clip(state);
    let inside = cursor.x >= rect.left
        && cursor.x < rect.right
        && cursor.y >= rect.top
        && cursor.y < rect.bottom;
    state.cursor_outside_window = !inside;
}

// Give the cursor back as the window goes: release capture and any menu clip,
// and show a cursor hidden for an in-engine UI cursor, so the thread's cursor
// display count is balanced for the next window.
pub(crate) fn restore_cursor(state: &mut WindowState) {
    release_cursor(state);
    release_menu_clip(state);
    set_ui_cursor_hidden(state, false);
}

// Release the fullscreen-menu `ClipCursor` clip if the confinement holds one.
// Edge-triggered so it is balanced against capture's own clip and never frees a
// clip we do not own.
fn release_menu_clip(state: &mut WindowState) {
    if state.menu_clip_active {
        state.menu_clip_active = false;
        set_cursor_clip(None);
    }
}

// Confine the cursor to `rect` in screen coordinates, or release it with `None`.
#[expect(
    clippy::let_underscore_must_use,
    reason = "the clip is best effort: the OS drops it with the foreground, and capture reapplies it"
)]
fn set_cursor_clip(rect: Option<&RECT>) {
    // SAFETY: `rect`, when given, is a live reference the call only reads.
    let _ = unsafe { ClipCursor(rect.map(core::ptr::from_ref)) };
}

// NOTE: the window-mode and window-size helpers below mirror `metal/input.rs` but
// have not been run on Windows.
//
// Switch between windowed, borderless and fullscreen by restyling and
// repositioning. Fullscreen is a borderless window over the monitor, not
// exclusive DXGI fullscreen.
#[expect(
    clippy::let_underscore_must_use,
    reason = "ShowWindow returns the previous visibility, not an error"
)]
pub(crate) fn set_window_mode(state: &mut WindowState, mode: WindowMode) {
    let hwnd = state.hwnd;
    // Record the mode so the per-frame cursor confinement can tell fullscreen
    // (confine) from windowed / borderless (hide the arrow on leave).
    state.window_mode = mode;
    match mode {
        WindowMode::Windowed => {
            let style = windowed_style(state.title_bar);
            // SAFETY: `hwnd` is this window's live handle; the new style is a plain value.
            unsafe { SetWindowLongPtrW(hwnd, GWL_STYLE, isize::saturating_from(style.0)) };
            let w = state.width.max(640);
            let h = state.height.max(480);
            let mut rect = RECT {
                left: 0,
                top: 0,
                right: w,
                bottom: h,
            };
            // SAFETY: `rect` is a live local the call adjusts in place.
            if let Err(e) = unsafe { AdjustWindowRect(&raw mut rect, style, false) } {
                tracing::warn!("window mode: AdjustWindowRect failed: {e}");
            }
            // SAFETY: `hwnd` is this window's live handle, sized from the adjusted local rect.
            let moved = unsafe {
                SetWindowPos(
                    hwnd,
                    None,
                    80,
                    80,
                    rect.right - rect.left,
                    rect.bottom - rect.top,
                    placed(SWP_FRAMECHANGED | SWP_NOZORDER),
                )
            };
            if let Err(e) = moved {
                tracing::warn!("window mode: SetWindowPos failed: {e}");
            }
        }
        WindowMode::Borderless | WindowMode::Fullscreen => {
            // SAFETY: `hwnd` is this window's live handle; the popup style is a plain value.
            unsafe {
                SetWindowLongPtrW(
                    hwnd,
                    GWL_STYLE,
                    isize::saturating_from((WS_POPUP | WS_VISIBLE).0),
                )
            };
            if let Some(rect) = monitor_rect(hwnd) {
                // SAFETY: `hwnd` is this window's live handle, covering the monitor's local rect.
                let moved = unsafe {
                    SetWindowPos(
                        hwnd,
                        None,
                        rect.left,
                        rect.top,
                        rect.right - rect.left,
                        rect.bottom - rect.top,
                        placed(SWP_FRAMECHANGED | SWP_NOZORDER),
                    )
                };
                if let Err(e) = moved {
                    tracing::warn!("window mode: SetWindowPos failed: {e}");
                }
            }
        }
    }
    // A window in the background is shown as it is, not activated.
    let show = if concinnity_engine::window::policy::opens_in_background() {
        SW_SHOWNA
    } else {
        SW_SHOW
    };
    // SAFETY: `hwnd` is this window's live handle; showing it borrows nothing.
    let _ = unsafe { ShowWindow(hwnd, show) };
}

// Resize the window's content area in windowed mode; a borderless or
// fullscreen window keeps the display's size. AdjustWindowRect converts the
// desired client size to the full window rect; WM_SIZE then drives
// ResizeBuffers.
pub(crate) fn set_window_size(state: &WindowState, width: u32, height: u32) {
    if state.window_mode != WindowMode::Windowed {
        return;
    }
    let hwnd = state.hwnd;
    let mut rect = RECT {
        left: 0,
        top: 0,
        right: i32::saturating_from(width),
        bottom: i32::saturating_from(height),
    };
    let style = windowed_style(state.title_bar);
    // SAFETY: `rect` is a live local the call adjusts in place.
    if let Err(e) = unsafe { AdjustWindowRect(&raw mut rect, style, false) } {
        tracing::warn!("window size: AdjustWindowRect failed: {e}");
    }
    // SAFETY: `hwnd` is this window's live handle, and `rect` was filled by the call above.
    let resized = unsafe {
        SetWindowPos(
            hwnd,
            None,
            0,
            0,
            rect.right - rect.left,
            rect.bottom - rect.top,
            placed(SWP_NOMOVE | SWP_NOZORDER),
        )
    };
    if let Err(e) = resized {
        tracing::warn!("window size: SetWindowPos failed: {e}");
    }
}

// The flags of a `SetWindowPos` that moves, sizes or restyles the window. The
// call activates the window unless told not to, as one in the background is.
fn placed(flags: SET_WINDOW_POS_FLAGS) -> SET_WINDOW_POS_FLAGS {
    if concinnity_engine::window::policy::opens_in_background() {
        flags | SWP_NOACTIVATE
    } else {
        flags
    }
}

pub(crate) fn set_title(hwnd: HWND, title: &str) {
    let wide: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: `hwnd` is this window's live handle, and the NUL-terminated
    // `wide` outlives the call.
    if let Err(e) = unsafe { SetWindowTextW(hwnd, windows::core::PCWSTR(wide.as_ptr())) } {
        tracing::warn!("window title: SetWindowTextW failed: {e}");
    }
}

// Work-area-inclusive bounds of the monitor the window is mostly on.
fn monitor_rect(hwnd: HWND) -> Option<RECT> {
    // SAFETY: `hwnd` is this window's live handle, and the query only reads it.
    let mon = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
    let mut info = MONITORINFO {
        cbSize: u32::saturating_from(size_of::<MONITORINFO>()),
        ..Default::default()
    };
    // SAFETY: `mon` comes from the query above, and `info` is a live local whose own `cbSize`
    // tells the call how much to fill.
    if unsafe { GetMonitorInfoW(mon, &raw mut info) }.as_bool() {
        Some(info.rcMonitor)
    } else {
        None
    }
}

unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: `hwnd` is the live window this message targets; the read borrows nothing.
    let state_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
    if state_ptr.is_null() {
        // SAFETY: forwards the message unchanged to the default procedure for its live window.
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    // SAFETY: `install_window_state` stored the address of this window's boxed `WindowState`, whose
    // heap allocation outlives the window, and `WindowState::drop` clears the slot before the HWND
    // is parked or destroyed, so a non-null pointer here always addresses a live state. Messages
    // reach this procedure only from `pump_messages` on the thread that owns the window, so the
    // `&mut` is not aliased by another dispatch.
    let state = unsafe { &mut *state_ptr };

    match msg {
        // The engine sees the flag and tears the window down itself.
        WM_DESTROY | WM_CLOSE => {
            state.closed = true;
            LRESULT(0)
        }
        WM_SIZE => {
            state.width = i32::from(lo_word(lparam.0.cast_unsigned()));
            state.height = i32::from(hi_word(lparam.0.cast_unsigned()));
            LRESULT(0)
        }
        WM_KEYDOWN => {
            let vk = vk_from_wparam(wparam.0);
            // Escape pulses for the menu in menu mode; otherwise it releases a captured
            // cursor or pulses for UiInputSystem. Same split as `metal/input.rs`.
            if vk == VK_ESCAPE {
                if state.menu_mode || !state.cursor_captured {
                    state.key.on_escape_uncaptured();
                } else {
                    release_cursor(state);
                }
            }
            // lParam bit 30 is the key's previous state: set on an auto-repeat.
            let repeat = (lparam.0 >> 30) & 1 == 1;
            state.key.on_key_down(vk, repeat);
            LRESULT(0)
        }
        WM_KEYUP => {
            state.key.on_key_up(vk_from_wparam(wparam.0));
            LRESULT(0)
        }
        WM_SYSKEYDOWN | WM_SYSKEYUP => {
            // Track Alt, then swallow it: DefWindowProc would enter the window-menu modal
            // loop and stall the render loop. Other system keys still reach DefWindowProc.
            let vk = vk_from_wparam(wparam.0);
            state.key.on_sys_key(vk, msg == WM_SYSKEYDOWN);
            if vk == VK_MENU {
                LRESULT(0)
            } else {
                // SAFETY: other system keys go unchanged to the default procedure for this window.
                unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
            }
        }
        WM_CHAR => {
            // `TranslateMessage` (in `pump_messages`) synthesizes WM_CHAR
            // from WM_KEYDOWN with the layout / Shift / dead-key resolution
            // already applied, so wParam is the final UTF-16 code unit. Feed
            // it to the text queue; `on_char` joins surrogate pairs and filters
            // out the control codes (Backspace, Enter, Escape, ...).
            state.key.on_char(lo_word(wparam.0));
            LRESULT(0)
        }
        WM_KILLFOCUS => {
            // Free the cursor when the window loses focus so Alt+Tab works.
            // Arm click-to-recapture so an explicit click back into the
            // window re-captures (menu-mode worlds instead re-capture via
            // the per-frame set_camera_capture once the window is
            // foreground again).
            if state.cursor_captured {
                state.cursor_captured = false;
                state.recapture_on_click = true;
                set_cursor_clip(None);
                // SAFETY: rebalances this thread's cursor display count after capture hid it.
                unsafe { ShowCursor(true) };
            }
            // Alt+Tab consumes the Alt release, so drop the held modifiers
            // rather than leaving them set for the rest of the session.
            state.key.on_focus_lost();
            LRESULT(0)
        }
        WM_MOUSEMOVE => {
            let x = f32::from(lo_word(lparam.0.cast_unsigned()).cast_signed());
            let y = f32::from(hi_word(lparam.0.cast_unsigned()).cast_signed());
            if !state.cursor_captured {
                // Track the cursor for UI hit-testing only. Camera-look deltas come from raw input
                // while captured (WM_INPUT below).
                state.mouse_x = x;
                state.mouse_y = y;
            }
            LRESULT(0)
        }
        WM_INPUT => {
            // Raw input for captured-cursor delta. The packet is read
            // straight into a `RAWINPUT` rather than a `Vec<u8>` that is
            // then cast: a byte vector carries no alignment guarantee, and
            // only mouse devices are registered, so a `RAWINPUT`-sized
            // destination always holds the whole packet.
            if state.cursor_captured {
                let mut raw = windows::Win32::UI::Input::RAWINPUT::default();
                let mut size =
                    u32::saturating_from(size_of::<windows::Win32::UI::Input::RAWINPUT>());
                let header_size =
                    u32::saturating_from(size_of::<windows::Win32::UI::Input::RAWINPUTHEADER>());
                // SAFETY: `lparam` is the WM_INPUT packet handle, and `raw` and `size` are live
                // locals; `size` caps the copy at one `RAWINPUT`.
                let copied = unsafe {
                    windows::Win32::UI::Input::GetRawInputData(
                        windows::Win32::UI::Input::HRAWINPUT(lparam.0 as _),
                        windows::Win32::UI::Input::RID_INPUT,
                        Some((&raw mut raw).cast::<std::ffi::c_void>()),
                        &raw mut size,
                        header_size,
                    )
                };
                if copied != u32::MAX
                    && raw.header.dwType == windows::Win32::UI::Input::RIM_TYPEMOUSE.0
                {
                    // SAFETY: the header says this is a mouse packet, so `mouse` is the union
                    // member the call wrote.
                    let mouse = unsafe { raw.data.mouse };
                    state.mouse_dx += mouse.lLastX as f32;
                    state.mouse_dy += mouse.lLastY as f32;
                }
            }
            LRESULT(0)
        }
        WM_LBUTTONDOWN => {
            if !state.cursor_captured {
                // In menu mode a click fires a UI action; capture is driven
                // by the active menu, not by clicking (mirrors metal/input.rs).
                if !state.menu_mode && state.recapture_on_click {
                    capture_cursor(hwnd, state);
                } else {
                    state.left_click_pending = true;
                    // Begin a held-button (UI drag) gesture.
                    state.left_button_down = true;
                }
            }
            LRESULT(0)
        }
        WM_RBUTTONDOWN => {
            // A right press is only a UI signal (context menus); it never
            // captures or recaptures the cursor, unlike WM_LBUTTONDOWN.
            if !state.cursor_captured {
                state.right_click_pending = true;
            }
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            // End any held-button (drag) gesture. Always cleared, even if the
            // press began while captured, so the flag can never stick across a
            // capture transition. Mirrors metal/input.rs.
            state.left_button_down = false;
            LRESULT(0)
        }
        WM_MOUSEWHEEL => {
            // Accumulate the wheel delta for scrollable UI while the cursor is
            // free. The high word of wParam is a signed multiple of
            // WHEEL_DELTA (120) per notch, positive when rotated away from the
            // user; normalize to notches and convert to a scroll_delta
            // increment (matching the Metal sign convention).
            if !state.cursor_captured {
                let raw = f32::from(hi_word(wparam.0).cast_signed());
                let notches = raw / WHEEL_DELTA as f32;
                state.scroll_delta += wheel_notches_to_scroll_delta(notches);
            }
            LRESULT(0)
        }
        _ => {
            // SAFETY: forwards every unhandled message unchanged to the default procedure.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
    }
}

// Build a fresh `WindowState` for `hwnd` at its default (uncaptured, windowed)
// state. Shared by fresh window creation and parked-window adoption.
#[expect(
    clippy::unnecessary_box_returns,
    reason = "the window procedure holds the state's address, so it lives on the heap"
)]
fn fresh_window_state(hwnd: HWND, width: i32, height: i32, title_bar: bool) -> Box<WindowState> {
    Box::new(WindowState {
        hwnd,
        title_bar,
        key: KeyState::default(),
        mouse_dx: 0.0,
        mouse_dy: 0.0,
        mouse_x: 0.0,
        mouse_y: 0.0,
        left_click_pending: false,
        left_button_down: false,
        right_click_pending: false,
        scroll_delta: 0.0,
        cursor_captured: false,
        recapture_on_click: false,
        ui_cursor_hidden: false,
        menu_mode: false,
        // The window is (re)adopted as a standard titled window; a persisted
        // Borderless / Fullscreen choice is applied later via set_window_mode.
        window_mode: WindowMode::Windowed,
        cursor_outside_window: false,
        menu_clip_active: false,
        closed: false,
        width,
        height,
    })
}

// Register raw mouse input for `hwnd` and point the wnd_proc at `win_state` via
// GWLP_USERDATA. The Box's heap allocation is stable across moves of the Box
// itself, so the stashed pointer stays valid for the window's lifetime. Shared
// by fresh creation and parked-window adoption (re-registering raw input on an
// already-registered HWND just re-sets the target, which is harmless).
fn install_window_state(hwnd: HWND, win_state: &mut WindowState) {
    let rid = windows::Win32::UI::Input::RAWINPUTDEVICE {
        usUsagePage: 0x01,
        usUsage: 0x02, // mouse
        dwFlags: windows::Win32::UI::Input::RIDEV_INPUTSINK,
        hwndTarget: hwnd,
    };
    // SAFETY: `rid` is a live local, and the element size passed alongside it is that local's own
    // type.
    let registered = unsafe {
        windows::Win32::UI::Input::RegisterRawInputDevices(
            &[rid],
            u32::saturating_from(size_of::<windows::Win32::UI::Input::RAWINPUTDEVICE>()),
        )
    };
    if let Err(e) = registered {
        tracing::warn!("raw mouse input is unavailable: {e}");
    }
    // SAFETY: the stored address is that of a `WindowState` held in a `Box` whose heap allocation
    // outlives the window, so `wnd_proc` can dereference it for as long as the window delivers
    // messages.
    unsafe {
        SetWindowLongPtrW(
            hwnd,
            GWLP_USERDATA,
            std::ptr::from_mut::<WindowState>(win_state) as isize,
        )
    };
}

// Adopt a window parked by a prior `WindowState::drop`, querying its client size
// for the rebuilt swapchain.
fn adopt_parked_window(hwnd: HWND, title_bar: bool) -> (HWND, Box<WindowState>) {
    let (width, height) = {
        let mut rect = RECT::default();
        // SAFETY: `hwnd` is the parked window's live handle, and `rect` is a live local the call
        // fills.
        if unsafe { GetClientRect(hwnd, &raw mut rect) }.is_ok() {
            (
                (rect.right - rect.left).max(1),
                (rect.bottom - rect.top).max(1),
            )
        } else {
            (1, 1)
        }
    };
    let mut win_state = fresh_window_state(hwnd, width, height, title_bar);
    install_window_state(hwnd, &mut win_state);
    (hwnd, win_state)
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "showing a new window is best effort"
)]
pub(crate) fn create_window(
    title: &str,
    width: u32,
    height: u32,
    title_bar: bool,
) -> Result<(HWND, Box<WindowState>), String> {
    concinnity_engine::window::policy::assert_windows_allowed("the Win32 window");

    // Reuse a window parked by a prior backend's drop (a live world swap)
    // rather than popping a new one, so a world reload keeps the same OS
    // window.
    if let Some(hwnd) = take_parked_window() {
        let (hwnd, state) = adopt_parked_window(hwnd, title_bar);
        // The adopted window carries the outgoing world's style, and the state
        // it is adopted into is Windowed. Restyle in place -- SWP_NOMOVE |
        // SWP_NOSIZE keeps the reposition-free reuse parking exists for -- so a
        // reload that flipped `title_bar` (or parked while borderless) lands on
        // the style the state claims.
        let style = isize::saturating_from(windowed_style(title_bar).0);
        // SAFETY: `hwnd` is the parked window's live handle, and the restyle borrows nothing else.
        unsafe { SetWindowLongPtrW(hwnd, GWL_STYLE, style) };
        // SAFETY: the same live handle; the frame-change flags only re-apply the new style.
        let restyled = unsafe {
            SetWindowPos(
                hwnd,
                None,
                0,
                0,
                0,
                0,
                placed(SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER),
            )
        };
        if let Err(e) = restyled {
            tracing::warn!("parked window restyle: SetWindowPos failed: {e}");
        }
        return Ok((hwnd, state));
    }

    let class_name: Vec<u16> = "ConcinnityWindow\0".encode_utf16().collect();
    let title_wide: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();

    // SAFETY: a query for this process's own module handle; it borrows nothing.
    let hinstance = unsafe { windows::Win32::System::LibraryLoader::GetModuleHandleW(None) }
        .map_err(|e| format!("GetModuleHandle: {e}"))?;

    let wc = WNDCLASSEXW {
        cbSize: u32::saturating_from(size_of::<WNDCLASSEXW>()),
        style: CS_HREDRAW | CS_VREDRAW,
        lpfnWndProc: Some(wnd_proc),
        hInstance: hinstance.into(),
        lpszClassName: windows::core::PCWSTR(class_name.as_ptr()),
        // SAFETY: loads a built-in system cursor named by a constant; it borrows nothing.
        hCursor: unsafe { LoadCursorW(None, IDC_ARROW).unwrap_or_default() },
        ..Default::default()
    };
    // SAFETY: `wc` and the NUL-terminated class-name buffer it points at are live for the call,
    // which copies the name into the process's class atom table.
    unsafe { RegisterClassExW(&raw const wc) };

    let style = windowed_style(title_bar);
    let mut rect = RECT {
        left: 0,
        top: 0,
        right: i32::saturating_from(width),
        bottom: i32::saturating_from(height),
    };
    // SAFETY: `rect` is a live local the call adjusts in place.
    unsafe { AdjustWindowRect(&raw mut rect, style, false) }.ok();

    // SAFETY: the window class was registered above, and the NUL-terminated class-name and title
    // buffers outlive the call.
    let hwnd = unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE::default(),
            windows::core::PCWSTR(class_name.as_ptr()),
            windows::core::PCWSTR(title_wide.as_ptr()),
            style,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(hinstance.into()),
            None,
        )
    }
    .map_err(|e| format!("CreateWindowExW: {e}"))?;

    if concinnity_engine::window::policy::opens_in_background() {
        // Shown under every other window and not activated, so the foreground
        // window keeps its place and the focus.
        // SAFETY: `hwnd` is the window just created and still owned here; showing it borrows nothing.
        let shown = unsafe {
            SetWindowPos(
                hwnd,
                Some(HWND_BOTTOM),
                0,
                0,
                0,
                0,
                SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
            )
        };
        if let Err(e) = shown {
            tracing::warn!("SetWindowPos failed: {e}");
        }
    } else {
        // SAFETY: `hwnd` is the window just created and still owned here; showing it borrows nothing.
        let _ = unsafe { ShowWindow(hwnd, SW_SHOW) };
        // SW_SHOW can leave the launching terminal or browser in front.
        bring_to_front(hwnd);
    }

    let mut win_state = fresh_window_state(
        hwnd,
        i32::saturating_from(width),
        i32::saturating_from(height),
        title_bar,
    );

    // Register for raw mouse input (the captured-cursor camera delta arrives
    // via WM_INPUT, not WM_MOUSEMOVE) and point the wnd_proc at the state.
    install_window_state(hwnd, &mut win_state);

    Ok((hwnd, win_state))
}

// Per-frame window service at the top of each frame: pump messages, refresh the
// UI cursor state, and converge the monitor's display mode, re-covering it when
// the mode changed under a fullscreen window. Returns whether the window closed.
pub(crate) fn frame_tick(
    state: &mut WindowState,
    display: &mut super::display_mode::FullscreenDisplayMode,
) -> bool {
    pump_messages();
    update_ui_cursor_confinement(state);
    let mode = state.window_mode;
    let fullscreen = matches!(mode, WindowMode::Fullscreen);
    if display.reconcile(state.hwnd, fullscreen) && !matches!(mode, WindowMode::Windowed) {
        set_window_mode(state, mode);
    }
    state.closed
}

// Drain the accumulated input into an `InputSnapshot`, shared by both
// backends' `take_input`. The mouse delta, pending click, and scroll are
// one-shot (reset here); the held-button flag persists until WM_LBUTTONUP and
// the keyboard one-shots are reset inside `KeyState::take`.
pub(crate) fn take_input_snapshot(state: &mut WindowState) -> InputSnapshot {
    let dx = state.mouse_dx;
    let dy = state.mouse_dy;
    let mx = state.mouse_x;
    let my = state.mouse_y;
    let lc = state.left_click_pending;
    let lbd = state.left_button_down;
    let rc = state.right_click_pending;
    let scroll = state.scroll_delta;
    state.mouse_dx = 0.0;
    state.mouse_dy = 0.0;
    state.left_click_pending = false;
    state.right_click_pending = false;
    state.scroll_delta = 0.0;
    state.key.take(MouseSnapshot {
        dx,
        dy,
        x: mx,
        y: my,
        left_click: lc,
        left_button_down: lbd,
        right_click: rc,
        scroll_delta: scroll,
    })
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "TranslateMessage reports whether it posted a character message, not an error"
)]
pub(crate) fn pump_messages() {
    let mut msg = MSG::default();
    // SAFETY: `msg` is a live local the pump fills.
    while unsafe { PeekMessageW(&raw mut msg, None, 0, 0, PM_REMOVE) }.as_bool() {
        // SAFETY: `msg` was just filled by `PeekMessageW` and is a live local.
        let _ = unsafe { TranslateMessage(&raw const msg) };
        // SAFETY: `msg` is still live. `DispatchMessageW` re-enters `wnd_proc`, which reaches its
        // own window's state through the per-window slot, not through anything borrowed here.
        unsafe { DispatchMessageW(&raw const msg) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The parked-window handoff (`WindowState::drop` parks while a `KeepWindow`
    // is held; the next `create_window` adopts) is what keeps a live world swap on one OS window
    // instead of popping a new one each edit. Exercise the pure slot logic; the
    // HWND is a fake handle since no real window is created here.
    #[test]
    fn park_then_take_round_trips_and_is_consumed_once() {
        // Clear any residue from a reused test thread first.
        let _ = take_parked_window();
        assert!(take_parked_window().is_none(), "empty when nothing parked");

        let fake = HWND(0x1234 as *mut core::ffi::c_void);
        assert!(park_window(fake).is_none(), "nothing was displaced");
        let taken = take_parked_window();
        assert_eq!(
            taken.map(|h| h.0 as usize),
            Some(0x1234),
            "the parked HWND is handed back to the next create_window"
        );
        assert!(
            take_parked_window().is_none(),
            "take consumes the parked window (a second create_window builds fresh)"
        );
    }

    #[test]
    fn parking_overwrites_the_previous_slot() {
        let _ = take_parked_window();
        let _ = park_window(HWND(0xAAAA as *mut core::ffi::c_void));
        let displaced = park_window(HWND(0xBBBB as *mut core::ffi::c_void));
        assert_eq!(
            displaced.map(|h| h.0 as usize),
            Some(0xAAAA),
            "the unadopted window is handed back to be destroyed"
        );
        assert_eq!(
            take_parked_window().map(|h| h.0 as usize),
            Some(0xBBBB),
            "only the most-recently parked window is adopted"
        );
    }

    #[test]
    fn keep_window_keeps_only_while_held_and_restores_on_nesting() {
        let keeping = || KEEPING.with(Cell::get);
        assert!(!keeping(), "dropped windows are destroyed by default");
        {
            let _outer = KeepWindow::hold();
            assert!(keeping());
            {
                let _inner = KeepWindow::hold();
                assert!(keeping());
            }
            assert!(keeping(), "an inner guard leaves the outer one keeping");
        }
        assert!(!keeping(), "releasing the guard stops keeping");
    }
}
