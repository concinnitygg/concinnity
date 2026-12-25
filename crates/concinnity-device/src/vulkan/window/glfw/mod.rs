//! GLFW window and input for the Vulkan backend on Linux. (On Windows the
//! backend uses the shared native Win32 layer instead -- see window/win32.rs;
//! this module is compiled only off-Windows.)
//!
//! Events fold into a `GlfwInput` between `window_closed()` calls;
//! `GraphicsSystem` drains it each step via `take_input()`.
//!
//! Cursor capture is enabled by `GraphicsSystem::init()` when a `Camera3D`
//! component is present. GLFW's `CursorDisabled` mode delivers raw relative
//! deltas directly via `CursorPos` events, so no manual warping is needed.

mod clipboard;
mod input;
mod placement;

use input::{Effect, GlfwInput};
use placement::{Frame, WindowedFrame};

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::WindowMode;
use concinnity_engine::input::snapshot::InputSnapshot;
use concinnity_engine::render::backend::WindowControl;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::window::clipboard::Clipboard;
use concinnity_engine::window::display_mode;
use concinnity_engine::window::display_mode::DisplayMode;

// Owns the GLFW library, the window and the event receiver. Every GLFW call
// stays on the thread that created it.
pub(crate) struct GlfwWindow {
    pub glfw: glfw::Glfw,
    pub window: glfw::PWindow,
    events: glfw::GlfwReceiver<(f64, glfw::WindowEvent)>,
    // The input since the last take, and whether the cursor is captured.
    input: GlfwInput,
    // Whether the OS cursor is hidden for an in-engine UI cursor while not
    // captured; GLFW's single cursor mode is computed from this and capture.
    ui_cursor_hidden: bool,
    // The current window mode. Tracked so the per-frame cursor confinement knows
    // whether to confine (Fullscreen) or hide the in-engine arrow on leave
    // (Windowed / Borderless). Seeded from the creation mode and kept in sync by
    // `set_window_mode`.
    window_mode: WindowMode,
    // Whether the real cursor has left the window content area while the cursor
    // is free (windowed / borderless). Recomputed each poll by
    // `update_ui_cursor_confinement`; the renderer hides the in-engine cursor
    // when set. False while captured or in fullscreen (which confines instead).
    cursor_outside_window: bool,
    // The primary monitor's video modes + desktop mode, enumerated once at
    // creation: the &self getters cannot take the &mut Glfw a live query
    // needs, and the hardware mode list does not change mid-session.
    display_modes: Vec<DisplayMode>,
    desktop_mode: Option<DisplayMode>,
    // The chosen fullscreen display mode, snapped to a real video mode. GLFW
    // restores the desktop mode itself on leaving fullscreen.
    desired_mode: Option<DisplayMode>,
    // The frame the window returns to windowed mode at.
    windowed: WindowedFrame,
}

// The (width, height, refresh Hz) of a GLFW video mode. GLFW reports 0 for an
// unknown refresh rate (e.g. Wayland), which is already DisplayMode's
// "unknown" convention.
fn display_mode_of(v: &glfw::VidMode) -> DisplayMode {
    DisplayMode {
        width: v.width,
        height: v.height,
        refresh_hz: v.refresh_rate,
    }
}

// SAFETY: GlfwWindow is only ever used on the thread that created it.
unsafe impl Send for GlfwWindow {}

impl GlfwWindow {
    // The window as the engine drives it.
    pub(crate) fn control(&self) -> &dyn WindowControl {
        self
    }

    pub(crate) fn control_mut(&mut self) -> &mut dyn WindowControl {
        self
    }

    // create a new glfw window with no opengl context (vulkan surface mode)
    pub(crate) fn new(
        title: &str,
        width: u32,
        height: u32,
        mode: WindowMode,
        resizable: bool,
        title_bar: bool,
    ) -> RenderResult<Self> {
        concinnity_engine::window::policy::assert_windows_allowed("the GLFW window");

        // No error callback: glfw-rs transmutes the code into an Error enum
        // that stops at GLFW 3.3, so a 3.4 code (PlatformUnavailable on a
        // headless host, FeatureUnavailable on Wayland) aborts the process.
        let mut glfw = glfw::init_no_callbacks().map_err(|e| {
            RenderError::Other(format!("glfw init: {e} (no window platform available?)"))
        })?;

        // Hints outlive a window, so an earlier one's never carry over.
        glfw.default_window_hints();
        glfw.window_hint(glfw::WindowHint::ClientApi(glfw::ClientApiHint::NoApi));
        glfw.window_hint(glfw::WindowHint::Resizable(resizable));
        // An undecorated window loses the whole frame, close button included:
        // X11/Wayland draw their controls in the title bar, unlike macOS where
        // the traffic lights float over the content and survive.
        glfw.window_hint(glfw::WindowHint::Decorated(title_bar));
        // A run in the background leaves the focus with the active window.
        let focus = !concinnity_engine::window::policy::opens_in_background();
        glfw.window_hint(glfw::WindowHint::Focused(focus));
        glfw.window_hint(glfw::WindowHint::FocusOnShow(focus));

        // The Resolution row's mode list, the desktop mode and the area a
        // window may take. Queried before the window exists so a fullscreen
        // creation never reports its own (possibly switched) mode as the
        // desktop mode.
        let (display_modes, desktop_mode, workarea) =
            glfw.with_primary_monitor(|_, monitor| match monitor {
                Some(m) => {
                    let (x, y, w, h) = m.get_workarea();
                    (
                        m.get_video_modes().iter().map(display_mode_of).collect(),
                        m.get_video_mode().map(|v| display_mode_of(&v)),
                        Some(Frame {
                            pos: (x, y),
                            size: (w, h),
                        }),
                    )
                }
                None => (Vec::new(), None, None),
            });

        let (mut window, events) = match mode {
            WindowMode::Windowed => glfw
                .create_window(width, height, title, glfw::WindowMode::Windowed)
                .ok_or_else(|| {
                    RenderError::Other("Failed to create GLFW window (windowed)".to_string())
                })?,

            WindowMode::Fullscreen => glfw.with_primary_monitor(|glfw, monitor| {
                let monitor =
                    monitor.ok_or_else(|| RenderError::Other("No primary monitor".to_string()))?;
                glfw.create_window(width, height, title, glfw::WindowMode::FullScreen(monitor))
                    .ok_or_else(|| {
                        RenderError::Other("Failed to create GLFW window (fullscreen)".to_string())
                    })
            })?,

            WindowMode::Borderless => glfw.with_primary_monitor(|glfw, monitor| {
                let monitor =
                    monitor.ok_or_else(|| RenderError::Other("No primary monitor".to_string()))?;
                let vid_mode = monitor.get_video_mode().ok_or_else(|| {
                    RenderError::Other("Could not query primary monitor video mode".to_string())
                })?;
                // Windowed fullscreen, as `set_window_mode` makes it.
                glfw.window_hint(glfw::WindowHint::AutoIconify(false));
                glfw.window_hint(glfw::WindowHint::RefreshRate(Some(vid_mode.refresh_rate)));
                glfw.create_window(
                    vid_mode.width,
                    vid_mode.height,
                    title,
                    glfw::WindowMode::FullScreen(monitor),
                )
                .ok_or_else(|| {
                    RenderError::Other("Failed to create GLFW window (borderless)".to_string())
                })
            })?,
        };

        // GLFW queues only the events polled for, so each one `GlfwInput::apply`
        // reads is turned on here.
        window.set_close_polling(true);
        window.set_key_polling(true);
        // Char events carry the layout-resolved glyph text fields type.
        window.set_char_polling(true);
        window.set_cursor_pos_polling(true);
        window.set_mouse_button_polling(true);
        window.set_scroll_polling(true);
        window.set_framebuffer_size_polling(true);

        Ok(Self {
            glfw,
            window,
            events,
            input: GlfwInput::default(),
            ui_cursor_hidden: false,
            window_mode: mode,
            cursor_outside_window: false,
            display_modes,
            desktop_mode,
            desired_mode: None,
            windowed: WindowedFrame::new(placement::centered((width, height), workarea)),
        })
    }

    // Push the cursor mode resolved from the two independent intents onto the
    // window. Centralized because GLFW exposes one mode enum where Metal /
    // DirectX keep two independent ref-counts.
    fn apply_cursor_mode(&mut self) {
        self.window.set_cursor_mode(placement::cursor_mode(
            self.input.captured(),
            self.ui_cursor_hidden,
        ));
    }

    fn capture_cursor(&mut self) {
        self.input.set_captured(true);
        self.apply_cursor_mode();
        // Raw motion bypasses pointer acceleration where the platform has it.
        if self.glfw.supports_raw_motion() {
            self.window.set_raw_mouse_motion(true);
        }
    }

    // Show the cursor and stop accumulating relative deltas; symmetric with
    // `capture_cursor`. Driven by `set_camera_capture` in menu mode.
    pub(crate) fn release_cursor(&mut self) {
        if !self.input.captured() {
            return;
        }
        self.input.set_captured(false);
        self.apply_cursor_mode();
    }

    // Per-poll UI cursor bookkeeping: report whether the cursor left the content
    // area, and confine it to the window in fullscreen. A no-op while captured.
    fn update_ui_cursor_confinement(&mut self) {
        if self.input.captured() {
            // GLFW's Disabled mode owns the OS cursor; nothing to confine.
            self.cursor_outside_window = false;
            return;
        }
        if matches!(self.window_mode, WindowMode::Fullscreen) {
            // Confine the cursor to the fullscreen window so a menu pointer cannot
            // wander onto another monitor.
            self.confine_fullscreen();
            self.cursor_outside_window = false;
            return;
        }
        // Windowed / borderless: the in-engine cursor shows only while the real
        // cursor is over the content area. GLFW_HOVERED is the OS-tracked signal
        // for that, so no manual bounds test is needed.
        self.cursor_outside_window = !self.window.is_hovered();
    }

    // GLFW cannot clip a free cursor, so warp it back into the content bounds each
    // poll while focused.
    fn confine_fullscreen(&mut self) {
        if !self.window.is_focused() {
            return;
        }
        if let Some((x, y)) =
            placement::confined(self.window.get_cursor_pos(), self.window.get_size())
        {
            self.window.set_cursor_pos(x, y);
        }
    }

    // The framebuffer size in pixels, the extent the swapchain is sized to.
    pub(crate) fn framebuffer_size(&self) -> (i32, i32) {
        self.window.get_framebuffer_size()
    }

    // Create the presentation surface for this window (GLFW picks the
    // platform's surface extension). `_entry` keeps the signature shared with
    // the Win32 window, which loads VK_KHR_win32_surface through it.
    pub(crate) fn create_surface(
        &mut self,
        _entry: &ash::Entry,
        instance: &ash::Instance,
    ) -> RenderResult<ash::vk::SurfaceKHR> {
        use ash::vk::Handle;
        let mut raw_surface: usize = 0;
        // SAFETY: `instance.handle()` is the live Vulkan instance and `raw_surface` is a live local
        // GLFW writes the surface handle into; the allocator argument is null.
        let result = unsafe {
            self.window.create_window_surface(
                usize::saturating_from(instance.handle().as_raw()) as *mut _,
                std::ptr::null(),
                (&raw mut raw_surface).cast::<*mut _>(),
            )
        };
        if result != 0 {
            Err(crate::vulkan::error::map_vk_result(
                ash::vk::Result::from_raw(result),
                "glfwCreateWindowSurface",
            ))
        } else {
            Ok(ash::vk::SurfaceKHR::from_raw(raw_surface as u64))
        }
    }

    // vulkan instance extensions required for surface creation on this platform
    pub(crate) fn required_instance_extensions(&self) -> Vec<String> {
        self.glfw
            .get_required_instance_extensions()
            .unwrap_or_default()
    }
}

impl WindowControl for GlfwWindow {
    fn clipboard(&mut self) -> Option<&mut dyn Clipboard> {
        Some(self)
    }

    // Hide the cursor and begin delivering relative mouse deltas via CursorPos
    // events. Should be called once after the window is shown, when a
    // Camera3D component is present.
    fn request_cursor_capture(&mut self) {
        self.capture_cursor();
    }

    // Hide or show the OS cursor for an in-engine UI cursor (e.g. a MainMenu),
    // without engaging camera capture. Edge-triggered: re-applies the combined
    // cursor mode only on a transition.
    fn set_ui_cursor_hidden(&mut self, hidden: bool) {
        if hidden == self.ui_cursor_hidden {
            return;
        }
        self.ui_cursor_hidden = hidden;
        self.apply_cursor_mode();
    }

    // A togglable menu coexists with a captured camera; see
    // `WindowControl::set_menu_mode`. `GlfwInput::apply` reads this to route
    // Escape to the ECS instead of releasing the cursor.
    fn set_menu_mode(&mut self, on: bool) {
        self.input.set_menu_mode(on);
    }

    // Edge-triggered capture: capture for camera control, release while a menu
    // is open. GraphicsSystem calls this each frame in menu mode.
    fn set_camera_capture(&mut self, capture: bool) {
        if capture == self.input.captured() {
            return;
        }
        if capture {
            self.capture_cursor();
        } else {
            self.release_cursor();
        }
    }

    // Whether the real cursor has left the window so the renderer should stop
    // drawing the in-engine UI cursor (windowed / borderless). Recomputed each
    // `window_closed`; false while captured or in fullscreen (which confines instead).
    fn cursor_outside_window(&self) -> bool {
        self.cursor_outside_window
    }

    fn window_minimized(&self) -> bool {
        self.window.is_iconified()
    }

    // Switch windowed / borderless / fullscreen. The size change makes the next
    // present return OUT_OF_DATE, which rebuilds the swapchain.
    fn set_window_mode(&mut self, mode: WindowMode) {
        // Leaving a mode-switched fullscreen: GLFW restores the desktop mode
        // as part of the switch away, so a borderless cover must size to the
        // cached desktop mode, not the (still-switched) current video mode.
        let leaving_switched_fullscreen =
            matches!(self.window_mode, WindowMode::Fullscreen) && self.desired_mode.is_some();
        let windowed = self.windowed.switch(
            self.window_mode,
            mode,
            Frame {
                pos: self.window.get_pos(),
                size: self.window.get_size(),
            },
        );
        // Record the mode so the per-frame cursor confinement can tell fullscreen
        // (confine) from windowed / borderless (hide the arrow on leave).
        self.window_mode = mode;
        // Disjoint field borrows so the with_primary_monitor closure can drive
        // the window while glfw is borrowed for the monitor lookup.
        let desired_mode = self.desired_mode;
        let desktop_mode = self.desktop_mode;
        let glfw = &mut self.glfw;
        let window = &mut self.window;
        match mode {
            WindowMode::Windowed => {
                window.set_decorated(true);
                let (x, y, w, h) = placement::windowed_frame(windowed);
                window.set_monitor(glfw::WindowMode::Windowed, x, y, w, h, None);
            }
            WindowMode::Borderless => {
                // GLFW's windowed fullscreen: bound to the monitor at its own
                // mode, so the window manager frees the window when it leaves,
                // and kept up when it loses focus.
                window.set_auto_iconify(false);
                glfw.with_primary_monitor(|_, monitor| {
                    let Some(m) = monitor else { return };
                    let current = m.get_video_mode().map(|v| display_mode_of(&v));
                    if let Some((w, h, hz)) = placement::borderless_mode(
                        leaving_switched_fullscreen,
                        desktop_mode,
                        current,
                    ) {
                        window.set_monitor(glfw::WindowMode::FullScreen(m), 0, 0, w, h, hz);
                    }
                });
            }
            WindowMode::Fullscreen => {
                window.set_auto_iconify(true);
                window.set_decorated(true);
                // GLFW holds the switched mode while fullscreen and restores
                // the desktop mode on leaving it.
                glfw.with_primary_monitor(|_, monitor| {
                    let Some(m) = monitor else { return };
                    let current = m.get_video_mode().map(|v| display_mode_of(&v));
                    if let Some((w, h, hz)) = placement::fullscreen_mode(desired_mode, current) {
                        window.set_monitor(glfw::WindowMode::FullScreen(m), 0, 0, w, h, hz);
                    }
                });
            }
        }
    }

    // The display modes of the primary monitor (enumerated at creation),
    // feeding the Resolution settings row; the caller dedups + sorts.
    fn display_modes(&self) -> Vec<DisplayMode> {
        self.display_modes.clone()
    }

    // The desktop mode of the primary monitor (captured at creation, before
    // any fullscreen switch): what the Resolution row shows before the user
    // ever picks a mode.
    fn current_display_mode(&self) -> Option<DisplayMode> {
        self.desktop_mode
    }

    // Remember the fullscreen display mode, snapped to one the monitor has (a stale
    // choice from another display is ignored). Applies now when fullscreen.
    fn set_display_mode(&mut self, mode: DisplayMode) {
        let Some(idx) = display_mode::best_native_index(&self.display_modes, mode) else {
            tracing::warn!(
                "display has no {}x{} mode; keeping the current mode",
                mode.width,
                mode.height
            );
            return;
        };
        let snapped = self.display_modes[idx];
        if self.desired_mode == Some(snapped) {
            return;
        }
        self.desired_mode = Some(snapped);
        if matches!(self.window_mode, WindowMode::Fullscreen) {
            self.set_window_mode(WindowMode::Fullscreen);
        }
    }

    fn set_title(&mut self, title: &str) {
        self.window.set_title(title);
    }

    fn set_resizable(&mut self, resizable: bool) {
        self.window.set_resizable(resizable);
    }

    // Resize the window in windowed mode; in fullscreen GLFW would change the
    // display mode instead. The framebuffer-size change triggers a swapchain
    // rebuild via OUT_OF_DATE.
    fn set_window_size(&mut self, width: u32, height: u32) {
        if self.window_mode != WindowMode::Windowed {
            return;
        }
        self.window
            .set_size(i32::saturating_from(width), i32::saturating_from(height));
    }

    // Drain all pending GLFW events, update input state, and return true if
    // the window should close. Key state is tracked as a running bitmask;
    // cursor deltas are accumulated so no delta is lost between poll calls.
    fn window_closed(&mut self) -> bool {
        self.glfw.poll_events();
        let mut should_close = self.window.should_close();

        let mut released = false;
        for (_, event) in glfw::flush_messages(&self.events) {
            match self.input.apply(&event) {
                Effect::None => {}
                Effect::Close => should_close = true,
                Effect::ReleaseCursor => released = true,
            }
        }
        if released {
            self.apply_cursor_mode();
        }

        // After draining this call's events, refresh the in-engine cursor's
        // window-exit / fullscreen-confinement state (mirrors the AppKit window's
        // `pump_ns_events`). GraphicsSystem reads `cursor_outside_window` later
        // this same frame.
        self.update_ui_cursor_confinement();

        should_close
    }

    fn take_input(&mut self) -> InputSnapshot {
        self.input.take()
    }

    // The overlay coordinate space: GLFW window coordinates, the same units
    // `CursorPos` reports the cursor in. Equal to `framebuffer_size` on an
    // unscaled surface; smaller by the content scale on hi-DPI Wayland.
    fn logical_size(&self) -> (f32, f32) {
        let (w, h) = self.window.get_size();
        (w as f32, h as f32)
    }
}
