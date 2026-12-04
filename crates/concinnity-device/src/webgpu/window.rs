//! The canvas a page draws into: the surface a frame presents to, and the
//! engine's window, whose logical units are the canvas's CSS pixels. Its
//! input comes from the canvas's DOM events, and fullscreen is the canvas
//! filling the screen.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use concinnity_core::math::narrow_f32;
use concinnity_engine::components::WindowMode;
use concinnity_engine::input::snapshot::InputSnapshot;
use concinnity_engine::render::backend::WindowControl;
use web_sys::HtmlCanvasElement;

use super::canvas_layout;
use super::events::{self, Listeners};
use super::input::{self, WebInput};

/// A canvas and the surface on it.
pub(super) struct Canvas {
    element: HtmlCanvasElement,
    pub(super) surface: wgpu::Surface<'static>,
    window: Option<web_sys::Window>,
    // The content box in CSS pixels, as the layout at `measured` resolved it:
    // the drawing buffer fills the content box alone.
    content: Cell<(f64, f64)>,
    // The client size `content` was measured at. A layout change shows as a
    // new client size, which measures the canvas again, so a steady frame reads
    // no style.
    measured: Cell<Option<(i32, i32)>>,
    input: Rc<RefCell<WebInput>>,
    ui_cursor_hidden: bool,
    // Taken off the page with the canvas.
    _listeners: Listeners,
}

impl Canvas {
    pub(super) fn new(element: HtmlCanvasElement, surface: wgpu::Surface<'static>) -> Self {
        let window = web_sys::window();
        let platform = window
            .as_ref()
            .and_then(|window| window.navigator().platform().ok())
            .unwrap_or_default();
        let input = Rc::new(RefCell::new(WebInput::new(input::meta_is_command(
            &platform,
        ))));
        let listeners = events::listen(&element, &input);
        Self {
            element,
            surface,
            window,
            content: Cell::new((0.0, 0.0)),
            measured: Cell::new(None),
            input,
            ui_cursor_hidden: false,
            _listeners: listeners,
        }
    }

    /// The browser's user agent, or nothing outside a window.
    pub(super) fn user_agent(&self) -> String {
        self.window
            .as_ref()
            .and_then(|window| window.navigator().user_agent().ok())
            .unwrap_or_default()
    }

    // Change the input's state, unless a listener is changing it right now.
    fn with_input<T>(&self, change: impl FnOnce(&mut WebInput) -> T) -> Option<T> {
        self.input
            .try_borrow_mut()
            .ok()
            .map(|mut input| change(&mut input))
    }

    fn client_size(&self) -> (i32, i32) {
        (self.element.client_width(), self.element.client_height())
    }

    // The computed style, which gives laid-out lengths only once the canvas is
    // laid out.
    fn computed_style(&self) -> Option<web_sys::CssStyleDeclaration> {
        self.window
            .as_ref()
            .and_then(|window| window.get_computed_style(&self.element).ok().flatten())
    }

    // The content box as the layout resolved it, to the fraction of a pixel,
    // and where it starts inside the padding edge.
    fn measure_content(&self) -> ((f64, f64), (f64, f64)) {
        let Some(style) = self.computed_style() else {
            return ((0.0, 0.0), (0.0, 0.0));
        };
        let length = |property: &str| {
            style
                .get_property_value(property)
                .map_or(0.0, |value| canvas_layout::css_pixels(&value))
        };
        let border_box = style
            .get_property_value("box-sizing")
            .is_ok_and(|sizing| sizing == "border-box");
        let insets = (
            length("padding-left")
                + length("padding-right")
                + length("border-left-width")
                + length("border-right-width"),
            length("padding-top")
                + length("padding-bottom")
                + length("border-top-width")
                + length("border-bottom-width"),
        );
        let size =
            canvas_layout::content_box((length("width"), length("height")), border_box, insets);
        ((length("padding-left"), length("padding-top")), size)
    }

    // The content box in CSS pixels, measured again when the layout changed,
    // or `None` while the canvas shows nothing (hidden, not yet in the page,
    // or all padding).
    fn content(&self) -> Option<(f64, f64)> {
        let client = self.client_size();
        if client.0 <= 0 || client.1 <= 0 {
            return None;
        }
        if self.measured.get() != Some(client) {
            self.pin_unsized();
            let (origin, content) = self.measure_content();
            self.content.set(content);
            if self
                .with_input(|input| input.set_content(origin, content.1))
                .is_some()
            {
                self.measured.set(Some(self.client_size()));
            }
        }
        let content = self.content.get();
        (content.0 > 0.0 && content.1 > 0.0).then_some(content)
    }

    /// The drawing buffer the canvas needs to show every device pixel its
    /// content covers, within `max` texels on each side, or `None` while it
    /// shows nothing.
    pub(super) fn fit(&self, max: u32) -> Option<(u32, u32)> {
        let ratio = self
            .window
            .as_ref()
            .map_or(1.0, web_sys::Window::device_pixel_ratio);
        canvas_layout::drawing_size(self.content()?, ratio, max)
    }

    // A canvas axis the page gave no size of its own is laid out at its drawing
    // buffer's size, so sizing the buffer to it would grow it every frame. Each
    // such axis keeps the size it is laid out at, written as its CSS size. A
    // layout can start following the buffer later (a constraint a resize
    // lifts), so every new size checks again.
    fn pin_unsized(&self) {
        let element = &self.element;
        // Doubled rather than nudged, so a canvas scaled down still moves by
        // whole CSS pixels.
        let (width, height) = (element.width(), element.height());
        let (client_width, client_height) = self.client_size();
        element.set_width(width.saturating_mul(2).max(2));
        let follows_width = element.client_width() != client_width;
        element.set_width(width);
        element.set_height(height.saturating_mul(2).max(2));
        let follows_height = element.client_height() != client_height;
        element.set_height(height);
        if !follows_width && !follows_height {
            return;
        }

        let Some(computed) = self.computed_style() else {
            return;
        };
        let inline = element.style();
        for property in canvas_layout::axes_to_pin(follows_width, follows_height) {
            let pinned = computed
                .get_property_value(property)
                .and_then(|used| inline.set_property(property, &used));
            if let Err(e) = pinned {
                tracing::warn!("WebGPU: could not fix the canvas's {property}: {e:?}");
            }
        }
    }
}

impl WindowControl for Canvas {
    // A page is closed by leaving it, which ends the run with it. Each frame
    // asks the page for the pointer lock the engine wants.
    fn window_closed(&mut self) -> bool {
        if let Some(request) = self.with_input(WebInput::frame_request).flatten() {
            events::request_lock(&self.element, &self.input, request);
        }
        false
    }

    fn take_input(&mut self) -> InputSnapshot {
        self.with_input(WebInput::take).unwrap_or_default()
    }

    fn request_cursor_capture(&mut self) {
        self.with_input(WebInput::request_capture);
    }

    fn set_menu_mode(&mut self, on: bool) {
        self.with_input(|input| input.set_menu_mode(on));
    }

    fn set_camera_capture(&mut self, capture: bool) {
        self.with_input(|input| input.set_camera_capture(capture));
    }

    fn set_ui_cursor_hidden(&mut self, hidden: bool) {
        if hidden == self.ui_cursor_hidden {
            return;
        }
        self.ui_cursor_hidden = hidden;
        let cursor = if hidden { "none" } else { "" };
        if let Err(e) = self.element.style().set_property("cursor", cursor) {
            tracing::warn!("WebGPU: could not set the canvas's cursor: {e:?}");
        }
    }

    fn cursor_outside_window(&self) -> bool {
        self.input
            .try_borrow()
            .is_ok_and(|input| input.cursor_outside())
    }

    // Fullscreen and borderless both fill the screen with the canvas. The
    // browser allows it only shortly after a user gesture, such as the click
    // that chose the mode; one it refuses waits for the next click or key.
    fn set_window_mode(&mut self, mode: WindowMode) {
        let wanted = !matches!(mode, WindowMode::Windowed);
        if let Some(request) = self
            .with_input(|input| input.set_fullscreen(wanted))
            .flatten()
        {
            events::change_fullscreen(&self.element, request);
        }
    }

    fn logical_size(&self) -> (f32, f32) {
        self.content().map_or((0.0, 0.0), |(width, height)| {
            (narrow_f32(width), narrow_f32(height))
        })
    }

    fn window_minimized(&self) -> bool {
        self.content().is_none()
    }
}
