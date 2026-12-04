//! The DOM listeners that feed a canvas's input, and the pointer lock and
//! fullscreen they and the frame ask the page for.

use std::cell::RefCell;
use std::rc::Rc;

use wasm_bindgen::closure::Closure;
use wasm_bindgen::prelude::wasm_bindgen;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    AddEventListenerOptions, Element, EventTarget, HtmlCanvasElement, KeyboardEvent, MouseEvent,
    PointerEvent, WheelEvent,
};

use super::fullscreen::FullscreenRequest;
use super::input::{DomInput, LockRequest, Mods, Response, WebInput, is_auxiliary};

// An element's requests as browsers define them now: each returns a promise
// (or, in an older browser, nothing) that a refusal rejects.
#[wasm_bindgen]
extern "C" {
    type Requesting;

    // Both throw where the browser lacks them (iPhone Safari).
    #[wasm_bindgen(method, catch, js_name = requestPointerLock)]
    fn request_pointer_lock(this: &Requesting) -> Result<JsValue, JsValue>;

    #[wasm_bindgen(method, catch, js_name = requestFullscreen)]
    fn request_fullscreen(this: &Requesting) -> Result<JsValue, JsValue>;
}

fn requesting(canvas: &HtmlCanvasElement) -> &Requesting {
    canvas.unchecked_ref()
}

// A mouse event's position and motion as the fractional CSS pixels browsers
// report, where web-sys rounds them to whole ones.
#[wasm_bindgen]
extern "C" {
    type PointerCoords;

    #[wasm_bindgen(method, getter, js_name = offsetX)]
    fn offset_x(this: &PointerCoords) -> f64;

    #[wasm_bindgen(method, getter, js_name = offsetY)]
    fn offset_y(this: &PointerCoords) -> f64;

    #[wasm_bindgen(method, getter, js_name = movementX)]
    fn movement_x(this: &PointerCoords) -> f64;

    #[wasm_bindgen(method, getter, js_name = movementY)]
    fn movement_y(this: &PointerCoords) -> f64;
}

// A wheel event's legacy notch-counting delta, which web-sys leaves out.
#[wasm_bindgen]
extern "C" {
    type LegacyWheel;

    #[wasm_bindgen(method, getter, js_name = wheelDeltaY)]
    fn wheel_delta_y(this: &LegacyWheel) -> Option<f64>;
}

fn offset(event: &MouseEvent) -> (f64, f64) {
    let coords: &PointerCoords = event.unchecked_ref();
    (coords.offset_x(), coords.offset_y())
}

fn movement(event: &MouseEvent) -> (f64, f64) {
    let coords: &PointerCoords = event.unchecked_ref();
    (coords.movement_x(), coords.movement_y())
}

type Handler = Closure<dyn FnMut(web_sys::Event)>;

/// The listeners a canvas's input is fed through, removed when dropped, which
/// also gives back a pointer lock or fullscreen the canvas still holds.
pub(super) struct Listeners {
    canvas: HtmlCanvasElement,
    attached: Vec<(EventTarget, &'static str, Handler)>,
}

impl Drop for Listeners {
    fn drop(&mut self) {
        if let Some(document) = self.canvas.owner_document() {
            if holds_lock(&self.canvas) {
                document.exit_pointer_lock();
            }
            if fills_screen(&self.canvas) {
                document.exit_fullscreen();
            }
        }
        for (target, kind, handler) in &self.attached {
            let removed =
                target.remove_event_listener_with_callback(kind, handler.as_ref().unchecked_ref());
            if let Err(e) = removed {
                tracing::debug!("WebGPU: could not stop listening for {kind}: {e:?}");
            }
        }
    }
}

/// Make `request` of the page: lock the pointer to `canvas`, or let it go.
/// The browser answers with a `pointerlockchange` or `pointerlockerror`,
/// except where it has no pointer lock, when this tells `input` the request
/// was refused.
pub(super) fn request_lock(
    canvas: &HtmlCanvasElement,
    input: &RefCell<WebInput>,
    request: LockRequest,
) {
    match request {
        LockRequest::Lock => match requesting(canvas).request_pointer_lock() {
            // A refusal also arrives as `pointerlockerror`, which the input acts on.
            Ok(returned) => settle_quietly("pointer lock", returned),
            Err(e) => {
                tracing::debug!("WebGPU: could not request the pointer lock: {e:?}");
                if let Ok(mut input) = input.try_borrow_mut() {
                    input.apply(DomInput::LockRefused);
                }
            }
        },
        LockRequest::Unlock => {
            if let Some(document) = canvas.owner_document() {
                document.exit_pointer_lock();
            }
        }
    }
}

/// Make `request` of the page: fill the screen with `canvas`, which a browser
/// allows only shortly after a user gesture, or stop filling it.
pub(super) fn change_fullscreen(canvas: &HtmlCanvasElement, request: FullscreenRequest) {
    match request {
        FullscreenRequest::Enter => match requesting(canvas).request_fullscreen() {
            Ok(returned) => settle_quietly("fullscreen", returned),
            Err(e) => tracing::debug!("WebGPU: could not request fullscreen: {e:?}"),
        },
        FullscreenRequest::Exit => {
            if fills_screen(canvas)
                && let Some(document) = canvas.owner_document()
            {
                document.exit_fullscreen();
            }
        }
    }
}

// Let a request's promise settle without an unhandled refusal on the console.
fn settle_quietly(what: &'static str, returned: JsValue) {
    if let Ok(promise) = returned.dyn_into::<js_sys::Promise>() {
        js_sys::futures::spawn_local(async move {
            if let Err(e) = js_sys::futures::JsFuture::from(promise).await {
                tracing::debug!("WebGPU: the browser refused {what}: {e:?}");
            }
        });
    }
}

/// Listen on `canvas` and its document, feeding `input`. The canvas is made
/// focusable, so it receives the keyboard, and takes the focus; a touch on it
/// neither scrolls nor zooms the page unless the page says otherwise.
pub(super) fn listen(canvas: &HtmlCanvasElement, input: &Rc<RefCell<WebInput>>) -> Listeners {
    let mut listeners = Listeners {
        canvas: canvas.clone(),
        attached: Vec::new(),
    };
    if !canvas.has_attribute("tabindex") {
        canvas.set_tab_index(0);
    }
    keep_touch(canvas);

    listeners.on(canvas, "keydown", input, |event, input| {
        let event = event.dyn_ref::<KeyboardEvent>()?;
        let (code, key) = (event.code(), event.key());
        Some(input.apply(DomInput::KeyDown {
            code: &code,
            key: &key,
            mods: key_mods(event),
            repeat: event.repeat(),
            composing: event.is_composing(),
        }))
    });
    listeners.on(canvas, "keyup", input, |event, input| {
        let code = event.dyn_ref::<KeyboardEvent>()?.code();
        Some(input.apply(DomInput::KeyUp { code: &code }))
    });
    listeners.on(canvas, "pointermove", input, |event, input| {
        let event = event.dyn_ref::<MouseEvent>()?;
        Some(input.apply(DomInput::Move {
            offset: offset(event),
            movement: movement(event),
            button: event.button(),
            buttons: event.buttons(),
        }))
    });
    let target = canvas.clone();
    listeners.on(canvas, "pointerdown", input, move |event, input| {
        let event = event.dyn_ref::<PointerEvent>()?;
        // A drag that leaves the canvas still ends on it.
        if !holds_lock(&target)
            && let Err(e) = target.set_pointer_capture(event.pointer_id())
        {
            tracing::debug!("WebGPU: could not capture the pointer's drag: {e:?}");
        }
        Some(input.apply(DomInput::ButtonDown {
            button: event.button(),
            offset: offset(event),
            mouse: event.pointer_type() == "mouse",
        }))
    });
    for kind in ["pointerup", "pointercancel"] {
        listeners.on(canvas, kind, input, move |event, input| {
            let event = event.dyn_ref::<PointerEvent>()?;
            Some(input.apply(DomInput::ButtonUp {
                buttons: event.buttons(),
                touch_gesture: kind == "pointerup" && event.pointer_type() != "mouse",
            }))
        });
    }
    for (kind, over) in [("pointerenter", true), ("pointerleave", false)] {
        listeners.on(canvas, kind, input, move |_, input| {
            Some(input.apply(DomInput::Hover(over)))
        });
    }
    listeners.on(canvas, "blur", input, |_, input| {
        Some(input.apply(DomInput::Blur))
    });
    listeners.on(canvas, "wheel", input, |event, input| {
        let event = event.dyn_ref::<WheelEvent>()?;
        // The mode is read first: Firefox then reports a notched wheel in
        // lines rather than converting it to pixels.
        let mode = event.delta_mode();
        let legacy: &LegacyWheel = event.unchecked_ref();
        Some(input.apply(DomInput::Wheel {
            delta_y: event.delta_y(),
            mode,
            legacy_delta_y: legacy.wheel_delta_y(),
            ctrl: event.ctrl_key(),
        }))
    });
    // The secondary button is the engine's, not the browser's context menu,
    // and the auxiliary buttons neither scroll nor navigate the page.
    listeners.add(canvas, "contextmenu", |event: web_sys::Event| {
        event.prevent_default();
    });
    for kind in ["mousedown", "mouseup"] {
        listeners.add(canvas, kind, |event: web_sys::Event| {
            if event
                .dyn_ref::<MouseEvent>()
                .is_some_and(|event| is_auxiliary(event.button()))
            {
                event.prevent_default();
            }
        });
    }

    if let Some(document) = canvas.owner_document() {
        let target = canvas.clone();
        listeners.on(&document, "pointerlockchange", input, move |_, input| {
            Some(input.apply(DomInput::LockChanged(holds_lock(&target))))
        });
        listeners.on(&document, "pointerlockerror", input, |_, input| {
            Some(input.apply(DomInput::LockRefused))
        });
        let target = canvas.clone();
        listeners.on(&document, "fullscreenchange", input, move |_, input| {
            Some(input.apply(DomInput::FullscreenChanged(fills_screen(&target))))
        });
    }
    if let Err(e) = canvas.focus() {
        tracing::debug!("WebGPU: could not focus the canvas: {e:?}");
    }
    listeners
}

impl Listeners {
    // Feed `input` from `kind` events on `target`. `apply` reads the event into
    // the input; its response is acted on after the borrow ends, since a lock
    // request can dispatch events of its own.
    fn on(
        &mut self,
        target: &EventTarget,
        kind: &'static str,
        input: &Rc<RefCell<WebInput>>,
        apply: impl Fn(&web_sys::Event, &mut WebInput) -> Option<Response> + 'static,
    ) {
        let input = Rc::clone(input);
        let canvas = self.canvas.clone();
        self.add(target, kind, move |event: web_sys::Event| {
            let response = match input.try_borrow_mut() {
                Ok(mut state) => apply(&event, &mut state),
                Err(_) => None,
            };
            let Some(response) = response else {
                return;
            };
            if response.prevent_default {
                event.prevent_default();
            }
            if let Some(request) = response.lock {
                request_lock(&canvas, &input, request);
            }
            if let Some(request) = response.fullscreen {
                change_fullscreen(&canvas, request);
            }
        });
    }

    // Listen without `passive`, so a listener can keep the browser's own
    // action from happening (a wheel's page scroll among them).
    fn add(
        &mut self,
        target: &EventTarget,
        kind: &'static str,
        handler: impl FnMut(web_sys::Event) + 'static,
    ) {
        let handler: Handler = Closure::new(handler);
        let options = AddEventListenerOptions::new();
        options.set_passive(false);
        let added = target.add_event_listener_with_callback_and_add_event_listener_options(
            kind,
            handler.as_ref().unchecked_ref(),
            &options,
        );
        match added {
            Ok(()) => self.attached.push((target.clone(), kind, handler)),
            Err(e) => tracing::warn!("WebGPU: could not listen for {kind}: {e:?}"),
        }
    }
}

// Whether `canvas` fills the screen.
fn fills_screen(canvas: &HtmlCanvasElement) -> bool {
    let element: &Element = canvas;
    canvas
        .owner_document()
        .and_then(|document| document.fullscreen_element())
        .is_some_and(|full| full == *element)
}

// Keep touches on `canvas` from scrolling or zooming the page, unless the
// page's own style already decides what they do.
fn keep_touch(canvas: &HtmlCanvasElement) {
    let decided = web_sys::window()
        .and_then(|window| window.get_computed_style(canvas).ok().flatten())
        .and_then(|style| style.get_property_value("touch-action").ok())
        .is_some_and(|action| !action.is_empty() && action != "auto");
    if !decided && let Err(e) = canvas.style().set_property("touch-action", "none") {
        tracing::debug!("WebGPU: could not keep touches on the canvas: {e:?}");
    }
}

// Whether `canvas` holds the page's pointer lock.
fn holds_lock(canvas: &HtmlCanvasElement) -> bool {
    let element: &Element = canvas;
    canvas
        .owner_document()
        .and_then(|document| document.pointer_lock_element())
        .is_some_and(|locked| locked == *element)
}

fn key_mods(event: &KeyboardEvent) -> Mods {
    Mods {
        shift: event.shift_key(),
        ctrl: event.ctrl_key(),
        alt: event.alt_key(),
        meta: event.meta_key(),
    }
}
