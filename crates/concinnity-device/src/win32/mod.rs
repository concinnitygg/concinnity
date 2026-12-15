// Native Win32 windowing, input, and display-mode switching, shared by every
// backend that renders into an HWND on Windows: DirectX always, and Vulkan
// (via vulkan/window/win32.rs) instead of GLFW, so the two backends get one
// window/input implementation with identical behavior. GLFW remains the
// windowing layer on Linux only.

pub(crate) mod chrome;
pub(crate) mod clipboard;
pub(crate) mod display_mode;
mod foreground;
pub(crate) mod input;
pub(crate) mod platform_window;
pub(crate) mod window;
