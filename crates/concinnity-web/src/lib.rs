//! concinnity-web: the player that runs a cooked application in a web browser.
//!
//! The page fetches the application's blob files, hands them over, and calls
//! [`Player::frame`] once per animation frame, so the browser owns the loop
//! and the engine never blocks it. Built for `wasm32-unknown-unknown`, where
//! the JavaScript bindings come in; on any other target the player still
//! builds, so its logic is tested like the rest of the engine.

mod cap;
mod player;

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub mod bindings;

pub use player::{Player, PlayerError};
