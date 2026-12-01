//! The JavaScript face of the player, for the page's loader script.

use wasm_bindgen::prelude::*;

use crate::player::Player;

// Route logs and panics to the browser console as soon as the module loads,
// before anything can fail.
#[wasm_bindgen(start)]
fn init() {
    concinnity_runtime::install_logging(false);
    concinnity_runtime::crash::install(None);
}

/// How many blob files the application whose primary blob is `primary`
/// spans, counting the primary: how many `data/N` files to fetch.
///
/// # Errors
///
/// Returns an error if `primary` is not a primary blob.
#[wasm_bindgen(js_name = blobsSpanned)]
pub fn blobs_spanned(primary: &[u8]) -> Result<u32, JsError> {
    concinnity_host::store::blob::blobs_spanned(primary).map_err(|e| JsError::new(&e.to_string()))
}

/// An application in the page: given its blob files, started, then stepped
/// once per animation frame.
#[wasm_bindgen(js_name = Player)]
#[derive(Default)]
pub struct WebPlayer {
    blobs: Vec<Vec<u8>>,
    player: Option<Player>,
}

#[wasm_bindgen(js_class = Player)]
impl WebPlayer {
    /// A player holding no blobs yet.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Hand over the next blob file: blob 0 first, then each overflow blob in
    /// order.
    #[wasm_bindgen(js_name = addBlob)]
    pub fn add_blob(&mut self, bytes: Vec<u8>) {
        self.blobs.push(bytes);
    }

    /// Load the blobs handed over and start the world.
    ///
    /// # Errors
    ///
    /// Returns an error if the blobs do not load or the world does not start.
    pub fn start(&mut self) -> Result<(), JsError> {
        let blobs = std::mem::take(&mut self.blobs);
        let player = Player::start(blobs).map_err(|e| JsError::new(&e.to_string()))?;
        self.player = Some(player);
        Ok(())
    }

    /// Advance the world for the animation frame at `now_ms`. Returns whether
    /// it is still running; false before it starts.
    pub fn frame(&mut self, now_ms: f64) -> bool {
        self.player
            .as_mut()
            .is_some_and(|player| player.frame(now_ms))
    }

    /// How many times the world has stepped, for a page that shows or checks
    /// progress.
    pub fn steps(&self) -> f64 {
        self.player
            .as_ref()
            .map_or(0.0, |player| player.steps() as f64)
    }
}
