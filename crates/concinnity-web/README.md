# concinnity-web

The player that runs a cooked Concinnity application in a web browser over
WebGPU. `concinnity export --platform web` bundles it beside the app's `data/`
into a static site, and `concinnity run --platform web` serves one locally.

The export takes the player from a `web-player` folder beside the `concinnity`
executable. In a checkout, build it there:

```bash
cargo rustc -p concinnity-web --target wasm32-unknown-unknown --crate-type cdylib
wasm-bindgen --target web --out-dir target/debug/web-player target/wasm32-unknown-unknown/debug/concinnity_web.wasm
cp crates/concinnity-web/web/index.html crates/concinnity-web/web/player.js target/debug/web-player/
```

The `wasm-bindgen` CLI must match the version `Cargo.lock` pins.

Applications with a 3D scene are not supported yet. Audio starts after the
first click, key press or tap, and settings and saves go to local storage.
