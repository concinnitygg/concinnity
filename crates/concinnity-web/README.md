# concinnity-web

The player that runs a cooked Concinnity application in a web browser. It
builds for `wasm32-unknown-unknown`, as a library only, so a native workspace
build does not link a browser module it has no use for.

To build the module and the JavaScript that loads it:

```bash
cargo rustc -p concinnity-web --target wasm32-unknown-unknown --crate-type cdylib
wasm-bindgen --target web --out-dir out target/wasm32-unknown-unknown/debug/concinnity_web.wasm
```

The `wasm-bindgen` CLI must be the exact version `Cargo.lock` pins for the
`wasm-bindgen` crate, or the module and its bindings disagree.

A page served from a folder holding the application's `data/` loads
`web/index.html` and `web/player.js` beside what `wasm-bindgen` writes:

```text
index.html
player.js
concinnity_web.js
concinnity_web_bg.wasm
data/0
data/1 ...
```

`player.js` fetches the blob files, starts the world and steps it once per
animation frame. The player has no renderer, so it runs applications that run
headless: ones whose `AppConfig` asks for it, and ones with nothing to draw.
