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
data/shaders
```

`player.js` fetches the blob files and the shipped shaders, asks the browser
for a WebGPU device for the page's canvas, starts the world and steps it once
per animation frame. It draws applications without a 3D scene; one with a
scene refuses to start. Without WebGPU, applications that draw nothing still
run.
