# concinnity-web

The player that runs a cooked Concinnity application in a web browser. It
builds for `wasm32-unknown-unknown`, as a library only, so a native workspace
build does not link a browser module it has no use for.

`concinnity export --platform web` bundles the player beside an application's
`data/` into a folder any static web server can host, and
`concinnity run --platform web` exports and serves one on this machine. The
export takes the player from a `web-player` folder beside the `concinnity`
executable, holding the module, the JavaScript that loads it, and the page. In a
checkout, build it there:

```bash
cargo rustc -p concinnity-web --target wasm32-unknown-unknown --crate-type cdylib
wasm-bindgen --target web --out-dir target/debug/web-player target/wasm32-unknown-unknown/debug/concinnity_web.wasm
cp crates/concinnity-web/web/index.html crates/concinnity-web/web/player.js target/debug/web-player/
```

The `wasm-bindgen` CLI must be the exact version `Cargo.lock` pins for the
`wasm-bindgen` crate, or the module and its bindings disagree.

An exported folder holds:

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

The canvas takes the keyboard focus and the mouse, touch and wheel input over
it. A world that captures the cursor locks the pointer to the canvas, and
fullscreen fills the screen with it; a browser allows either only shortly
after a click or key press, so a lock it refused waits for the next click into
the canvas. A gamepad appears once one of its buttons is pressed.

Sound plays through Web Audio. A browser holds a page's audio until the page
has had a click, key press or tap, so a world is silent until the first one.

A web export stores every texture the scene samples square at 512, 1024 or
2048 texels, in BC7 unless the Texture sets `compression: "lossless"`, since a
browser takes a world's scene textures in a few arrays of one size and format
each. A texture only Sprites and Story stages draw keeps its own size and
format.

Settings and saves go to the page's local storage, under keys that start with
`concinnity:` and the page's directory, so applications served from one site
keep apart. Local storage holds a few megabytes per site, and a record is
stored as hex text, two characters per byte; a save past the limit is logged
and the earlier record stays.
