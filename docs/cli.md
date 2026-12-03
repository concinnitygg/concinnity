<!-- Auto-generated - do not edit. -->

# Command line

`concinnity <COMMAND> --help` prints a command's section in a terminal.

## Options every command takes

- `-q, --quiet`: Do not print log messages.

## `concinnity init`

Create a new application in the current directory

Writes a starter application to `app.jsonl`, named after the directory,
and cooks it. A directory that already holds an application is left
alone.

```sh
concinnity init
```

Usage: `concinnity init [OPTIONS]`

## `concinnity new`

Create a new application in a new directory

Creates the directory, writes a starter application to `app.jsonl` in
it, named after the directory, and cooks it. A directory that already
holds an application is refused.

```sh
concinnity new my-app
```

Usage: `concinnity new [OPTIONS] <PATH>`

- `<PATH>`: Directory to create the project in.

## `concinnity cook`

Cook assets into binary blobs

Compiles the application, or the file `-f` names, into the blobs a run
loads and writes `cook-lock.json`, showing each step as it runs and the
warnings the build raises.

```sh
concinnity cook
concinnity cook --app Arena
concinnity cook -f arena.jsonl --verbose
```

Usage: `concinnity cook [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file under the current directory that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `-v, --verbose`: Also show the cook's informational messages, such as each imported mesh.

## `concinnity check`

Validate assets without cooking them

Without `-f`, checks every `.jsonl` file under the current directory,
each on its own, skipping hidden files and directories such as `.git`.
A fragment that relies on what its includer declares fails on its own;
check the file that includes it with `-f` instead.

```sh
concinnity check
concinnity check -f arena.jsonl
```

Usage: `concinnity check [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to every `.jsonl` file under the current directory.

## `concinnity run`

Run an application

Without `-f`, cooks the application and runs the blobs it writes, or
runs the cooked blobs already in place when there is no application. A
project with several applications picks one with `--app`. With `-f`,
cooks the named file in memory and reloads it as its files change.
`--debug-port` serves the debug protocol (MCP) either way.

```sh
concinnity run
concinnity run --app Arena
concinnity run -f arena.jsonl --debug-port
concinnity run --graphics-api vulkan --graphics-quality high --no-vsync
```

Usage: `concinnity run [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file under the current directory that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `--graphics-quality <PRESET>`: Force the graphics-quality preset for this run. One of `auto`, `low`, `medium`, `high`, `ultra`, `custom`.
- `--graphics-api <API>`: Render with this graphics API. One of `metal`, `directx`, `vulkan`.
- `--window-mode <MODE>`: Open the window in this mode. One of `windowed`, `fullscreen`, `borderless`.
- `--[no-]graphics-validation`: Turn the graphics API's validation layer on or off (default: on in debug builds).
- `--aa-mode <MODE>`: Force the anti-aliasing mode (TAA runs through the platform's upscaler where there is one; --no-upscaling keeps the engine's own). One of `off`, `fxaa`, `msaa`, `taa`.
- `--[no-]upscaling`: Turn temporal upscaling on or off.
- `--upscaler <UPSCALER>`: Force the upscaler temporal upscaling uses, where the device offers a choice. One of `auto`, `fsr3`, `dlss`, `xess`.
- `--render-scale <SCALE>`: Force the resolution temporal upscaling renders at. One of `native`, `quality`, `balanced`, `performance`, `ultra_performance`.
- `--[no-]ssao`: Turn screen-space ambient occlusion on or off.
- `--[no-]ssr`: Turn screen-space reflections on or off.
- `--[no-]ssgi`: Turn screen-space global illumination on or off.
- `--rt-dynamic <MODE>`: How the ray-tracing acceleration structure tracks moving props. One of `off`, `auto`, `rebuild`, `tlas`.
- `--[no-]rt-reflections`: Turn ray-traced reflections on or off.
- `--[no-]rt-skinned-geometry`: Put skinned meshes in the ray-tracing acceleration structure or leave them out.
- `--[no-]vsync`: Turn vertical sync on or off.
- `--[no-]hud`: Start with the stats HUD shown or hidden (a toggle_hud key still flips it).
- `--dlss-preset <PRESET>`: Force the DLSS render preset. One of `default`, `k`, `l`, `m`.
- `--fixed-frame-rate <RATE>`: Step the frame clock by exactly 1/RATE seconds per frame, whatever the wall time.
- `--screenshots-dir <DIR>`: Write screenshots under DIR (default `screenshots`).
- `--hide-pass <PASS>`: Start with a feature pass off (repeatable). One of `shadows`, `fog`, `bloom`, `ssgi`, `reflections`, `lines`, `reactive`.
- `--limit-frames <N>`: Stop after N frames.
- `--limit-fps <N>`: Cap the frame rate at N frames a second (0 leaves it uncapped).
- `--debug-port [<PORT>]`: Serve the debug protocol on this localhost port (default 8777).

## `concinnity bench`

Benchmark an application and print what its frames cost

Finds its application the way `run` does, and prints the frame costs
when the run ends.

```sh
concinnity bench
concinnity bench --start-at 10 --stop-at 40 --screenshot-at 20:mid.png
```

Usage: `concinnity bench [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file under the current directory that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `--graphics-quality <PRESET>`: Force the graphics-quality preset for this run. One of `auto`, `low`, `medium`, `high`, `ultra`, `custom`.
- `--graphics-api <API>`: Render with this graphics API. One of `metal`, `directx`, `vulkan`.
- `--window-mode <MODE>`: Open the window in this mode. One of `windowed`, `fullscreen`, `borderless`.
- `--[no-]graphics-validation`: Turn the graphics API's validation layer on or off (default: on in debug builds).
- `--aa-mode <MODE>`: Force the anti-aliasing mode (TAA runs through the platform's upscaler where there is one; --no-upscaling keeps the engine's own). One of `off`, `fxaa`, `msaa`, `taa`.
- `--[no-]upscaling`: Turn temporal upscaling on or off.
- `--upscaler <UPSCALER>`: Force the upscaler temporal upscaling uses, where the device offers a choice. One of `auto`, `fsr3`, `dlss`, `xess`.
- `--render-scale <SCALE>`: Force the resolution temporal upscaling renders at. One of `native`, `quality`, `balanced`, `performance`, `ultra_performance`.
- `--[no-]ssao`: Turn screen-space ambient occlusion on or off.
- `--[no-]ssr`: Turn screen-space reflections on or off.
- `--[no-]ssgi`: Turn screen-space global illumination on or off.
- `--rt-dynamic <MODE>`: How the ray-tracing acceleration structure tracks moving props. One of `off`, `auto`, `rebuild`, `tlas`.
- `--[no-]rt-reflections`: Turn ray-traced reflections on or off.
- `--[no-]rt-skinned-geometry`: Put skinned meshes in the ray-tracing acceleration structure or leave them out.
- `--[no-]vsync`: Turn vertical sync on or off.
- `--[no-]hud`: Start with the stats HUD shown or hidden (a toggle_hud key still flips it).
- `--dlss-preset <PRESET>`: Force the DLSS render preset. One of `default`, `k`, `l`, `m`.
- `--fixed-frame-rate <RATE>`: Step the frame clock by exactly 1/RATE seconds per frame, whatever the wall time.
- `--screenshots-dir <DIR>`: Write screenshots under DIR (default `screenshots`).
- `--hide-pass <PASS>`: Start with a feature pass off (repeatable). One of `shadows`, `fog`, `bloom`, `ssgi`, `reflections`, `lines`, `reactive`.
- `--limit-frames <N>`: Stop after N frames.
- `--limit-fps <N>`: Cap the frame rate at N frames a second (0 leaves it uncapped).
- `--debug-port [<PORT>]`: Serve the debug protocol on this localhost port (default 8777).
- `--start-at <SECONDS>`: Run the simulation ahead at the most ticks a frame allows until SECONDS into the run.
- `--stop-at <SECONDS>`: Stop the run SECONDS into it.
- `--screenshot-at <SECONDS[:FILE]>`: Save the frame SECONDS into the run as FILE under the screenshot directory (repeatable).

## `concinnity edit`

Edit an application in-engine with a save-back HUD

Cooks the file in memory, so it needs no `concinnity cook` first and
neither reads nor refreshes the cooked blobs. The editor HUD saves edits
back to the file and adds assets. Without `-f` or `--app`, it opens on a
listing of the project's files. `--debug-port` serves the same
debug protocol `run` does, so an MCP client can drive the editor.

```sh
concinnity edit
concinnity edit -f arena.jsonl --debug-port 8777
```

Usage: `concinnity edit [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file under the current directory that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `--graphics-quality <PRESET>`: Force the graphics-quality preset for this run. One of `auto`, `low`, `medium`, `high`, `ultra`, `custom`.
- `--graphics-api <API>`: Render with this graphics API. One of `metal`, `directx`, `vulkan`.
- `--window-mode <MODE>`: Open the window in this mode. One of `windowed`, `fullscreen`, `borderless`.
- `--[no-]graphics-validation`: Turn the graphics API's validation layer on or off (default: on in debug builds).
- `--aa-mode <MODE>`: Force the anti-aliasing mode (TAA runs through the platform's upscaler where there is one; --no-upscaling keeps the engine's own). One of `off`, `fxaa`, `msaa`, `taa`.
- `--[no-]upscaling`: Turn temporal upscaling on or off.
- `--upscaler <UPSCALER>`: Force the upscaler temporal upscaling uses, where the device offers a choice. One of `auto`, `fsr3`, `dlss`, `xess`.
- `--render-scale <SCALE>`: Force the resolution temporal upscaling renders at. One of `native`, `quality`, `balanced`, `performance`, `ultra_performance`.
- `--[no-]ssao`: Turn screen-space ambient occlusion on or off.
- `--[no-]ssr`: Turn screen-space reflections on or off.
- `--[no-]ssgi`: Turn screen-space global illumination on or off.
- `--rt-dynamic <MODE>`: How the ray-tracing acceleration structure tracks moving props. One of `off`, `auto`, `rebuild`, `tlas`.
- `--[no-]rt-reflections`: Turn ray-traced reflections on or off.
- `--[no-]rt-skinned-geometry`: Put skinned meshes in the ray-tracing acceleration structure or leave them out.
- `--[no-]vsync`: Turn vertical sync on or off.
- `--[no-]hud`: Start with the stats HUD shown or hidden (a toggle_hud key still flips it).
- `--dlss-preset <PRESET>`: Force the DLSS render preset. One of `default`, `k`, `l`, `m`.
- `--fixed-frame-rate <RATE>`: Step the frame clock by exactly 1/RATE seconds per frame, whatever the wall time.
- `--screenshots-dir <DIR>`: Write screenshots under DIR (default `screenshots`).
- `--hide-pass <PASS>`: Start with a feature pass off (repeatable). One of `shadows`, `fog`, `bloom`, `ssgi`, `reflections`, `lines`, `reactive`.
- `--limit-frames <N>`: Stop after N frames.
- `--limit-fps <N>`: Cap the frame rate at N frames a second (0 leaves it uncapped).
- `--debug-port [<PORT>]`: Serve the debug protocol on this localhost port (default 8777).

## `concinnity add`

Add assets to a file

Adds to the file `-f` names, else to the application. With no
application, starts one in `app.jsonl`.

Each TARGET is one of:

- A file path, such as `shaders/pbr.hlsl` or `models/scene.glb`. The type
  comes from the file extension or the JSON `type` field.
- A type name, such as `PointLight`. The asset takes the type's
  registered default args.
- A whole entry, such as `'["Window", {}]'`.

Only the file changes; `run` and `cook` compile it. Every target
resolves before the file is written, so one bad target adds nothing.

```sh
concinnity add models/scene.glb sky.hdr
concinnity add models/scene.glb --template minimal-3d-world
concinnity add PointLight --id lamp
concinnity add '["Window", {}]'
concinnity add PointLight --id lamp -f props/lights.jsonl
```

Usage: `concinnity add [OPTIONS] <TARGET>...`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file under the current directory that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `<TARGET>`: Paths to asset files, type names, or entries like '["Window", {}]'.
- `-i, --id <ID>`: The `$id` written into the file, for a single TARGET. Without one, a file target's id comes from its file name, and a type name or an entry without one is added anonymous.
- `-t, --template <TEMPLATE>`: Named scaffold preset used when a scene starts a new file. `minimal-3d-world` adds a camera, sun, room and sky to the base scaffold. Ignored when the file already renders.

## `concinnity rm`

Remove an asset from a file by its id

Removes from the file `-f` names, else from the application. ID is the
`$id` an entry declares in its args, or the `<Type>#<ordinal>` handle of
an anonymous one. Only the file changes; `run` and `cook` compile it.

```sh
concinnity rm lamp
concinnity rm 'Prop#3' -f props/outdoor.jsonl
```

Usage: `concinnity rm [OPTIONS] <ID>`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file under the current directory that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `<ID>`: The asset's `$id`, or the `<Type>#<ordinal>` of an anonymous one.

## `concinnity list`

List all declared assets

```sh
concinnity list
concinnity list --expanded --systems
```

Usage: `concinnity list [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file under the current directory that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `--expanded`: List the expanded assets the cook produces. Cook-time macros are expanded and injected defaults included, each row tagged with where it came from: authored, injected or expanded.
- `--systems`: List the systems these assets run, in order, each with the condition that includes it.

## `concinnity explain`

Print an asset's effective entry from the expanded assets

Prints the whole line for ID as the cook sees it, including assets that
only exist through cook-time expansion or injection. The line can be
pasted into the file as it stands to override a default.

```sh
concinnity explain lamp
concinnity explain 'Window#0' -f arena.jsonl
```

Usage: `concinnity explain [OPTIONS] <ID>`

- `<ID>`: The asset's `$id`, or the `<Type>#<ordinal>` of an anonymous one.
- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file under the current directory that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.

## `concinnity docs`

Regenerate the reference pages

Writes the asset reference, the graphics settings page and the command
line reference from the rustdoc compiled into this build, so it needs no
source tree.

```sh
concinnity docs
concinnity docs --root ../engine
```

Usage: `concinnity docs [OPTIONS]`

- `--root <ROOT>`: Directory to write the docs/ pages under. Defaults to `.`.

## `concinnity export`

Package an application for distribution

Cooks the application and bundles it with the player. A project with
several applications exports one at a time, picked with `--app`. A web
export is a folder for any static web server: the page, its player and
the application's data.

```sh
concinnity export
concinnity export --app Arena --version 1.2.0 --format dir --out build
concinnity export --platform web --format dir
```

Usage: `concinnity export [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file under the current directory that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `-n, --name <NAME>`: Override the application name.
- `--version <VERSION>`: Override the application version.
- `--platform <PLATFORM>`: Target platform: this machine's (`macos`, `windows` or `linux`), or `web` for web browsers.
- `--out <OUT>`: Output directory for the exported app. Defaults to `dist`.
- `--format <FORMAT>`: Output format. One of `zip`, `dir`. Defaults to `zip`.
- `--dmg`: Also produce a .dmg wrapping the .app (macOS-only).

## `concinnity serve`

Serve a folder to a web browser on this machine

Serves a web export, or any folder, at `http://127.0.0.1:<port>/` until
stopped, with the headers a threaded web build needs.

```sh
concinnity serve dist/Arena-web
concinnity serve --port 9000
```

Usage: `concinnity serve [OPTIONS] [DIR]`

- `<DIR>`: The folder to serve, the current one by default.
- `--port <PORT>`: The port to serve on. Defaults to `8000`.

## `concinnity mcp`

Serve the debug protocol to an MCP client over stdio

An MCP client spawns it as a child process. It speaks JSON-RPC over
stdin and stdout and forwards each tool call to a running app's debug
port, which serves the same protocol to any client that posts to it.

```sh
concinnity mcp
concinnity mcp --debug-port 9100
```

Usage: `concinnity mcp [OPTIONS]`

- `--debug-port <DEBUG_PORT>`: Port the runtime debug server is listening on. Defaults to `8777`.

## `concinnity vendor`

Fetch the shader compiler and the runtime SDKs an application loads

Downloads the pinned dxc release (built from source on macOS), builds
Tint from a pinned Dawn commit (Linux and macOS), and downloads the
Agility, FidelityFX, XeSS and Streamline releases (Windows only) into
the workspace's `vendor/` directory, or a per-user one outside a
workspace. A source build needs git, cmake and ninja, and Tint's build
also needs python3. dxc compiles the engine's shaders on first use and
for `export`, and Tint translates them to WGSL for WebGPU; the SDKs'
libraries are staged into the runtime directory that `run`, `bench`
and `edit` load from and `export` bundles. A component whose terms are
an agreement asks for them to be accepted first; `--accept-licenses`
accepts them without asking.

```sh
concinnity vendor
concinnity vendor dxc tint
concinnity vendor streamline xess
concinnity vendor --status
```

Usage: `concinnity vendor [OPTIONS] [COMPONENTS]...`

- `<COMPONENTS>`: The components to fetch, every one when none is named. One of `dxc`, `tint`, `agility`, `fidelityfx`, `xess`, `streamline`.
- `--force`: Re-download or rebuild over an existing copy.
- `--accept-licenses`: Accept the components' terms without asking.
- `--status`: Report what is vendored and staged instead of fetching.

## `concinnity version`

Print the version

```sh
concinnity version
```

Usage: `concinnity version [OPTIONS]`
