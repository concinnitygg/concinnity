<!-- Auto-generated - do not edit. -->

# Command line

`cn <COMMAND> --help` prints a command's section in a terminal.

## Options every command takes

- `-q, --quiet`: Do not print log messages.

## `cn cook`

Cook assets into binary blobs

Compiles the application, or the file `-f` names, into the blobs a run
loads and writes `cook-lock.json`, showing each step as it runs and the
warnings the build raises.

```sh
cn cook
cn cook --app Arena
cn cook -f assets/arena.jsonl --verbose
```

Usage: `cn cook [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file directly in the project's `assets/` folder that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `-v, --verbose`: Also show the cook's informational messages, such as each imported mesh.

## `cn check`

Validate assets without cooking them

Without `-f`, checks every `.jsonl` file in the project's `assets/`
folder, skipping hidden files and directories. A file another
one includes is checked within it, so it may use what its includer
declares. Each problem names the file and line it is written at.

```sh
cn check
cn check -f assets/arena.jsonl
```

Usage: `cn check [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to every `.jsonl` file in the project's `assets/` folder.

## `cn run`

Run an application

Without `-f`, cooks the application and runs the blobs it writes, or
runs the cooked blobs already in place when there is no application. A
project with several applications picks one with `--app`. With `-f`,
cooks the named file in memory. A save applies its changes to the
running world where it can, else restarts the world in the same window
with the camera where it was, unless the save edits the camera.

`--platform web` exports the application's web build into a temporary
folder and serves it to a browser on this machine until stopped.

```sh
cn run
cn run --app Arena
cn run -f assets/arena.jsonl
cn run --graphics-api vulkan --graphics-quality high --no-vsync
cn run --platform web
cn run --platform web --from dist/Arena-web
```

Usage: `cn run [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file directly in the project's `assets/` folder that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `--platform <PLATFORM>`: Run in a web browser instead of here. One of `web`.
- `--from <DIR>`: Serve the web export already in this folder.
- `--background`: Open the window without asking to be in front or to have focus.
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

## `cn bench`

Benchmark an application and print what its frames cost

Finds its application the way `run` does, and prints the frame costs
when the run ends. It is refused while a session is open or another
benchmark holds the GPU.

The run follows your settings and the choices made in the app's own
menus, as `run` does. With `--state-dir` it uses neither and changes
neither, so two runs differ only by what you changed between them.

```sh
cn bench
cn bench --start-at 10 --stop-at 40 --screenshot-at 20:mid.png
cn bench --state-dir target/bench --report target/bench.json
```

Usage: `cn bench [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file directly in the project's `assets/` folder that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `--background`: Open the window without asking to be in front or to have focus.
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
- `--start-at <SECONDS>`: Run the simulation ahead at the most ticks a frame allows until SECONDS into the run.
- `--stop-at <SECONDS>`: Stop the run SECONDS into it.
- `--screenshot-at <SECONDS[:FILE]>`: Save the frame SECONDS into the run as FILE under the screenshot directory (repeatable).
- `--report <FILE>`: Also write what the run's frames cost to FILE as JSON.
- `--state-dir <DIR>`: Keep the settings, saves and caches of this run in DIR, a new folder or one an earlier run was given, and use none of your own or the project's.

## `cn add`

Add assets to a file

Adds to the file `-f` names, else to the application. With no
application, makes the `assets/` folder and starts one there, named
after the project's directory, as in `assets/pong.jsonl`, and writes a
`.gitignore` for the folders the tools write to, unless the settings
say not to.

Each TARGET is one of:

- A file path, such as `assets/shaders/pbr.hlsl` or
  `assets/models/scene.glb`, relative to the working directory as any
  command's is. The file is in the project's `assets/` folder, and the
  line added names it from there (`models/scene.glb`): one outside that
  folder is refused, and nothing is copied. The type comes from the
  file extension or the JSON `type` field. A `.jsonl` file joins with
  an `Include` line, once its lines parse and it declares no
  `AppConfig`.
- A directory, such as `assets/props/`, in that folder and named the
  same way. Each `.jsonl` file under it joins as a file does, unless the
  file added to or another file there already includes it. Run it again
  to add the files that are new since.
- A type name, such as `PointLight`. The asset takes the type's
  registered default args.
- A whole entry, such as `'["Window", {}]'`.

Only the file changes; `run` and `cook` compile it. Every target
resolves before the file is written, so one bad target adds nothing.

```sh
cn add assets/models/scene.glb assets/sky.hdr
cn add assets/props/outdoor.jsonl
cn add assets/props/
cn add assets/models/scene.glb --template minimal-3d-world
cn add PointLight --id lamp
cn add '["Window", {}]'
cn add PointLight --id lamp -f assets/props/lights.jsonl
```

Usage: `cn add [OPTIONS] <TARGET>...`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file directly in the project's `assets/` folder that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `<TARGET>`: Paths to asset files or directories, type names, or entries like '["Window", {}]'.
- `-i, --id <ID>`: The `$id` written into the file, for a single TARGET. Without one, a file target's id comes from its file name, and a type name or an entry without one is added anonymous.
- `-t, --template <TEMPLATE>`: Named scaffold preset used when a scene starts a new file. `minimal-3d-world` adds a camera, sun, room and sky to the base scaffold. Ignored when the file already renders.

## `cn rm`

Remove an asset from a file by its id

Removes from the file `-f` names, else from the application. ID is the
`$id` an entry declares in its args, or the `<Type>#<ordinal>` handle of
an anonymous one. Only the file changes; `run` and `cook` compile it.

```sh
cn rm lamp
cn rm 'Prop#3' -f assets/props/outdoor.jsonl
```

Usage: `cn rm [OPTIONS] <ID>`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file directly in the project's `assets/` folder that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `<ID>`: The asset's `$id`, or the `<Type>#<ordinal>` of an anonymous one.

## `cn list`

List all declared assets

```sh
cn list
cn list --expanded --systems
```

Usage: `cn list [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file directly in the project's `assets/` folder that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `--expanded`: List the expanded assets the cook produces. Cook-time macros are expanded and injected defaults included, each row tagged with where it came from: authored, injected or expanded.
- `--systems`: List the systems these assets run, in order, each with the condition that includes it.

## `cn explain`

Print an asset's effective entry from the expanded assets

Prints the whole line for ID as the cook sees it, including assets that
only exist through cook-time expansion or injection. The line can be
pasted into the file as it stands to override a default.

```sh
cn explain lamp
cn explain 'Window#0' -f assets/arena.jsonl
```

Usage: `cn explain [OPTIONS] <ID>`

- `<ID>`: The asset's `$id`, or the `<Type>#<ordinal>` of an anonymous one.
- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file directly in the project's `assets/` folder that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.

## `cn docs`

Print the reference: the topic list, one page, or a search

The asset, command line and API references come from what is compiled
into this build, so they need no source tree and match it exactly.
Without a TOPIC, lists every topic with a one-line summary. With one,
prints that page. `--search` lists the pages that mention a word.

```sh
cn docs
cn docs PointLight
cn docs assets
cn docs cli
cn docs --search collider
```

Usage: `cn docs [OPTIONS] [TOPIC]`

- `<TOPIC>`: The page to print: an asset type such as `PointLight`, `assets` for the index of every type, `cli` or `api`. Case is ignored, and a link read off a page, such as `AppConfig.md`, names its target.
- `--search <WORD>`: List the pages that mention WORD, ignoring case.

## `cn install-skill`

Install a skill that teaches a coding agent how to use Concinnity

Run it again after upgrading to refresh the skill.

```sh
cn install-skill claude
cn install-skill codex
```

Usage: `cn install-skill [OPTIONS] <TARGET>`

- `<TARGET>`: The coding agent to write the skill for. One of `claude`, `codex`.

## `cn export`

Package an application for distribution

Cooks the application and bundles it with the player. A project with
several applications exports one at a time, picked with `--app`. A web
export is a folder for any static web server: the page, its player and
the application's data.

```sh
cn export
cn export --app Arena --version 1.2.0 --format dir --out build
cn export --platform web --format dir
```

Usage: `cn export [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file directly in the project's `assets/` folder that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `-n, --name <NAME>`: Override the application name.
- `--version <VERSION>`: Override the application version.
- `--platform <PLATFORM>`: Target platform: this machine's (`macos`, `windows` or `linux`), or `web` for web browsers.
- `--out <OUT>`: Output directory for the exported app. Defaults to `export_dir` in the tool's settings, or `dist`.
- `--format <FORMAT>`: Output format. Defaults to `export_format` in the tool's settings, or `zip`. One of `zip`, `dir`.
- `--dmg`: Also produce a .dmg wrapping the .app (macOS-only).

## `cn serve`

Run the Concinnity server for this folder

Starts the server that hosts sessions on this machine and prints its
page's address. When one is already running, this folder joins it
instead. A bare `cn` on a terminal does the same and has the
server open its page in a browser. MCP clients reach the same server
through `cn mcp`. Only this machine reaches the server, and
only the page it opens or the address it prints reaches the page's
calls. The graphics
flags hold for every session of a server this starts; one already
running keeps its own until it is restarted.

```sh
cn serve
cn serve --port 9100
cn serve --graphics-api vulkan --no-graphics-validation
```

Usage: `cn serve [OPTIONS]`

- `--port <PORT>`: Listen on this port alone. Without it, the port in the tool's settings or 8777, else the next free one after it.
- `--dev`: Also answer the page Vite's dev server serves, on port 8777, where it sends the page's calls.
- `--settings <FILE>`: Read the tool's settings from this file instead of the per-user one.
- `--background`: Open the window without asking to be in front or to have focus.
- `--graphics-api <API>`: Render with this graphics API. One of `metal`, `directx`, `vulkan`.
- `--[no-]graphics-validation`: Turn the graphics API's validation layer on or off (default: on in debug builds).

## `cn mcp`

Serve the Concinnity API to an MCP client

An MCP client spawns it and speaks JSON-RPC to it over stdin and
stdout; it ends when the client closes stdin. It drives the server
`cn` runs, or hosts sessions itself when none is running. A
session opens the folder it was started in unless it names another the
server knows. Its tools open, inspect, edit and drive an application,
one session at a time, and `cn docs api` lists them. The graphics
flags hold for the sessions it hosts itself.

```sh
cn mcp
cn mcp --standalone
cn mcp --graphics-api vulkan --no-graphics-validation
```

Usage: `cn mcp [OPTIONS]`

- `--standalone`: Host sessions here over stdio alone, apart from any running server.
- `--port <PORT>`: Listen on this port alone when no server is running.
- `--settings <FILE>`: Read the tool's settings from this file instead of the per-user one.
- `--background`: Open the window without asking to be in front or to have focus.
- `--graphics-api <API>`: Render with this graphics API. One of `metal`, `directx`, `vulkan`.
- `--[no-]graphics-validation`: Turn the graphics API's validation layer on or off (default: on in debug builds).

## `cn vendor`

Fetch the pinned third-party binaries the engine uses

Downloads them into the workspace's `vendor/` directory, or a per-user
one outside a workspace.

```sh
cn vendor
cn vendor dxc tint
cn vendor streamline xess
cn vendor --status
```

Usage: `cn vendor [OPTIONS] [COMPONENTS]...`

- `<COMPONENTS>`: The components to fetch, every one when none is named. One of `dxc`, `tint`, `vulkan-validation`, `agility`, `fidelityfx`, `xess`, `streamline`.
- `--force`: Download again over an existing copy.
- `--accept-licenses`: Accept the components' terms without asking.
- `--status`: Report what is vendored and staged instead of fetching.

## `cn update`

Update cn and the player to the latest release

When a newer stable release is out, installs it beside the current one
and switches `cn` to it. A `cn` that is running keeps the release it
started from until it is restarted. In a folder unpacked from a release
zip, replaces the release in place.

```sh
cn update
```

Usage: `cn update [OPTIONS]`

## `cn version`

Print the version

```sh
cn version
```

Usage: `cn version [OPTIONS]`
