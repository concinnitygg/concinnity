<!-- Auto-generated - do not edit. -->

# Command line

`concinnity <COMMAND> --help` prints a command's section in a terminal.

## Options every command takes

- `-q, --quiet`: Do not print log messages.

## `concinnity init`

Create a new application in the current directory

Writes a starter application to `app.jsonl`, named after the
directory, and a `.gitignore` for what the tools write, and cooks it.
A directory that already holds an application is left alone.
`--claude` also installs the Claude Code skill, as `install-skill
claude` does.

```sh
concinnity init
concinnity init --claude
```

Usage: `concinnity init [OPTIONS]`

- `--claude`: Also install a skill that teaches Claude Code how to use Concinnity.

## `concinnity new`

Create a new application in a new directory

Creates the directory, writes a starter application to `app.jsonl` in
it, named after the directory, and a `.gitignore` for what the tools
write, and cooks it. A directory that already holds an application is
refused.

```sh
concinnity new my-app
concinnity new my-app --claude
```

Usage: `concinnity new [OPTIONS] <PATH>`

- `<PATH>`: Directory to create the project in.
- `--claude`: Also install a skill that teaches Claude Code how to use Concinnity.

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

`--platform web` exports the application's web build into a temporary
folder and serves it to a browser on this machine until stopped.

```sh
concinnity run
concinnity run --app Arena
concinnity run -f arena.jsonl
concinnity run --graphics-api vulkan --graphics-quality high --no-vsync
concinnity run --platform web
concinnity run --platform web --from dist/Arena-web
```

Usage: `concinnity run [OPTIONS]`

- `-f, --file <FILE>`: Path to a .jsonl file. Defaults to the application: the .jsonl file under the current directory that declares an `AppConfig`.
- `--app <NAME>`: The application to use when there are several, by its `AppConfig` name.
- `--platform <PLATFORM>`: Run in a web browser instead of here. One of `web`.
- `--from <DIR>`: Serve the web export already in this folder.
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

## `concinnity bench`

Benchmark an application and print what its frames cost

Finds its application the way `run` does, and prints the frame costs
when the run ends. It is refused while a session is open or another
benchmark holds the GPU.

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
- `--start-at <SECONDS>`: Run the simulation ahead at the most ticks a frame allows until SECONDS into the run.
- `--stop-at <SECONDS>`: Stop the run SECONDS into it.
- `--screenshot-at <SECONDS[:FILE]>`: Save the frame SECONDS into the run as FILE under the screenshot directory (repeatable).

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

Print the reference: the topic list, one page, or a search

The asset, command line and API references come from what is compiled
into this build, so they need no source tree and match it exactly.
Without a TOPIC, lists every topic with a one-line summary. With one,
prints that page. `--search` lists the pages that mention a word.

```sh
concinnity docs
concinnity docs PointLight
concinnity docs assets
concinnity docs cli
concinnity docs --search collider
```

Usage: `concinnity docs [OPTIONS] [TOPIC]`

- `<TOPIC>`: The page to print: an asset type such as `PointLight`, `assets` for the index of every type, `cli` or `api`. Case is ignored, and a link read off a page, such as `AppConfig.md`, names its target.
- `--search <WORD>`: List the pages that mention WORD, ignoring case.

## `concinnity install-skill`

Install a skill that teaches a coding agent how to use Concinnity

Run it again after upgrading to refresh the skill.

```sh
concinnity install-skill claude
```

Usage: `concinnity install-skill [OPTIONS] <TARGET>`

- `<TARGET>`: The coding agent to write the skill for. One of `claude`.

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

Run the Concinnity server for this folder

Starts the server that hosts sessions on this machine and prints its
page's address. When one is already running, this folder joins it
instead. A bare `concinnity` on a terminal does the same and has the
server open its page in a browser. MCP clients reach the same server
through `concinnity mcp`. Only this machine reaches the server, and
only the page it opens or the address it prints reaches the page's
calls. The graphics
flags hold for every session of a server this starts; one already
running keeps its own until it is restarted.

```sh
concinnity serve
concinnity serve --port 9100
concinnity serve --graphics-api vulkan --no-graphics-validation
```

Usage: `concinnity serve [OPTIONS]`

- `--port <PORT>`: Listen on this port alone. Without it, the port in the tool's config or 8777, else the next free one after it.
- `--dev`: Also answer the page Vite's dev server serves, on port 8777, where it sends the page's calls.
- `--config <FILE>`: Read the tool's config from this file instead of the per-user one.
- `--graphics-api <API>`: Render with this graphics API. One of `metal`, `directx`, `vulkan`.
- `--[no-]graphics-validation`: Turn the graphics API's validation layer on or off (default: on in debug builds).

## `concinnity mcp`

Serve the Concinnity API to an MCP client

An MCP client spawns it and speaks JSON-RPC to it over stdin and
stdout; it ends when the client closes stdin. It drives the server
`concinnity` runs, or hosts sessions itself when none is running. A
session opens the folder it was started in unless it names another the
server knows. Its tools open, inspect, edit and drive an application,
one session at a time, and `docs/api.md` lists them. The graphics
flags hold for the sessions it hosts itself.

```sh
concinnity mcp
concinnity mcp --standalone
concinnity mcp --graphics-api vulkan --no-graphics-validation
```

Usage: `concinnity mcp [OPTIONS]`

- `--standalone`: Host sessions here over stdio alone, apart from any running server.
- `--port <PORT>`: Listen on this port alone when no server is running.
- `--config <FILE>`: Read the tool's config from this file instead of the per-user one.
- `--graphics-api <API>`: Render with this graphics API. One of `metal`, `directx`, `vulkan`.
- `--[no-]graphics-validation`: Turn the graphics API's validation layer on or off (default: on in debug builds).

## `concinnity vendor`

Fetch the pinned third-party binaries the engine uses

Downloads them into the workspace's `vendor/` directory, or a per-user
one outside a workspace.

```sh
concinnity vendor
concinnity vendor dxc tint
concinnity vendor streamline xess
concinnity vendor --status
```

Usage: `concinnity vendor [OPTIONS] [COMPONENTS]...`

- `<COMPONENTS>`: The components to fetch, every one when none is named. One of `dxc`, `tint`, `vulkan-validation`, `agility`, `fidelityfx`, `xess`, `streamline`.
- `--force`: Download again over an existing copy.
- `--accept-licenses`: Accept the components' terms without asking.
- `--status`: Report what is vendored and staged instead of fetching.

## `concinnity version`

Print the version

```sh
concinnity version
```

Usage: `concinnity version [OPTIONS]`
