# 26. Developer tooling

## 26.1 CLI

| Command         | Purpose                                                                                         |
| --------------- | ----------------------------------------------------------------------------------------------- |
| `cook`          | Cook the application, or `-f` one file, into blobs.                                             |
| `check`         | Validate every application and asset file, or `-f` one.                                         |
| `run`           | Cook the application first, then run it, or `-f` in memory.                                     |
| `bench`         | Benchmark an application, found the way `run` finds it ([25.3](diagnostics.md#253-benchmarks)). |
| `add`           | Append assets to the application, or `-f` one file.                                             |
| `rm`            | Remove an asset by handle from the application, or `-f` one file.                               |
| `list`          | List declared assets, or the systems they build.                                                |
| `explain`       | Print an asset's effective entry from the expanded assets.                                      |
| `export`        | Package one application for distribution ([section 28](distribution.md)).                       |
| `docs`          | List the reference topics, print one, or `--search` them.                                       |
| `install-skill` | Install or refresh a coding agent's skill (`claude`, `codex`).                                  |
| `serve`         | Run the server that hosts sessions ([26.2](#262-api)).                                          |
| `mcp`           | Serve the API to an MCP client over stdio ([26.2](#262-api)).                                   |
| `version`       | Print the version.                                                                              |

A bare `cn` on a terminal runs `cn serve` and opens its page in a browser;
anywhere else it prints its help. `-q` / `--quiet` on any command installs no
log output and leaves the command's own output.

`install-skill claude` installs a skill that teaches Claude Code how to use
Concinnity, in `.claude/skills/`, and `install-skill codex` installs the same
skill for Codex, in `.agents/skills/`. Running it again refreshes it. A link
that leads that folder out of the project is refused. The skill sends the agent
to `cn docs` for the reference, which lists the topics, prints one page or
searches them, all from what the build compiled in, so it never goes stale
against the installed CLI. `cn docs` only prints. The pages checked in under
`docs/user/` come from the same generator through `cargo xtask docs`, a
workspace task that is not shipped.

Every command that works on one file takes `-f FILE`, or `--app NAME` to pick
among several applications ([5.1](authoring-format.md#51-asset-files)); with neither it uses the only application.
`run` without `-f` cooks the application and runs the blobs it writes, or runs
the cooked blobs already in place when there is no application; `run -f FILE`
cooks `FILE` in memory and hot-reloads it. `run --platform web` exports the
application's web build into a temporary folder and serves it to a browser on
this machine; `--from DIR` serves an export made earlier.

`add` given a source file chooses the asset from its extension:

| Extension                                                       | Asset                                                                                                                |
| --------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `.glb`, `.gltf`, `.fbx`                                         | A `SceneImport` ([section 6.1](cook-pipeline.md#61-front-half)); a glTF panorama sphere becomes an `EnvironmentMap`. |
| `.obj`, `.mtl`, `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tga`, `.gif` | A `File` reference; the cook compiles an `.obj` into a mesh, and the rest stay path references.                      |
| `.ktx2`                                                         | A block-compressed `Texture`.                                                                                        |
| `.hdr`                                                          | An `EnvironmentMap`.                                                                                                 |
| `.ogg`, `.wav`, `.mp3`, `.flac`                                 | An `AudioClip`.                                                                                                      |
| `.ttf`, `.otf`                                                  | A `Font`.                                                                                                            |
| `.hlsl`                                                         | An `SdfVolume` when it defines `map`, else a world `Shader` ([section 13.3](shaders.md#133-world-shaders)).          |
| `.md`                                                           | A `StoryImport` when it opens with front matter, else a `TextLabel`.                                                 |
| `.txt`                                                          | A `TextLabel` holding the file's contents.                                                                           |
| `.json`                                                         | The single asset entry the file holds.                                                                               |
| `.jsonl`                                                        | An `Include` of the file, which must parse and declare no `AppConfig`; one already there stays.                      |

An `Include` that makes a file which checked clean fail `check` is taken back.

**Launch options** shared by `run` and `bench` form one
launch request, described once in the engine's `LAUNCH_FLAGS` table so an app's
own command line offers the same ones: graphics quality, graphics API, window
mode, graphics validation, upscaling, ray-tracing dynamic-geometry policy,
ray-traced reflections, skinned ray-tracing geometry, vsync, DLSS preset, fixed
frame rate, screenshot directory, hidden passes, and frame and frame-rate
limits. An on/off option is a pair of flags (`--vsync` /
`--no-vsync`); leaving both out keeps what the world and the saved settings
choose. The engine reads no environment variables for these; every development
knob is a flag.

Screenshots: `bench` takes the world's `Screenshot`s; plain play takes none.
`bench --screenshot-at SECONDS[:FILE]` (repeatable) saves the frame drawn that many seconds into the run on the simulation
clock, named for the moment to the millisecond when `FILE` is left out and given a
`.png` extension when it has none. `--screenshots-dir DIR` puts them all under
`DIR` (default `screenshots`). A shot whose file would leave that directory, or
that writes a file another shot writes, is refused at startup; one past the end of
a benchmark, never reached, or due while the window is hidden is reported. One
that a link leads out of the directory, or out of the project, is not saved: the
log has a warning that names it. A shot replaces the file or link already at its
path. Every shot is saved as a PNG: a `--screenshot-at` `FILE` with an extension
other than `.png` is refused, and a world's `Screenshot` whose `file` does not
end in `.png` is refused by `cn check` and not taken.

The API's `screenshot` and `screenshot-burst` save where their caller says, in or
out of the project. They refuse a path that enters the project or the screenshot
directory and that a link there leads out, before they remove the file there.

## 26.2 API

One server per user is the way to drive the engine from outside. `cn serve` runs
it until it is stopped, listening on `127.0.0.1` (8777, or the next free port):
`/` serves the UI's page, built into the binary, `/mcp` serves MCP over HTTP,
`/api` takes the page's calls (the tools, and methods of its own for the tool's
config, its projects, the docs and the machine the server runs on), `/events`
streams the page a feed of sessions, log lines and config and project changes
over a WebSocket, `/open` asks the server to open its page in a browser, `/claim`
swaps the code the page was opened with for the page's token, `/upload` takes
a file the page sends into the assets folder of one of its projects, under a
size cap, and adds it to
the project's application as `cn add` would, and `/agent` serves MCP over HTTP
to the agents a prompt from the page runs, each with only its role's tools: a
coordinator that reads the prompt first and replies, sends a change to one
worker or passes it on, a planner that plans the prompt's tasks, and a worker
per task. [Page agent](../agent/README.md) describes how a prompt runs.
`cn mcp` speaks
MCP over stdio to a client that spawns it, and carries each message to the
running server, so every client shares its sessions; when none is running it
hosts sessions itself and ends when the client closes stdin. Every transport
feeds one request queue, and each reply goes back on the transport its call
came in on. Under `cn mcp` stdout carries only the protocol; the log goes to
stderr.

The server makes a random token and a random proof each time it starts and
records them with its port in `server.json` in the tool's folder,
`~/.concinnity`, readable by that user alone; a second `cn serve` or a `cn mcp` finds
the server there, and trusts it only once it answers with the proof. A request
must name the server itself as its `Host`, and a page's `Origin` must be the
server's own. `/mcp` and `/open` answer only a bearer of that token. `/api`,
`/events` and `/upload` answer only a bearer of a second token, the page's, which
`server.json` does not hold, so no MCP client reaches the page's methods. A page
cannot set a WebSocket's headers, so it offers `/events` that token as a
subprotocol, `bearer.` and the token beside `concinnity`, which is the one the
server picks. The feed is a WebSocket because a browser opens only about six
HTTP connections to one server, over all its tabs and the pages it keeps to go
back to, and each page holds its feed open.
`/agent` answers only a bearer of a token made for one agent of the live
prompt as it starts and dropped once it ends, which the server hands that agent
in a file only this user can read or over its input; it reaches
neither the page's methods nor the full tool set, and a worker's reaches only
its own task. The server prints the page's address with that token in its fragment, which a
browser never sends, when it starts. When it opens the page, at its start or
when a bare `cn` that finds it running asks at `/open`, it hands the browser an
address that carries a one-time code instead, which the page swaps at `/claim`
for its token. On Linux, which tells the server the user behind each
connection, the browser gets that address itself and only this user's
connections may swap its code. Elsewhere it gets a redirect page in the
tool's folder, which goes with the swap or a minute later. A code already
swapped is refused, so a page opened with a stolen code shows that it was
refused.

`session-open` opens only a project the server knows: the folder it started in,
the folders listed under `projects` in the tool's `~/.concinnity/settings.json`, and
any folder a bearer of the token names in its `Concinnity-Project` header, as
each joining `cn mcp` names the folder it started in. The home directory is
never one: its `.concinnity` is the tool's folder and not a project's. Neither
is that folder or any folder in it, the demo's included, which only
`session-open` with `demo` opens. A
server started there starts with no project of its own, a `cn serve` or
`cn mcp` started there brings a running server none, and every other command
that works on a project refuses to run in it. The page lists them
(`projects/list`), each with an id made from its path that the page keys it by,
and adds one by its path (`projects/add`) or through the system's own folder
dialog, which `projects/pick` opens on the server's machine with its own tool
(`osascript` on macOS, PowerShell on Windows, `zenity` or `kdialog` on Linux)
and which says so when none can open, so the page asks for a path instead. The
tool is guarded as a session's child is, so it ends with the server; on macOS a
shell around `osascript` ends it once its stdin closes. One dialog is open at a
time: a new pick closes the one before, whose call is answered as cancelled. A
dialog stays open when the page that asked for it goes, until the person
answers it or the server ends. Both calls refuse the home folder and the
folders around it, a drive's top folder, a system folder (the system's Library
in the home folder too, but not iCloud Drive or the cloud drives in it), a
folder inside or around one already listed, and one the server cannot write
to; one listed already is just opened. `projects/remove` takes a
folder out of the settings and deletes nothing, and refuses the folder the
server started in. Asked for the `demo`, it
opens the application in the concinnitygg/demo repository instead, downloaded
over HTTPS at the commit the build is pinned to and unpacked into the assets
folder of `demo` in the tool's folder. The page shows a card for each application in the
project it is on (`apps/list`: every `.jsonl` file directly in its folder
that declares an `AppConfig`, by the file's name), with the PNG its `preview`
names (`apps/preview`), and plays or
benchmarks it by name, or by file when two share a name. For an application
that names no preview, the page takes a picture once its play has run a few
seconds (`apps/capture`), never in a benchmark, which a picture would stall: the
server screenshots the session, refusing one that is not playing that
application, shrinks the picture to 640 pixels on its long edge and keeps it in
`.concinnity/thumbnails/` under a hash of the file's name, a folder its own
`.gitignore` keeps out of version control. Neither that folder
nor `.concinnity/` may be a link, and a capture also removes the pictures of
applications that are no longer in the project or its archive, touching only
files with the names it gives. An agent's look at the whole application
([Look](../agent/looking.md#look)) keeps its opening view the same way, and a new
application starts without the picture of one that was in its file before.
`apps/preview` falls back to the last picture kept, and `apps/list`
says which of the two a card shows, and when the kept one was `taken`, so the
page reads another one. Each play and each such look takes the picture again, so
the card follows the application as it changes. The last 12 of each application
are kept, each named with when it was taken: an undone prompt
forgets those taken since it began, so the card goes back to the one before. With none from before, or once 12 have been taken since,
it has no picture until the next. A card's menu archives its
application (`apps/archive`): its file, and that file alone, moves to the project's
`.concinnity/archive`, where no command finds it; the page lists those apart (`apps/archived`) and puts one back (`apps/restore`).
Beside an open application the page lists what it is made of (`apps/assets`):
every asset its file and the files it includes declare, by type.
The menu also moves the file, from the project or the archive, to the system's
trash (`apps/delete`), and then the folder its runs kept their saves in ([8.1](state-tree.md#81-root-resolution)),
as a second item there, and removes the picture taken of it. The saves and the
picture stay when any file is where its other copy would be, in the project for
an archived one and in the archive for one in the project: that file shares
them, whether or not it reads as an application just then. The saves folder
goes only when it and `saves/` are folders of the tools' own and no links.
When the trash does not take it the application is there already, and
`apps/delete` says where the saves still are (`saves_kept`), which the page
shows until the next one goes; a server that stops between the two leaves the
saves in place the same way, where an application later put at that file would
read them. `apps/deletable` says whether saves go (`saves`). Nothing is deleted
while a session is open in the project, whatever it runs, or while one waits
to open, which `session-status` reports as `opening`: its run may be writing
the saves. The page can have the
files agents made for the application go with it
([Deleting an app's assets](../agent/undo.md#deleting-an-apps-assets)). Each change is
refused while a prompt runs in the project or an upload lands. A session's status
carries the `project` and the `app` or `file` it was asked to open, from its
start until its end is read, so the page knows which card it is on.

The settings' Storage tab shows what the tools keep in the per-user folder.
`storage/usage` measures it when asked and at no other time: the disk's size
and free room, the folder's size, a row for each project with what the next
build makes again (`build`), each application's saves, and what its past
prompts keep (`undo`), then the installed releases, the downloaded tools, and
`other`, which is what no row counts. A project's row joins its folder under
`projects/` and its prompts under `agent/` by the project folder each records.
A record counts only when it is not empty and names the project the tools
would keep under that folder's own name; one that does not says nothing of
whose the folder is. A row's `state` is `there`, `missing` when the system
finds nothing at the project's path, which a disk that is not attached reads
as too, `unknown` when no record counts, and `unchecked` when the folder could
not be looked at, so it may be there. Measuring also lets go of the undo
copies no prompt needs, which a clear that was cut short leaves.

`storage/clear` removes one part of one row, for good: the build (`build`),
one application's saves (`saves`), what the past prompts would put back
(`undo`), or, for a `missing` project alone, all of it (`project`), a prompt
that was cut short there included. The record of whose a folder is goes
last, so a removal that stops partway leaves a row that can be removed
again. Nothing of an `unknown` row is cleared; the
page says where it is. Nothing is removed on its own but undo past
`undo_keep_days`. `storage/clear` takes the names `storage/usage` gave for a
row and checks each against what is listed, so no path from the page is ever
removed, and links are neither measured nor followed, a folder of the tools'
own that is a link included. Nothing of a project goes while a prompt runs
there, an app in it is exported, a session is open in it or one waits to
open. A `cn` run outside the server is not seen, and neither is a session that
opens after the check, whose build can then fail the clear partway; it is
cleared again once the session ends. The settings, the installed releases, the
downloaded tools and the record of the server are never cleared from here.

The [tool's settings](../../user/settings.md) are in that file, or the one
`--settings` names, and a project's own are in its `.concinnity/settings.json`,
which the server reads each time it needs them. One table (`settings/table.rs`
in `concinnity-api`) defines every setting: the file's type, the page's form
(`settings/get` and `settings/set`, each for all projects or for one folder),
the JSON schema and the user docs come from it. A project can set only what the
table marks with `Scope::Project` or `Scope::ProjectOnly` (what only a project
sets, such as its assets folder), and a limit only lower than the user's; any
other setting in its file is ignored with a warning. `session-open` puts the launch
together from the call's arguments, the server's flags and the project's
settings, and hands the session's process the rest as `Preferences`: defaults,
which apply where the application's own assets and the player's saved settings
choose nothing, and limits. While
limits hold a session under what its application asks for, its status names them
as `capped`. Whether MCP is on applies at once, and the port and whether a
browser opens apply at the next start. Turning MCP off refuses every call to `/mcp`, but not the
client a `cn mcp` that hosts its own sessions serves over stdio.

An open session holds this machine's GPU, as does a `cn bench`: while one does,
`session-open` and `cn bench` are refused. The hold is an operating system lock on
`gpu.lock` in the tool's folder, so it goes when the session ends
or its process does, and a server with no session open holds nothing.

The server holds one **session** at a time: `session-open` starts a `.jsonl` file,
named from the project folder, or an application; `session-step` draws frames; `session-status` reports on it;
`session-close` tears it down and returns how it ended and every error it
logged. Frames are gated: the app draws while a call is
in flight or when a step asks, and waits in between, unless `session-open` asked
it to `play`, which draws freely as a run does, or to `bench`, which runs its
benchmark as `cn bench` does and ends. Each gated frame advances the world by
one fixed step, however long it took and however long the wait before it was,
unless the launch sets a `--fixed-frame-rate` of its own. A session that ends by itself
(the window closed, the app shut down, its benchmark finished, rendering kept
failing, the device was lost) fails the call in flight with the reason and
leaves the server ready to open another; `session-close` still returns its end and errors. A panic ends the
server. The graphics API and graphics validation are the process's, set on the
command line. The `play` verb stands in for a player: for as long as it runs it
puts its own keys, clicks and mouse motion in place of the window's sampled
input, one packet a frame.

Every other tool is a **verb** the open session answers. The engine snapshots
state once per frame through a frame hook, and a verb that reads is answered
from that snapshot; one that changes the world queues its work for the next
frame. Verbs cover the application, loaded content, performance, the camera,
rendering, the world, animation, and settings. [api.md](../../user/api.md) lists every tool
with its parameters; it is generated from the tables that check every call.

A shipped player has no API and cannot be inspected or driven remotely.

## 26.3 Hot reload

In dev sessions a file watcher raises reload signals for textures, LUTs, environment
maps, mesh payloads, animations, world shaders, and SDF volumes, decoding off the main
thread. Saves made before a frame takes a signal share one reload.

A save of the world file or a story it imports compiles the world in memory; a world
that fails to compile keeps running. Entries are matched by `$id`, else by type and
args, and each changed one goes to an applier for its type: prop transforms, materials
and cutoffs, material values, directional lights, fog, procedural meshes, and stories,
which keep their play position. A prop is added or removed in place when a running
prop already draws its mesh or model and no other entry names a removed one. A dev
run reserves room at startup for geometry, material rows and texture pool slots
added later, so an added texture, material, model, mesh source (a mesh, procedural
mesh or mesh file) and a prop drawing a mesh or model are added in place too, as
long as no added entry lands ahead of a loaded one of the same handle kind, the
reserved room holds it, the texture is sampled by the scene rather than drawn flat,
and no material the prop draws with is see-through glass. Point, spot and area lights,
skinned meshes, animation clips and graphs, behaviors, and variables are added in place
as well. Lights and skinned meshes draw on room reserved at startup, and neither can be
added once a planet world has moved to another simulated frame. A skinned mesh with a
capsule, and a behavior that plays a sound in a world that started with none to play,
restart the world instead. Any other addition or
removal (a fog line included), an edit no applier takes, or entries that changed
order, restarts the world from the compile in the same window,
keeping the camera unless the save edits it. A world that fails to start gives way to
a rebuild of the one that ran. Engine shaders reload from the source checkout per backend. A dev
session never reads blobs a build wrote; those refresh only through an explicit build.
