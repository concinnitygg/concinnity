<!-- Auto-generated - do not edit. -->

# Concinnity API

The tools the Concinnity server serves, which
[`cn serve`](cli.md#cn-serve) or
[`cn mcp`](cli.md#cn-mcp) runs, for opening an application and
inspecting, editing and driving it from outside.
Only this machine can reach them, and an exported application serves none.

Each is a Model Context Protocol (MCP) tool. An MCP client spawns
[`cn mcp`](cli.md#cn-mcp) and speaks to it over stdin and
stdout. Any HTTP client can post a call to the server's `/mcp` with its token.
The server records its port and token in `server.json` in the tool's per-user
folder, `~/.concinnity` (`%USERPROFILE%\.concinnity` on Windows). The token
changes each time it starts:

```sh
RECORD="$HOME/.concinnity/server.json"
PORT=$(jq .port "$RECORD")
TOKEN=$(jq -r .token "$RECORD")
curl -H "Authorization: Bearer $TOKEN" http://127.0.0.1:$PORT/mcp -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"session-open","arguments":{"file":"arena.jsonl"}}}'
curl -H "Authorization: Bearer $TOKEN" http://127.0.0.1:$PORT/mcp -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"camera-set","arguments":{"position":[0,2,5]}}}'
```

The server's page calls the same tools at `/api`, with methods of its own that
read and change the tool's settings and projects and describe the machine the
server runs on, and reads a live feed of sessions, status lines and log lines
at `/events`. Both take only the page's own token, which `server.json` does not
hold, so no MCP client reaches them: the server prints it in the page's address
when it starts, and a page it opens swaps a one-time code for it. The page can
turn MCP off, which refuses every call to `/mcp`; that applies at once and is
kept in the tool's [`settings.json`](settings.md). The running server owns that
file, so a change made to it by hand while the server runs is replaced by the
page's next change.

The server holds one session at a time. `session-open` starts one in a project
folder the server knows, or in the demo it downloads, and every tool outside
[Sessions](#sessions) needs it open. The application draws only while a call is
in flight, or when `session-step` asks for frames, so nothing moves between
calls, unless it was opened with `play`, which draws freely for a person to
play, or with `bench`, which benchmarks it. A session that ends by itself,
because its window closed, its benchmark finished or the GPU was lost, leaves
the server ready to open another. Each session runs in a process of its own,
so one that crashes or stops responding leaves the server running:
`session-status` says where it stands, and `session-close` always ends it. Before it compiles anything, `session-open`
from the server's page installs the pinned shader compiler when this machine
has none, unless the tool's settings turn `install_tools` off. From an MCP
client it installs nothing, and MCP clients are not offered `vendor-fetch`.

The result's text is a JSON object: `{"ok":true}` with the tool's own fields,
or `{"ok":false,"error":"..."}`. A failure a client can act on adds
fields: `session-open` refused for a missing shader tool adds
`"code":"missing_tool"` and the `component` that provides it. An agent
tells the person, who installs it from the server's page.

A tool marked read-only leaves the application as it is. A parameter is
optional unless marked required.

## Sessions

Opening, stepping and closing the session every other tool acts on.

### `session-open`

Open a session in a process of its own and draw its first frame: a .jsonl file compiled in memory, each save applied to the running world or restarting it, or the project's application cooked and played. One session is open at a time on this machine, and none beside a benchmark. It draws only while a call is in flight or when `session-step` asks, each frame a sixtieth of a second to the world however long it took, unless `play` or `bench` is set.

- `file`: A string. A .jsonl file to open, relative to the project folder, such as `arena.jsonl`. Defaults to the project's application.
- `app`: A string. The application to open, by its [`AppConfig`](assets/AppConfig.md) name. Defaults to the project's only one.
- `project`: A string. The project's folder, one the server knows: the folder it was started in, one listed in the tool's settings, or the one an MCP client was started in. Defaults to the folder the server was started in.
- `demo`: True or false. Open the demo in place of a project, downloaded first when this machine does not have it. Defaults to false.
- `width`: A non-negative integer. The window's width, given with `height`. Defaults to the world's own.
- `height`: A non-negative integer. The window's height, given with `width`. Defaults to the world's own.
- `window_mode`: One of `windowed`, `fullscreen`, `borderless`. How the window is presented. Defaults to the saved choice, else the world's own.
- `graphics_quality`: One of `auto`, `low`, `medium`, `high`, `ultra`, `custom`. The graphics quality preset, unsaved. Defaults to the saved choice.
- `vsync`: True or false. Wait for the display between frames, unsaved. Defaults to the saved choice.
- `hud`: True or false. Show the stats HUD. Defaults to the world's own.
- `play`: True or false. Draw frames freely, as `cn run` does, for a person to play. Defaults to false.
- `bench`: True or false. Benchmark the world, as `cn bench` does: draw frames freely through its benchmark, print what they cost where the server runs, and end. Defaults to false.

### `session-step`

Draw frames in the open session and wait until they have finished.

- `frames`: A non-negative integer. How many frames to draw. Defaults to 1.

### `session-status`

Report whether a session is open, with its state (starting, running, not_responding, stopping), the process it runs in, its world, graphics API, frames drawn and the errors it has logged, and the limits of the tool's settings that hold it under what it asks for as `capped`; or how the last one ended, when it ended by itself or crashed, with the process's exit and the end of its stderr. With none open, `opening` says one is waiting to open. Read-only.

### `session-close`

Shut the open session down, wait until it is torn down, and report how it ended, every error it logged, and how far the stop went as `stop`: `close`, `input` (its process ended once its input closed) or `kill` (its process was killed). A stop always ends the session. A session that ended by itself is reported the same way.

### `session-restart`

Stop the open session as `session-close` does, or take the last one that ended, then open it again as it was asked for, answering as `session-open` does.

## Third-party tools

The pinned third-party components this machine can install, as `cn vendor` fetches them.

### `vendor-list`

List the pinned third-party components this machine has a release for: each one's summary, pinned release, what of it is installed, and the terms it comes under. Read-only.

### `vendor-fetch`

Download one component's pinned release, check it against its pinned sha256 and install it, unless it is installed. Only the server's page may call it, so MCP clients are not offered it. Its progress is reported as status lines. An SDK applies the next time the server starts: `next_start` says so, and `stage_error` says why its libraries could not be staged.

- `name`: One of `dxc`, `tint`, `vulkan-validation`, `agility`, `fidelityfx`, `xess`, `streamline`. The component, as `vendor-list` names it. Required.
- `accept`: True or false. Accept the component's terms, which one whose terms are an agreement needs. Defaults to false.

## Page agent

The tools the agents a prompt on the server's page starts are offered: the coordinator reads the prompt and replies, sends a change to one worker or passes it on, the planner plans its tasks, and a worker carries out each one. Each is offered its role's tools alone, and MCP clients none of them.

### `docs`

Read the reference for this engine's version: the pages `topics` names, the pages that mention `search`, or with neither, every topic with a one-line summary. Read-only.

- `topics`: An array of strings. The pages to read, such as [`PointLight`](assets/PointLight.md) or `cli`.
- `search`: A string. A word to find the pages of.

### `reply`

Coordinator only. Answer the message yourself, when it needs no change to the project, such as a question. The prompt ends with `text` as what the user is told.

- `text`: A string. The reply for the user. Required.

### `fix`

Coordinator only. Send the request straight to one worker: a change to the project's code, docs or configuration, of any size, or a small change to something an application already has, which leaves its overall look alone, such as a jump that is too low or a lamp's color. Name the files you expect it to change or make. A worker that finds it needs more hands it to the planner.

- `title`: A string. What the user sees of the change: a few words, at most 60 characters. Required.
- `brief`: A string. What the worker changes, in full: what the user asked for and what you know of where it is. The user never sees it. Required.
- `files`: An array of strings. The files you expect it to change or make, named from the project's folder, such as `arena.jsonl` or `src/parse.rs`; or the folders they are in, such as `assets/areas/market`. Required.
- `docs`: An array of strings. The reference pages its worker needs, such as [`PointLight`](assets/PointLight.md).

### `to_planner`

Coordinator only. Pass the request to the planner, which splits it into tasks: a new application, a new part of one, a change to several of its parts or to its look, or anything you are unsure of.

- `note`: A string. What the planner should know of the request that the request does not say, such as how you read it. Leave it out when there is nothing.

### `plan`

Planner only. Plan the request in one call: the tasks workers carry out. Tasks run at once unless `after` says one waits for another. `direction` is the look every task keeps to, and `polish` adds a last task that looks at the whole application and improves what it sees. The plan is checked whole, and refused whole with why. With no tasks, `answer` is the reply to a request that needs no change. After a task fails, a new plan replaces the tasks not run yet.

- `tasks`: An array of objects with `title`, `brief`, `files`, `docs`, `after`. The tasks, at most 50, each started once the tasks its `after` names are done.
- `title`: A string. For a request for a new application, in its first plan: what the application is called, a few words that fit the request, such as `Island Hop`. The server names its file and its [`AppConfig`](assets/AppConfig.md) from it. Leave it out otherwise.
- `direction`: A string. The look every task of the request keeps to, told to each worker: the style, the palette, the light, the scale, where things are and what the user first sees. A few sentences, at most 2000 characters. Give it when several tasks build what is seen or the request changes the look, and always whole, with where any new parts stand, as it replaces the look the application has. Leave it out otherwise.
- `polish`: True or false. Whether, once every task is done, a last task looks at the whole application through its own camera and improves how it looks, changing what the other tasks wrote. For a request with several tasks that build what is seen; leave it out for a small change.
- `answer`: A string. With no tasks: the reply for the user, or why the request ends.

### `hand_back`

Coordinator's change only. Hand the request to the planner, when it needs more than one worker: a new application, a new part of one, a change to several of its parts or to its look. What you changed stays, and the planner plans the request with `why`.

- `why`: A string. What the request needs that one worker cannot give, in a sentence or two. Required.

### `check`

Worker only. Validate every `.jsonl` file of the applications without cooking, each included file within the files that include it, and list each problem by its file and line, one found in many assets of a file as one line with all their lines: `problems` are in lines you wrote, or a file you made that no application includes, and yours to fix, `appeared_elsewhere` are new in lines you have not written, `other_tasks` are in lines another running task of the request wrote, `not_yours` were there before the request began, in lines you have not written, or were left by a task that failed, and `unused` names the areas and files no application includes, whose problems are left out unless this request wrote there. `no_longer_included` lists files an application included when your task began or since, and none does now. Read-only.

### `look`

Worker only. Draw what your task has made and see it: its areas alone on a stage with a floor and a sky, framed from each view in `views`. With the view `opening`, or when you wrote nothing in `assets/areas/`, it is the whole application instead, as far as every task has built it: `opening` is what the user first sees, through the application's own camera, and the other views frame what you wrote within it, drawn without its HUD and screens. Answers with a picture for each. A task gets three looks, and one waits up to a minute while the user plays. Read-only.

- `views`: An array of strings. The views to take: `opening`, `front`, `three-quarter` and `top`. Defaults to `front` and `three-quarter`, or to `opening` for a task that looks at the whole application.

### `play`

Worker only. Play the whole application as a player does, as far as every task has built it, to see that what you made works: it starts afresh, as for a new player, presses the keys, clicks and looks around as `inputs` say, and reads the variables and positions you name on the way. Answers with `samples` over the play, the lowest and highest value of each as `ranges`, `errors` when the application logged any, and a picture for each of `pictures`. A sample says `menu` while an open screen keeps the keys from the world, and `dropped` lists each input that would do nothing for a player, such as a click while the mouse steers the camera. A task gets eight plays, and one waits up to a minute while the user plays. Read-only.

- `seconds`: A number. How long to play, in the world's seconds, at most 30. Required.
- `inputs`: An array of objects with `at`, `for`, `key`, `click`, `turn`. What the player does: each entry one of `key`, `click` or `turn`, at most 200, and several may go on at once. Defaults to nothing, which only watches.
- `variables`: An array of strings. The world variables to read, by name. Defaults to none.
- `positions`: An array of strings. The assets whose positions to read, by `$id` or `<Type>#<ordinal>`: what a behavior's `position` reads, so a prop, a character or a camera. Defaults to none.
- `every`: A number. Seconds between samples, of which there are at most 60. Defaults to 0.5.
- `pictures`: An array of numbers. The moments to see, in seconds from the start, at most three. Defaults to the end.

### `ask`

Ask the user one question, offering up to four short choices where they fit, then end your turn. Their answer comes as the next message. With `issue`, no task starts until they have answered, and a plan sent before it is dropped. Read-only.

- `question`: A string. The question, in a sentence. With `issue`, say first what will not be built as asked and why. Required.
- `choices`: An array of strings. Short answers the user can pick, at most four.
- `issue`: True or false. Whether you cannot or will not build what the user asked for, or would build something materially different. Leave it out for any other question.

### `done`

Worker only. Finish your task: a short summary for the user, the decisions later tasks and requests must keep to, such as names, places, styles and choices the user made, and the problems you saw and leave. The server then checks the project.

- `summary`: A string. What was done, in a sentence or two. Required.
- `decisions`: An array of strings. Decisions to keep, each a short sentence.
- `unsolved`: An array of strings. Problems you saw and did not fix, such as one in another task's part, each a short sentence that names the file or the id. Later tasks are told of them; say in the summary what the user should know.

### `read`

Read a file of the project, each line numbered: from line `offset`, `limit` lines, at most 2000. A PNG, JPEG, GIF or WebP picture is shown. Paths are named from the project's folder, such as `assets/areas/market/market.jsonl` or `src/main.rs`. Any file in the project's folder can be read, hidden ones too, and none outside it. Read-only.

- `path`: A string. The file, named from the project's folder. Required.
- `offset`: A non-negative integer. The line to start at, counted from 1.
- `limit`: A non-negative integer. How many lines to read.

### `find`

Name the project's files whose path matches `pattern`: `*` and `?` within a name, `**` across folders, such as `assets/areas/**/*.jsonl`. A pattern with no `/` matches a file's name in any folder. `.git`, `node_modules`, `target` and folders tagged as caches are passed by, and so are links. Read-only.

- `pattern`: A string. The pattern, such as `*.jsonl`. Required.

### `search`

List each line of the project's files that holds `text`, as `path:line: line`, at most 200. Case is ignored unless `text` has a capital. `files` keeps it to the files a pattern matches, as `find` takes it, and it passes by what `find` does. Read-only.

- `text`: A string. The text to find: words, not a pattern. Required.
- `files`: A string. A pattern of the files to look in.

### `write`

Worker only. Write a whole file, making it and its folders if need be. Any file in the project's folder may be written, but none in a `.git` folder. Read a file that is there already first: a write over one you have not read, or that has changed since, by the user or by another task, is refused. Then read it again and make your change to what it holds now.

- `path`: A string. The file, named from the project's folder. Required.
- `content`: A string. All of the file's text. Required.

### `edit`

Worker only. Replace `old` with `new` in a file: the one place `old` is, or every place with `all`. Copy `old` exactly from a read, with enough of the lines around it to be found once. Read the file first: an edit of one you have not read, or that has changed since, by the user or by another task, is refused. Then read it again and edit what it holds now.

- `path`: A string. The file, named from the project's folder. Required.
- `old`: A string. The text to replace, exactly as it is. Required.
- `new`: A string. The text to put in its place. Required.
- `all`: True or false. Replace every place `old` is.

### `delete`

Worker only. Delete a file of the project, not a folder or a link, and none in a `.git` folder. Read it first, even a picture or a file that is not text: deleting one you have not read, or that has changed since, by the user or by another task, is refused. The user's Undo brings it back.

- `path`: A string. The file, named from the project's folder. Required.

### `move`

Worker only. Move or rename a file of the project, not a link, making the folders it goes in. Read it first, even a picture or a file that is not text: moving one you have not read, or that has changed since, is refused, and so is moving it onto a file that is there. Nothing in a `.git` folder is moved, nor anything into one.

- `path`: A string. The file, named from the project's folder. Required.
- `to`: A string. Where it goes, named from the project's folder, where no file is. Required.

## Application

The running application itself.

### `ping`

Check that the app answers; replies with a pong. Read-only.

### `state`

Report the current frame, the quality preset the player chose (null until one is), whether a requested reload has yet to land, the system and component counts, and the running system names. Read-only.

### `shutdown`

Cancel the run loop's shutdown token so the engine exits cleanly on its next iteration.

## Content

What the running world has loaded, and reloading it from source.

### `assets`

Report how many instances of each component the running world holds, keyed by discriminant. Read-only.

### `names`

Report the build's asset id to handle table, indexed by id: each asset's `$id`, or `<Type>#<ordinal>` for an anonymous one. Read-only.

### `streaming`

Report streaming residency for the texture, mesh, and chunk pools, plus the memory back-off reading. Read-only.

### `reload-shaders`

Queue a rebuild of every built-in render pipeline from disk-resident shader source.

### `reload-assets`

Queue a re-decode of file-backed textures and a reload of world, animation, and shader stage sources.

## Performance

Where time and memory go.

### `memory`

Report the allocation layer's heap counters, per-tag ledger, and busiest size class. Read-only.

### `budget`

Report the resolved thread and memory budgets alongside the current resident set size. Read-only.

### `profile`

Report last-frame CPU time per system plus render draw-call, object, per-pass GPU timings, and the CPU's blocked-on-GPU time. `render.content` counts draws and triangles per kind of content, for the camera's view (`main`) and for the shadow maps (`shadow`, summed over `shadow_views`); `counted` is `pre-cull` for content handed to the GPU cull (an upper bound: what the cull kept is not counted) or `drawn` for draws the engine issued itself, and `triangles` is null where none are counted. `render.content` is null on a backend that does not count (WebGPU). Decals, SDF volumes, lines, sky and clouds are not listed, and reflection, probe and grass pre-pass redraws are not added. Read-only.

### `cull-status`

Read the GPU cull's per-object status buffer back and report how many objects were drawn, frustum-culled, Hi-Z-rejected, or redrawn by the disocclusion pass. Read-only.

### `passes`

List every render graph pass with whether the last frame ran it, and the layer and condition that decided it. Read-only.

## Camera

The active camera.

### `camera-get`

Report the active camera's position, yaw, pitch, vertical field of view, near plane, and view distance (null when unlimited). Read-only.

### `camera-set`

Teleport the active camera to a pose, optionally changing its field of view.

- `position`: An array of 3 numbers. World-space position. Defaults to the origin.
- `yaw`: A number. Yaw in radians. Defaults to zero.
- `pitch`: A number. Pitch in radians. Defaults to zero.
- `fov_y_degrees`: A number or null. Vertical field of view in degrees; omit to leave it untouched.

### `camera-move`

Apply a per-frame camera pose delta over a span of frames so the renderer sees sustained motion.

- `forward`: A number. Per-frame offset along the look direction, in world units. Defaults to zero.
- `right`: A number. Per-frame offset along the right vector, in world units. Defaults to zero.
- `up`: A number. Per-frame offset along the up vector, in world units. Defaults to zero.
- `yaw`: A number. Per-frame yaw delta in radians. Defaults to zero.
- `pitch`: A number. Per-frame pitch delta in radians. Defaults to zero.
- `frames`: A non-negative integer. How many frames to apply the delta for. Defaults to zero, which holds until camera-stop.

### `camera-stop`

Clear any camera motion left running by camera-move.

### `camera-frame`

Point the active camera at named assets, at the distance that fits everything they and their children draw.

- `names`: An array of strings. The assets to fit: each a `$id`, or an anonymous asset's label such as `Prop#0`. A Prop that places a prefab stands for everything it places. Required.
- `yaw`: A number. The yaw to look along, in radians. Defaults to zero, which looks down -Z.
- `pitch`: A number. The pitch to look along, in radians; negative looks down. Defaults to zero.
- `margin`: A number. Room to leave around them, as a share of their size. Defaults to 0.1.

## Rendering

The window, the image drawn in it, and screenshots of it.

### `screenshot`

Capture the next frame drawn to a PNG file, the same frame on every graphics API.

- `path`: A string. Destination PNG path (.png); a missing directory is created. Required.
- `ui`: True or false. Whether the HUD and the screens are drawn in the picture. Defaults to true.

### `screenshot-burst`

Capture consecutive frames, one per frame with none skipped, to numbered PNG files and return each file with the frame index it was asked on.

- `dir`: A string. Directory the PNGs are written to, created if absent. Required.
- `count`: A non-negative integer. Frames to capture, 1 to 64. Defaults to 16, two TAA jitter cycles.
- `prefix`: A string. File basename; frame i is `<prefix>_<i>.png`. Defaults to 'frame'.

### `window-size`

Resize the window's content area, the way dragging its edge does. A borderless or fullscreen window keeps the display's size and ignores it.

- `width`: A non-negative integer. Width in logical units, 1 to 16384. Required.
- `height`: A non-negative integer. Height in logical units, 1 to 16384. Required.

### `window-mode`

Present the window as a desktop window, a borderless window filling the display, or exclusive fullscreen, the way the settings menu's window mode does, without persisting it.

- `mode`: One of `windowed`, `fullscreen`, `borderless`. Window mode. Required.

### `view-set`

Show one stage of the frame in place of the lit image.

- `mode`: One of `lit`, `unlit`, `wireframe`, `normals`, `roughness`, `occlusion`, `depth`, `motion`, `reactive`. View mode; lit restores the shipping image. Required.

### `show-set`

Turn one feature pass on or off for the frame.

- `flag`: One of `shadows`, `fog`, `bloom`, `ssgi`, `reflections`, `lines`, `reactive`. Show flag. Required.
- `state`: One of `on`, `off`. Whether it shows. Required.

## World

What the running world holds, and its story.

### `decal-add`

Place a decal in the running world and return the slot id that removes it.

- `texture`: A string or null. Texture asset name; omit for a decal of the tint alone.
- `position`: An array of 3 numbers. World-space position. Defaults to the origin.
- `rotation_deg`: An array of 3 numbers. Euler rotation in degrees. Defaults to no rotation.
- `size`: An array of 3 numbers. Projection box extents. Defaults to one unit on each axis.
- `tint`: An array of 4 numbers. Linear RGBA tint. Defaults to opaque white.

### `decal-remove`

Remove a decal previously placed by decal-add.

- `id`: A non-negative integer. Slot id returned by decal-add. Required.

### `emitter-add`

Place a particle emitter in the running world and return the slot id that removes it. An omitted parameter takes the [`ParticleEmitter`](assets/ParticleEmitter.md) asset's default.

- `texture`: A string or null. Particle texture asset name; omit for the built-in texture.
- `position`: An array of 3 numbers. World-space position. Defaults to the origin.
- `direction`: An array of 3 numbers. Emission direction.
- `spread_deg`: A number. Cone half-angle around the direction, in degrees.
- `speed_min`: A number. Lower bound of the initial particle speed.
- `speed_max`: A number. Upper bound of the initial particle speed.
- `lifetime_min`: A number. Lower bound of the particle lifetime, in seconds.
- `lifetime_max`: A number. Upper bound of the particle lifetime, in seconds.
- `gravity`: An array of 3 numbers. Constant acceleration applied to every particle.
- `spawn_rate`: A number. Particles emitted per second.
- `max_particles`: A non-negative integer. Ceiling on live particles for this emitter.
- `size_start`: A number. Particle size at birth.
- `size_end`: A number. Particle size at death.
- `color_start`: An array of 4 numbers. Linear RGBA color at birth.
- `color_end`: An array of 4 numbers. Linear RGBA color at death.

### `emitter-remove`

Remove a particle emitter previously placed by emitter-add.

- `id`: A non-negative integer. Slot id returned by emitter-add. Required.

### `despawn`

Remove an authored placement and its descendants from the running world.

- `target`: A string. Placement to remove, by `$id` or `<Type>#<ordinal>`. Required.

### `reparent`

Move an authored placement under a new parent, or detach it to a root.

- `target`: A string. Placement to move, by `$id` or `<Type>#<ordinal>`. Required.
- `parent`: A string or null. New parent placement name; omit to detach the target to a root.

### `spawn`

Instantiate a runtime copy of an authored placement at a given pose.

- `template`: A string. Placement to copy, by `$id` or `<Type>#<ordinal>`. Required.
- `name`: A string. Name for the new instance; one no asset is known by. Required.
- `position`: An array of 3 numbers. World-space position. Defaults to the origin.
- `rotation_deg`: An array of 3 numbers. Euler rotation in degrees. Defaults to no rotation.
- `scale`: An array of 3 numbers. Scale on each axis. Defaults to unit scale.
- `lifetime`: A number or null. Seconds before the instance despawns itself; omit to keep it alive.

### `story`

Drive the story system with one control action, the way a stage click or key press does.

- `action`: One of `start`, `continue`, `advance`, `choose`, `slot`, `auto`, `skip`, `log`, `save`, `load`, `pause`, `settings`, `settings_back`. Story control action. Required.
- `option`: A non-negative integer. Index for the choose and slot actions. Defaults to zero.

### `play`

Play the running world for a while: press keys, click and look around as a player does, in place of the window's own keyboard and mouse, and read variables and positions on the way. Replies with `samples` taken as it goes, the lowest and highest value each had in any frame as `ranges`, `menu` in each sample taken while an open screen keeps the keys from the world, and in `dropped` each input a player at the window could not have made, such as a click while the mouse steers the camera.

- `seconds`: A number. How long to play, in the world's seconds, at most 30. Required.
- `inputs`: An array of objects with `at`, `for`, `key`, `click`, `turn`. What the player does: each entry one of `key`, `click` or `turn`, at most 200, and several may go on at once. Defaults to nothing, which only watches.
- `variables`: An array of strings. The world variables to read, by name. Defaults to none.
- `positions`: An array of strings. The assets whose positions to read, by `$id` or `<Type>#<ordinal>`: what a behavior's `position` reads, so a prop, a character or a camera. Defaults to none.
- `every`: A number. Seconds between samples, of which there are at most 60. Defaults to 0.5.
- `pictures`: An array of objects with `at`, `path`. Frames to save as pictures, at most 16. Defaults to none.

## Animation

One skinned mesh's animation.

### `anim-crossfade`

Ramp a skinned mesh's clip blend weights toward new values over a duration.

- `target`: A string. Skinned mesh asset name, as reported by the names command. Required.
- `weights`: An array of numbers. Per-clip blend weights; the length must match the target's clip count. Required.
- `duration_secs`: A number. Ramp duration in seconds. Defaults to zero, which snaps to the new weights.

### `anim-param`

Set one animation graph parameter on a skinned mesh.

- `target`: A string. Skinned mesh asset name, as reported by the names command. Required.
- `name`: A string. Graph parameter name. Required.
- `value`: A number. New parameter value. Defaults to zero.

### `anim-state`

Report a skinned mesh's animation state, clock, fade progress, blend weights, and parameters. Read-only.

- `target`: A string. Skinned mesh asset name, as reported by the names command. Required.

## Settings

The player's settings, each named by its [SettingKey](assets/SettingKey.md).

### `quality-set`

Step the quality preset, a quality feature toggle, or a quality knob live, the way the settings menu does. A setting a launch flag fixed for the run, or one disabled in this run, such as one the device cannot provide, is refused.

- `setting`: One of `graphics_quality`, `ssao`, `ssr`, `ray_traced_reflections`, `rt_reflection_shadows`, `ssgi`, `auto_exposure`, `aa_mode`, `ssgi_resolution`, `ssgi_rays`, `rt_reflection_resolution`, `reflection_blur_resolution`. Quality setting key. Required.
- `op`: One of `next`, `prev`. Cycle direction. Defaults to next.

### `rebind`

Bind one gameplay action to a different key, the way a settings menu capture does.

- `setting`: One of `key_forward`, `key_backward`, `key_left`, `key_right`, `key_sprint`, `key_jump`, `key_descend`, `key_interact`. Action to bind. Required.
- `key`: A string. Input key variant name, such as W, Space, Shift, Num1, or Up. Required.
