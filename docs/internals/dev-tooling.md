# Dev tooling

What `cn` is made of: `concinnity-api` does the work (authoring, the API and its
verbs, sessions, hot reload, and the generated reference docs), and
`concinnity-cli` is the command line and the HTTP server in front of it. The
spec's [developer tooling](spec/developer-tooling.md) section describes the
behavior; the [CLI reference](../user/cli.md) and [API reference](../user/api.md) list
every command and tool.

None of this ships in a player, and the engine knows nothing of it. The seam
is the run loop: a dev session's loop ticks a `FrameHook` (`frame_hook.rs`)
once per frame on the main thread with the live world.

## Map

In `concinnity-cli`:

| Area         | Where             | Does                                                                                 |
| ------------ | ----------------- | ------------------------------------------------------------------------------------ |
| Command tree | `cli/commands.rs` | Every subcommand and its arguments (clap). Parsing only.                             |
| Dispatch     | `cli/dispatch.rs` | Routes a parsed command to its implementation.                                       |
| Commands     | `command/`        | The subcommands that print what `concinnity-api` answers.                            |
| Server       | `server/`         | The HTTP server behind `cn serve` and `cn mcp`, its client, and `cn mcp` over stdio. |
| Web run      | `web/`            | `cn run --platform web`: the build and the server a browser plays it from.           |
| Update       | `update/`         | `cn update`.                                                                         |

In `concinnity-api`, which the paths in the rest of this page start from:

| Area            | Where                  | Does                                                                                      |
| --------------- | ---------------------- | ----------------------------------------------------------------------------------------- |
| Projects        | `project/`             | A project's folder: its applications, their files and names, and its outputs.             |
| Authoring       | `authoring/`           | The in-memory build and file edits that both commands and the API call.                   |
| Run loop        | `run/`                 | `cn run` and `cn bench`.                                                                  |
| Sessions        | `session/`             | A world run in process and driven from another thread, one at a time.                     |
| Verbs           | `verbs/`, `catalog.rs` | The tools the API serves. See [API verbs](#api-verbs).                                    |
| Transports      | `transport/`           | The MCP protocol, apart from HTTP.                                                        |
| Backend         | `backend.rs`           | The sessions, prompt, exports and feed behind `cn serve` and `cn mcp`, apart from HTTP.   |
| Page export     | `export/`              | The page's export of an app, run in its own process.                                      |
| Child processes | `child/`               | The processes a server starts, each this program run again, and what each one does.       |
| Page agent      | `agent/`               | The page prompt: a coordinator, a planner and workers. See [Page agent](agent/README.md). |
| Hot reload      | `hot_reload/`          | Watches sources and world files and applies saves to the running world.                   |
| Reference docs  | `docs/`                | Generates the reference pages under `docs/user/` from the build.                          |
| Export          | `bundle/`              | Packages an application with the player, for `cn export` and the page.                    |
| Agent skill     | `skill/SKILL.md`       | The skill `cn` installs into an app project for coding agents.                            |

Commands and API verbs share the authoring layer: it returns values and
errors, and each front end formats them. Keep logic there, not in a command or
a verb.

## API verbs

Each verb is one MCP tool, declared once in `verbs/` beside its handler as a
`Verb`: name, topic, description, read or mutating access, and typed
parameters. `catalog.rs` collects every verb into the table each call goes
through, and arguments are checked against the parameters before the handler
runs.

A reading verb answers from the snapshot `ApiHook::tick` takes each frame. A
verb that needs the world, a system or the render backend queues a closure that
runs on the engine thread, and waits a few frames at most for its result.

The server opens each session in a child process (`host`). It starts its own
program again with a first argument that marks a child, as it does to export, to
cook and to watch an agent. `child::run`, the first thing `main` calls, does what
the rest of the arguments ask.

To add a verb: declare it in the matching `verbs/` module, write its
handler, test it, and regenerate the reference docs so `docs/user/api.md` picks it
up.

## Hot reload

`hot_reload/driver.rs` runs once per frame from a `FrameHook`. A filesystem
watcher raises signals; decoding and compiles happen off the frame thread; the
result is applied on it.

A saved world file is recompiled and diffed against the running world
(`world_diff.rs`). Each changed entry goes to the applier for its asset type in
`appliers/`, which updates the running entity or resource, or declines with a
reason. If any entry has no applier or is declined, the world restarts from the
save. Added textures, materials and mesh sources keep the handles the compile
gave them only when no added entry precedes a loaded one of its kind
(`handle_order.rs`); their images, rows and geometry go into the headroom a dev
run reserves at startup (`live_preview::MESH_HEADROOM`, `MATERIAL_ROWS`,
`texture::TEXTURE_SLOTS`). Additions apply in the order they refer to each other
(`rank` in `world_reload.rs`), so a material finds the texture it samples and a
clip the mesh it animates. An added texture joins the watcher's catalog and the
render verbs' name table. A prop on a model no running prop draws places each
sub-mesh and draws it with the sub-mesh's material. Shaders and SDF fields have
their own recompile paths (`shader/`, `sdf/`).

The other live additions:

- A point, spot or area light repacks the world's whole light set and rewrites
  the renderer's tables, which a dev run sizes past the world's own lights
  (`live_preview::lights::LIGHT_HEADROOM`, with its own count of shadowed
  spots).
- A skinned mesh is appended to a copy of the shared skinned buffers and the
  whole set is uploaded again, with the running poses and morph targets put
  back. Its slot and its `max_instances` copies come out of
  `live_preview::skinned::SKINNED_HEADROOM`. One with a `capsule` is declined,
  since the physics makes character bodies only as the world starts. WebGPU
  draws no skinned meshes, so there any added one is declined and the world
  restarts.
- A clip or an animation graph goes to the animation system through
  `install_added`, the same path its `init` takes.
- A behavior or a `Variables` is pushed into the world, where the behavior
  system recompiles on its next step. One that plays a sound is declined when
  the world started without queuing every clip.

A dev run builds the behavior and animation systems even when the world has
nothing for them, so a save can add the first one.

## Generated reference docs

The `docs` module generates `docs/user/cli.md`, `docs/user/api.md` and
`docs/user/assets/` from the clap command tree, the verb table and the asset
schemas. The command line's page comes from `concinnity-cli`
(`cli/reference.rs`), which adds it to the topics. `xtask` writes or checks the pages. How and when to regenerate them is in
[Building](../development/building.md#generated-docs).

The site in `apps/marketing` publishes everything under `docs/user/` and
nothing else (`DOCS_DIR` in `apps/marketing/site/docs/pages.ts`).
`docs/internals/` (the spec included) and `docs/development/` stay in the
repository only.
