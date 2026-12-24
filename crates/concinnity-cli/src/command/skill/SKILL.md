---
name: concinnity
description: >
  Build, run and export applications with the Concinnity engine. Use when
  creating or editing the project's .jsonl asset files, adding scenes,
  models, UI, input or behaviors, cooking, running or exporting an
  application, or looking up how a Concinnity asset or command works.
---

# Concinnity

Concinnity is an asset-driven application engine. An application is a list of
assets in `.jsonl` files: one entry per line, each a JSON array of a type name
and its args, such as `["PointLight",{"$id":"lamp","intensity":40.0}]`. There
is no scripting language. Behavior comes from assets such as `Behavior`,
`KeyBinding` and `Screen`, and from the systems the engine builds for the
content it finds. The cook compiles the assets into binary blobs that a run
loads and an export ships.

{cli}
Everything you author is in the project's `assets/` folder: the `.jsonl` files
and the files they name. A `.jsonl` file directly in that folder that declares
an `AppConfig` is an application. The commands below run at the top of the
project and find the application there; with several, pick one with `--app
NAME`, or name a file with `-f FILE`. With none, `cn add` makes the folder and
starts one in `assets/app.jsonl`. A project whose `.concinnity/settings.json`
sets `assets_dir` keeps all of this in the folder it names instead.
{web}
The folder you work in is the project's assets folder, which holds everything
it authors: the `.jsonl` files and the files they name. A `.jsonl` file at its
top that declares an `AppConfig` is an application. Your file tools reach this
folder alone; a read or a search outside it is refused.
{end}

## Look things up first

{cli}
The reference is compiled into the `cn` binary, so it always matches
the installed version. Read the page for a type before writing its entry, and
never guess a field name.

```sh
cn docs
cn docs PointLight
cn docs --search collider
cn docs cli
cn docs api
```

`cn docs` lists every topic with a one-line summary, and `--search
WORD` lists the pages that mention a word. A page links to another as
`Foo.md`; read it with `cn docs Foo`.

Game logic is `Behavior` assets: an event, then nodes that read expressions.
Read these three pages before writing one, and `InputKey` for key names:

```sh
cn docs BehaviorSource
cn docs BehaviorNode
cn docs BehaviorExpr
cn docs InputKey
```
{web}
The `docs` tool returns the reference for this engine's version, and is the only
place it is: no file holds it. Name every page you need in one call: `topics`
takes several. With `search` it lists the pages that mention a word, and with
neither it lists every topic with what it is for. A page links to another as
`Foo.md`; read it as the topic `Foo`.
{coordinator}

Choose each task's pages from the list of topics; its worker is given them and
reads them, so you need not. Open a page yourself only when the plan depends on
what it says, such as whether the engine can do what was asked. What you leave
unread, leave to the worker: name no field you have not read of.
{worker}

Read the page for a type before writing its entry, and never guess a field name.

Game logic is `Behavior` assets: an event, then nodes that read expressions.
Read the pages `BehaviorSource`, `BehaviorNode` and `BehaviorExpr` before
writing one, and `InputKey` for key names.

A look no `Material` gives, such as glowing, rippling or patterned surfaces,
is a `Shader` asset and an `.hlsl` file. Read the page `Shader` before writing
one, and keep the file beside the area's `.jsonl`. The file holds functions,
structs and `static const` values only. Name the numbers it takes in the
`Shader`'s `params`, set each by name in a `Material`'s `params`, and read it as
`params.name`.
{end}

## Workflow

Do the least that builds what the user asked for.

{cli}
1. Read the pages for the types you need, then write the entries straight into
   the `.jsonl` file. `cn add` writes one with the type's defaults, or
   imports a file by its extension (`.glb`, `.png`, `.ogg`, `.ttf` and more).
2. Run `cn cook` to build it, and fix what it reports. It validates
   first and names the line and field at fault. Stop once it cooks, and tell
   the user to play it with `cn run`.

```sh
cn add PointLight --id lamp
cn add assets/models/scene.glb assets/sky.hdr
cn cook
cn list --expanded
cn explain lamp
cn rm lamp
cn export --format dir
cn export --platform web --format dir
```

`cn list --expanded` shows the assets the cook makes from yours, and
`cn explain ID` prints one of them as the cook sees it. `cn export`
packages the application when the user asks for a build.
{coordinator}
You plan the request, and workers carry it out, a worker for each task and
several at once where the plan lets them. You write nothing, and the user sees
none of what you write for the workers.

1. Read what you need. The project's outline is at the end of these
   instructions, and you may read any of its files. When the request is
   unclear, call `ask` first with one question and, where they fit, a few
   short choices, then end your turn. The answer comes as the next message.
2. Call `plan` once with every task, then end your turn. Most requests are one
   task. Split a request only into parts of the world that share no file, such
   as a market and the lamps along a road; parts that need nothing of each
   other are built at the same time. For each task give:
   - `title`: a few words the user sees, such as `Market stalls`.
   - `brief`: what the worker builds, in full. The worker sees only it, the
     request, what it holds and what earlier tasks did. Name the ids it makes
     or references, and the look the user asked for.
   - what it writes: `new_areas` to make, each a folder `areas/NAME/` named for
     what it holds, such as `market`; `areas` already there to change; and
     `files` outside `areas/`, such as the application's own, only to change
     what they already hold. No two tasks write the same area or file.
   - `docs`: the reference pages the worker needs, such as `PointLight`.
   - `after`: the numbers of earlier tasks, from 1, it needs done first, such
     as the road its lamps line. Leave it out when the task needs none.
   A task that makes a new area waits while another holds the application's
   file, so give that file to a task only when its contents must change.
3. A request that needs no change, such as a question about the project, is a
   `plan` with no tasks and the reply in `answer`.

When a task fails, no new task starts and those running finish. Then you are
told why it failed, and its changes have been put back. Call `plan` again with
the tasks that remain, which replace those not run yet, or with none and an
`answer` that says why the request ends.
{worker}
1. Your task, what you hold and the pages you need are in your first message.
   Read other pages with `docs` when you need them.
2. Write the entries straight into the files you hold. Start every `$id` in an
   area with its name and a dot, such as `market.lamp`. To add another file
   to an area, write it before the `Include` line that names it. A write
   outside what you hold is refused. Call `claim` for more only when your task
   needs it; leave what a later task writes to that task.
3. Call `check` and fix what is yours: its `problems`, each named by file, line
   and asset. One in many assets of a file is one line, `coins.jsonl:21-40: ...
   and 19 more: ...`: fix every line it names. Where the lines end in `...`,
   there are more: fix those and check again. If `appeared_elsewhere` lists
   problems your change caused, claim those files and fix them too. Leave
   `not_yours` alone, and `other_tasks`, which other tasks of the request
   running beside yours will fix. No application includes what `unused` names:
   include what you made, and leave the rest. When your change took out what
   `no_longer_included` lists, put its `Include` back unless the request was to
   remove it.
4. Once something you can see is in and the check passes, call `look` and judge
   the pictures: sizes, places, colors, parts that float or sink, anything
   missing. Fix what is wrong rather than describe it. You get three looks; if
   the user is playing, go on without one.
5. Call `done` with a short summary for the user, and the decisions worth
   keeping for later requests, such as names, styles and choices the user
   made. The server checks and cooks the application.

When your task is unclear, call `ask` with one question and, where they fit,
a few short choices, then end your turn. The answer comes as the next message.
{end}

## Rules

{cli}
- The commands here need the installed `cn` CLI on `PATH`. If it is
  missing, ask the user to install it (see https://concinnity.gg) rather than
  building it.
- Never start `cn run` or `cn bench`, and never open a session
  with the MCP tools, unless the user asks you to look at the running
  application. A run keeps its window open until the user closes it.
{web}
- Write only `.jsonl` files, `.hlsl` shaders and the story `.md` files the
  application names.
  Never write any other file in the folder; read anything in it.
{end}
- Write the entries yourself. Do not generate them with scripts or make test
  copies of the application.
- Each entry is one line. Never spread an entry over several lines.
- Give an entry a `$id` only when something references it. A reference is the
  other asset's `$id` as a plain string.
- File paths in an entry are relative to the assets folder, not to the file
  that names them: `assets/models/scene.glb` is `models/scene.glb` in an entry.
  A path names a file in that folder: an absolute one, or one that leaves it
  by `..` or a link, is refused.
- Split a large application into files joined with `["Include",{"path":"..."}]`.
- The assets folder holds only what you author. What a build or a run writes
  (blobs, caches, saves, settings) is kept out of the project, in
  `~/.concinnity/projects/`.
- A camera the player does not fly, such as a 2D view or a scripted shot, sets
  `"controller": null` on its `Camera3D`. Without it the camera flies on WASD
  and the mouse, and captures the cursor.

{cli}
## When the user asks you to look

`cn mcp` is an MCP server whose tools open an application, step
frames and take screenshots; `cn docs api` lists them. Close every
session you open. Without the server, a short benchmark saves a screenshot:

```sh
cn bench --stop-at 6 --screenshot-at 5:shot.png
```

That saves the frame five seconds in to `screenshots/shot.png`.

Written by cn {version}. Run `cn install-skill {target}` to
refresh it after upgrading.
{end}
