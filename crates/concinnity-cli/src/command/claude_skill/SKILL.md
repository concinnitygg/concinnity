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

A file that declares an `AppConfig` is an application. The commands below find
the application under the current directory; with several, pick one with
`--app NAME`, or name a file with `-f FILE`. With none, `concinnity init`
starts one in `app.jsonl`.

## Look things up first

The reference is compiled into the `concinnity` binary, so it always matches
the installed version. Read the page for a type before writing its entry, and
never guess a field name.

```sh
concinnity docs
concinnity docs PointLight
concinnity docs --search collider
concinnity docs cli
concinnity docs api
```

`concinnity docs` lists every topic with a one-line summary, and `--search
WORD` lists the pages that mention a word. A page links to another as
`Foo.md`; read it with `concinnity docs Foo`.

Game logic is `Behavior` assets: an event, then nodes that read expressions.
Read these three pages before writing one, and `InputKey` for key names:

```sh
concinnity docs BehaviorSource
concinnity docs BehaviorNode
concinnity docs BehaviorExpr
concinnity docs InputKey
```

## Workflow

Do the least that builds what the user asked for.

1. Read the pages for the types you need, then write the entries straight into
   the `.jsonl` file. `concinnity add` writes one with the type's defaults, or
   imports a file by its extension (`.glb`, `.png`, `.ogg`, `.ttf` and more).
2. Run `concinnity check` and fix what it reports. It names the line and field
   at fault.
3. Run `concinnity cook` to build it, and stop there. Tell the user to play it
   with `concinnity run`.

```sh
concinnity add PointLight --id lamp
concinnity add models/scene.glb sky.hdr
concinnity check
concinnity cook
concinnity list --expanded
concinnity explain lamp
concinnity rm lamp
concinnity export --format dir
concinnity export --platform web --format dir
```

`concinnity list --expanded` shows the assets the cook makes from yours, and
`concinnity explain ID` prints one of them as the cook sees it. `concinnity
export` packages the application when the user asks for a build.

## Rules

- The commands here need the installed `concinnity` CLI on `PATH`. If it is
  missing, ask the user to install it (see https://concinnity.gg) rather than
  building it.
- Never start `concinnity run` or `concinnity bench`, and never open a session
  with the MCP tools, unless the user asks you to look at the running
  application. A run keeps its window open until the user closes it.
- Write the entries yourself. Do not generate them with scripts or make test
  copies of the application.
- Each entry is one line. Never spread an entry over several lines.
- Give an entry a `$id` only when something references it. A reference is the
  other asset's `$id` as a plain string.
- File paths in an entry are relative to the project root, not to the file
  that names them.
- Split a large application into files joined with `["Include",{"path":"..."}]`.
- Never edit what the cook writes (`data/`, `cache/`, `cook-lock.json`).
- A camera the player does not fly, such as a 2D view or a scripted shot, sets
  `"controller": null` on its `Camera3D`. Without it the camera flies on WASD
  and the mouse, and captures the cursor.

## When the user asks you to look

`concinnity mcp` is an MCP server whose tools open an application, step
frames and take screenshots; `concinnity docs api` lists them. While the
user runs `concinnity`, they watch the sessions it opens in its page. Close
every session you open. Without the server, a short benchmark saves a screenshot:

```sh
concinnity bench --stop-at 6 --screenshot-at 5:shot.png
```

That saves the frame five seconds in to `screenshots/shot.png`.

Written by concinnity {version}. Run `concinnity install-skill claude` to
refresh it after upgrading.
