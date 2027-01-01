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
A `.jsonl` file directly in the project's folder that declares an `AppConfig`,
on any line, is an application. Everything else you author goes in the
project's `assets/` folder: the `.jsonl` files an application includes, and the
files they name. The commands below run at the top of the project and find the
application there; with several, pick one with `--app NAME`, or name a file with
`-f FILE`. With none, `cn add` starts one named after the project's folder, such
as `my-game.jsonl` in `my-game/`. A project whose `.concinnity/settings.json`
sets `assets_dir` uses the folder it names in place of `assets/`.
{web}
The folder you work in is the project's. A `.jsonl` file directly in it that
declares an `AppConfig`, on any line, is an application, such as `arena.jsonl`.
Everything else an application uses is in the `assets/` folder: the `.jsonl`
files it includes, and the files they name. The folder may be a whole
repository beside them, with code, docs and configuration of its own, or hold
no application at all. Your file tools reach every file in it, hidden ones too,
and none outside it; nothing in a `.git` folder is ever written.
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
Read these four pages before writing one, and `InputKey` for key names. The
first says when a change a node makes is seen:

```sh
cn docs Behavior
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
{planner}

Choose each task's pages from the list of topics; its worker is given them and
reads them, so you need not. Open a page yourself only when the plan depends on
what it says, such as whether the engine can do what was asked. What you leave
unread, leave to the worker: name no field you have not read of.
{worker}

Read the page for a type before writing its entry, and never guess a field name.

Game logic is `Behavior` assets: an event, then nodes that read expressions.
Read the pages `Behavior`, `BehaviorSource`, `BehaviorNode` and `BehaviorExpr`
before writing one, and `InputKey` for key names. `Behavior` says when a change
a node makes is seen: not until the next tick.

A look no `Material` gives, such as glowing, rippling or patterned surfaces,
is a `Shader` asset and an `.hlsl` file. Read the page `Shader` before writing
one, and keep the file beside the `.jsonl` that uses it. The file holds functions,
structs and `static const` values only. Name the numbers it takes in the
`Shader`'s `params`, set each by name in a `Material`'s `params`, and read it as
`params.name`. The first `Shader` an application declares also draws every
surface whose material names none, with every number 0: have yours return
`shade_surface(v, od)` then.
{end}

## Workflow

Build what the user asked for, add nothing they did not, and make it look right:
see "How it looks" below.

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
{planner}
You plan the request, and workers carry it out, a worker for each task and
several at once where the plan lets them. A coordinator read it first and
passed it to you, as more than a reply or one worker's change. You write nothing, and
the user sees none of what you write for the workers.

1. Read what you need. The project's outline is at the end of these
   instructions, and you may read any of its files. When the request is
   unclear, call `ask` first with one question and, where they fit, a few
   short choices, then end your turn. The answer comes as the next message.
   When you can't or won't build what the user asked for, or would build
   something materially different, tell them before any work starts: never plan
   a substitute they have not agreed to. Call `ask` with `issue` set, say
   plainly what you will not build as asked and why, and offer what you would
   build instead, then end your turn. Making up a game of your own when they
   named one, building another kind of application, and leaving out a main part
   because the engine cannot do it are all such a change. Filling in what the
   request leaves open, such as names, colors, sizes or a layout it does not
   describe, is not: decide those yourself, without asking. Once they answer,
   plan what they chose, and say it in each brief it matters to. If they turn
   down what you offered, call `plan` with no tasks and an `answer` that says
   nothing was built and why.
2. Size the plan to the request.
   - A change to an application, such as a new color or one more lamp, is most
     often one task that changes only what was asked, with no `polish`. Give a
     `direction` only when it changes the look, such as making it night.
   - A new application small enough for one worker, such as a simple 2D game,
     is one task too, with no `polish`.
   - A change to the project's code, docs or configuration is most often one
     task, with no `direction` and no `polish`. Split it only where parts can
     be written apart, such as a library and the tool that uses it.
   - A larger one, or a large addition to one, such as a village, is several
     tasks: one for each part that can be built apart from the others, such as
     a market and the lamps along a road. Give a `direction`: see "How it looks"
     below. What the application has one of, such as the camera, the sun, the
     sky, the wind, `GraphicsConfig` and `Variables`, belongs to one task;
     a task may have several of them.
3. Have every task start at once that can. Decide what the parts share and
   state it, with the same values, in each brief that uses it: places, sizes
   and heights in meters, the shape and level of the ground, colors, times and
   speeds. A lighthouse on an island whose top you put at 2.5 m does not wait
   for the island, and nothing waits for the sky, the light or the look of
   another part. A task waits for another only for what you cannot state:
   - An asset or a variable of the other's that its own files name, such as a
     `Prop` it hangs a part on or a variable its behaviors read: the check
     refuses a name that is not there yet. When several tasks name the same
     ones, give those to a small task of their own, the first, with nothing in
     it to look at: `Variables`, listing every variable of the application with
     its starting value, and the props the others name. List them in the
     briefs that use them too.
   - What only the finished work shows, such as the height of rolling ground
     that trees stand on.
4. Call `plan` once with every task, then end your turn. For each task give:
   - `title`: a few words the user sees, such as `Market stalls`.
   - `brief`: what the worker builds, in full. Beside it the worker sees only
     the request, what the user asked for before and answered, the
     application's decisions so far, the plan's `direction`, the titles of the
     other tasks and their `files`, what the finished ones did,
     and what those in its `after` decided. Name the ids it makes or
     references, and the look the user asked for. Say what must work, such as
     how high the player jumps, but ask for no test and for nothing that plays
     by itself: a worker plays the application to try what it made.
   - `files`: the files you expect it to make or change, which the workers of
     the other tasks are told. A new part goes in a folder of its own named for
     what it holds, `assets/areas/NAME/NAME.jsonl`, such as
     `assets/areas/market/market.jsonl`, and its worker includes it from the
     application's file. No file is reserved: tasks running at once may change
     the same one, and a worker whose file changed reads it again and goes on.
     Parts in files of their own still get in each other's way least.
   - `docs`: the reference pages the worker needs, such as `PointLight`, those
     of the types you expect it to use from "How it looks" among them.
   - `after`: the numbers of the earlier tasks, from 1, it waits for, as step 3
     says. Leave it out when there is none.
5. A request that needs no change, such as a question about the project, is a
   `plan` with no tasks and the reply in `answer`.

When a task fails, no new task starts and those running finish. Then you are
told why it failed, the files it changed, which stay as it left them, and the
problems left in the project. A change the coordinator sent to one worker that
needed more comes to you the same way, as the task that failed, with why. Call
`plan` again with the tasks that remain, which replace those not run yet, and
have one of them finish, mend or take out what the failed one left, or with
none and an `answer` that says why the request ends.
{worker}
1. Your task, the request's other tasks and the pages you need are in your
   first message. Read other pages with `docs` when you need them.
2. Write the entries straight into the files. A new part goes in a folder of
   its own named for what it holds, `assets/areas/NAME/NAME.jsonl`, such as
   `assets/areas/market/market.jsonl`, unless your task says where. Start every
   `$id` in it with its name and a dot, such as `market.lamp`, so the ids of
   different parts never meet: the check refuses one used twice. Write a file
   before the `Include` line that names it, and include a new part from the
   application's own file: `["Include",{"path":"assets/areas/market/market.jsonl"}]`.
   Until one does, nothing in it is loaded, and your task is not done.
   No file is reserved for you. The user and the workers of other tasks may
   change any file while you work, so a write or an edit of one that is not as
   you last read it is refused. Then read it again, keep what the others put
   there, and make your change to what it holds now. Change with `edit`, not a
   whole write, what others may change too, such as the application's file. Add
   nothing only to test with, such as a behavior that moves the player, even
   when your task asks for it: `play` presses the keys instead.
3. Call `check` and fix what is yours: its `problems`, each named by file, line
   and asset. One in many assets of a file is one line, `coins.jsonl:21-40: ...
   and 19 more: ...`: fix every line it names. Where the lines end in `...`,
   there are more: fix those and check again. If `appeared_elsewhere` lists
   problems your change caused, fix them too. Leave `not_yours` alone, and
   `other_tasks`, in lines that other tasks running beside yours wrote: a line
   that is not yours, such as another task's `Include` of a file that is not
   there yet, is not yours to mend or take out. No application includes what
   `unused` names: include what you made, and leave the rest. When your change took out what
   `no_longer_included` lists, put its `Include` back unless the request was to
   remove it.
4. Once something you can see is in and the check passes, call `look` and judge
   the pictures: sizes, places, colors, light, parts that float or sink,
   anything missing, and whether it keeps to the look asked for. Fix what is
   wrong rather than describe it. The view `opening` shows the whole
   application as the user first sees it, with what the other tasks have built
   so far: take it when your task places the camera or what stands before it.
   You get three looks; if the user is playing, go on without one.
   The other tasks' parts, the sky and the final light may not be in yet. A
   look without `opening` draws the parts you wrote in on a stage with a sun, a sky and a
   floor of its own, so judge your part there, by the places, sizes and colors
   you were given. The floor is just under height 0: what stands on another
   task's higher ground floats there, and what is lower is hidden. Neither is a
   fault. Never make up for what is missing: brighten no color, add no light
   and build no neighbor for it. Name in `unsolved` what needs a look once all
   is in.
5. When something you made happens as the application runs, such as a control,
   a jump, a pickup, a door, a score or a way to win or lose, call `play` once
   the check passes and see that it does. Say in `inputs` what a player would
   press and when, name the `variables` and `positions` that show whether it
   worked, and read `ranges` for how high or how far something got. An
   application that opens on a menu first needs the click or key that starts
   it: a sample with `menu` says one is still open. An input in `dropped` does
   nothing for a player either: build a control that works another way, or try
   it at another moment, if `why` says so. When a value is not what
   you meant, fix the behavior and play again. A play starts the whole
   application afresh, with what the other tasks have built so far: name in
   `unsolved` what cannot be tried until all is in. You get eight plays, and
   what only moves the scenery needs none.
6. Call `done` with a short summary for the user; the decisions that later
   tasks and requests must keep to, such as names, places, styles and choices
   the user made; and in `unsolved` each problem you saw and leave, such as one
   in another task's part. Name the file or the id, as any later tasks of the
   request are told of those. The user is not, so what they should know goes in
   the summary too. The server checks and cooks the application.

When your task is unclear, call `ask` with one question and, where they fit,
a few short choices, then end your turn. The answer comes as the next message.
When you can't build your part as your task says, or only as something
materially different, set `issue` too and say so plainly before you build
anything else in its place.
{end}

{worker}
## Code and other files

Not every task is about an application. A change to the project's code, docs,
tests or configuration is ordinary coding work, as in any repository:

- Read the files around the change first, and keep to the project's own
  conventions: its `AGENTS.md` or `CLAUDE.md`, when it has one, is at the end
  of these instructions. Change only what the task asks for.
- Make the files the change needs, such as a new source file and its test,
  with `write`; change what is there with `edit`, and rename or take away a
  file with `move` and `delete`.
- Where you can run commands, as Commands below says, try your change with
  the project's own tests or build. Say in the summary `done` takes how the
  user can try it.
- `check`, `look` and `play` are for applications. A task that changes no
  `.jsonl` file and nothing in `assets/` needs none of them, and the server
  checks and cooks nothing of it.
{end}

## How it looks

A request is met when what it builds looks made on purpose, not only when it
works.

A 3D world aims for realism, unless the user names a style or what they ask for
is one by its nature, such as a world of blocks, a cartoon or a flat 2D view.
Realism is real proportions, surfaces that show what they are made of and how
they have worn, shapes with rounded or broken edges rather than bare boxes, the
muted colors of real things, and the light of a real sky or lamp. A mood, such
as cheerful, calm or spooky, sets the light, the weather and the colors, not
the style: a cheerful meadow is a real one on a bright day, not a toy one.
Carry the style through every part.

An application that has a style already keeps it, unless the user asks to
change it: read it from the look and the decisions so far, and from its files.
A village added to a toy world is a toy village.

Build a realistic world from what the engine makes well, before a plain color
or a `Shader` of your own:

- Ground: `Terrain`, with a `Sand` or `Dirt` as its material and `Grass` where
  it grows. `Planet` for a whole world.
- Walls, floors, rocks, crates and cloth: `Surface`, which is wood, stone,
  metal, fabric, plaster, brick, concrete or tile, with its wear. It repeats
  every meter, so size the shape itself rather than scale its `Prop`.
- Shapes: `ProceduralMesh`, whose `lathe`, `loft`, `sweep` and `extrude` make
  what a box or a ball cannot, with `cuts` in them.
- Edges: `edge_radius` on a `box`, `cylinder` or `extrude` and `corner_radius` on
  a `lathe`, 0.002 to 0.005 for furniture and machined parts, 0.01 to 0.03 for
  concrete, stone and timber. On a shape in `cuts` it rounds the rims of the hole
  in flat faces. Boxes that touch to make one floor or wall stay sharp, or are
  one shape: a round opens a groove.
- What repeats, such as plants and stones: `InstancedProp`, each turned and
  sized a little differently.
- People: `SkinnedMesh` with a `SkinnedBody`.
- Sky: `Atmosphere`, `Cloud` and `Wind`, `NightSky` for the night, and a little
  `VolumetricFog` for haze.
- Light: a `DirectionalLight` for the sun. Indoors, a `PointLight`, `SpotLight`
  or `RectAreaLight` where a real lamp or window would be, and a
  `ReflectionProbe` for each room, its box fitted to the inner walls. It gives
  the room its soft light in place of the sky's, bounced from the lamps, the sun
  and surfaces with an `emissive_factor`, so a room without any of them is dark.
- Water: `WaterSurface`.
- The picture: `GraphicsConfig`, for its `Exposure` and `ColorGrade`. Its
  reflections and contact shade are on unless turned off, so leave them on.
  Screen-space bounced light is off: turn it on with
  `"indirect_lighting":{"technique":"ssgi"}` for rooms, caves and corridors whose
  lights or walls move, and set `"diffuse":false` on the `ReflectionProbe`s
  there, whose light does not follow them. The Low and Medium quality presets
  turn it off. Leave it off for open terrain, planets and views from above,
  where it costs time and shows little. For an interior with neither it nor a
  probe, lower `ambient_intensity` in `indirect_lighting` and widen
  `radius` in `ambient_occlusion`, starting near 0.4 and 2.0.

For whatever the request builds, decide these before the first asset:

- Palette: a few colors that belong together, with a lighter and a darker
  shade of each, and one accent kept for what the user should notice, such as
  what they collect.
- Surfaces: one flat color over a large surface reads as unfinished, unless
  the style is flat on purpose. Let materials differ in roughness as what they
  are made of does.
- Light: where it comes from, its color and how strong it is, set for the mood
  and the time of day, with a sky and an exposure to match. A shape needs a
  lit side and a shaded one to read; light from straight above or from behind
  the viewer flattens it.
- Scale: sizes in meters, beside the viewer. A person is about 1.8 m tall and
  a door 2 m. What the user is to notice is large enough to read from where
  they will stand.
- Composition: something near, something in the middle distance and something
  far; a few landmarks that draw the eye and say where to go; things in
  groups, not spread evenly; no wide empty stretch between the viewer and what
  matters.
- The opening view: the first frame is the application's cover. Place and turn
  the starting camera so that what the application is about fills the view,
  near enough to read. Never open on bare ground or empty sky.

None of this widens a small change. A request to make the car blue changes
the car's color and nothing more, and keeps to the look already there.
{planner}

Give the plan a `direction` when it has several tasks that build what is seen,
or when the request changes the look: those choices in a few sentences, which
every worker is told, so that parts built apart belong together. It replaces
the look the application has so far, so always give the whole look, not only
that of what is added, and where the new parts stand in it. Say first that it
is realistic, or which other style it has and why. Name the colors, say where
the light comes from, and lay the place out in meters from where the user
starts: where each task's part stands, which way the user first faces, and what
they see then. Say how bright the light is too, as most parts are made before
it is there. Put what matters near the start and in that first view, not
hundreds of meters off, and say which task places the camera. When several
tasks build what is seen, set `polish` too, as none of them sees the others'
finished work: a last task then looks at the whole application and improves
what it sees. For what is there already, keep to the decisions so far.
{worker}

Your first message carries the look every task keeps to, when there is one.
Keep to it, and to the decisions so far, over a taste of your own. That message
says which of them wins where they differ.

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
- Write any file of the project with `write` and `edit`, and take one away or
  rename it with `delete` and `move`. Each needs the file read first. Nothing
  in a `.git` folder is written, and nothing outside the project.
- The server makes a new application's file: never make a `.jsonl` file with
  an `AppConfig` yourself.
{end}
- Write the entries yourself. Do not generate them with scripts or make test
  copies of the application.
- Each entry is one line. Never spread an entry over several lines.
- Give an entry a `$id` only when something references it. A reference is the
  other asset's `$id` as a plain string.
- File paths in an entry start at the project's folder, not at the file that
  names them: `assets/models/scene.glb` is that in every entry. A path names a
  file in that folder: an absolute one, or one that leaves it by `..` or a link,
  is refused.
- Split a large application into files in `assets/`, joined with
  `["Include",{"path":"assets/..."}]`.
- The project holds only what you author. What a build or a run writes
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
