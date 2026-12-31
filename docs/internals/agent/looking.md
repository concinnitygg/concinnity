# Looking and playing

A worker has three looks and eight plays per task. Looks and plays take turns
across all tasks. The session a task's looks and plays open stays for its next
one, and closes when the task ends or another task needs its turn. That session
is `fresh`: it starts without the user's saves and settings and stores neither
(`TransientSaves`). It uses the graphics API the user chose. While the user has
another session open, a look or a play waits up to a minute and is then refused.

## Look

A look opens a generated **stage** and not the application, so a task sees its
own part. `stage::prepare` writes it, again at each look, to
`preview/<area>.jsonl` in the project's [outputs
folder](../spec/state-tree.md#81-root-resolution), named after the areas the
task wrote in (`lamps+market.jsonl`). It lies outside the project, so no agent
can write it and the check and journal never see it.

A stage holds:

- a camera, a sun, a sky and a floor just under height 0, except those an area
  has of its own;
- an `Include` of each area's index file;
- copies of the application's entries the areas reference, and of what those
  reference (`stage/deps.rs`), without their references to cameras, lights,
  behaviors, stories and interface. What an area itself names is always copied,
  as it would not load otherwise;
- the application's `Variables`, when the areas declare none.

A look opens the whole application instead when the task wrote in no area, when
it asks for the view `opening`, or when it is the polish task's.

The `look` tool draws at 768x432 and answers with a line of text and a picture
for each view. `front`, `three-quarter` and `top` frame what the task wrote
(`camera-frame`), or all the prompt wrote for the polish task. `opening` is the
application as it starts, through its own camera, with its HUD and screens; the
framed views leave those out. The default is `front` and `three-quarter`, or
`opening` for the polish task.

Each look opens its world afresh, so a file that no longer loads says why. A
session the user has open on the same world is used in place, and gets its
camera back. A look that opens the whole application also keeps its opening view
as the picture on the application's card (`apps::keep_look`); the spec's
[API](../spec/developer-tooling.md#262-api) section says how long those are
kept.

## Play

The `play` tool (`look/play.rs`) tries what the task built. It always opens the
whole application, starting it again, and forwards to the `play` verb
(`verbs/play/`), which presses keys, clicks and turns the camera for up to 30
seconds of the world's time. The answer has the variables and positions the
worker named, the errors the application logged, and a picture at the end or at
up to three moments the worker names.

- The verb puts its own input in `InputMailbox` each frame in place of the
  window's, so real keys do nothing while it plays.
- The lowest and highest value of each thing read covers every frame, so a jump
  between two samples still shows its height.
- It can do only what a player can. The mouse is either captured and steers the
  camera, or free and clicks (`CursorPolicy`); input that does not fit is left
  out and named in `dropped`.
- A gated session steps a sixtieth of a second a frame, so the same inputs give
  nearly the same play.
- It never uses a session the user has open. A play that the user's session kept
  from starting, or that ended because a save restarted the application, is not
  counted.

Both providers are told to wait an hour for a tool (`TOOL_TIME`), as they
otherwise give up after a minute.
