<!-- Auto-generated - do not edit. -->

# DebugHud

Requests the developer debug HUD: a set of [`TextLabel`](TextLabel.md) chips
with diagnostic readouts, anchored to the top-right of the window and
toggled with F1 (hidden by default).

Each label field, when set, receives one chip: `passes_label` a multi-line
list of the heaviest rendering steps of the last frame, `content_label` the
frame's draws and triangles per kind of content (below), `mouse_label` the
cursor position in window pixels, `camera_label` the live camera pose
(position, yaw, pitch) in the exact form a fixed viewpoint is reproduced
with, and `sys_label` the worker-thread and host-memory budgets (the job
pool's thread count, and the process resident set against the memory
budget). A chip whose stat is unavailable stays blank, except the content
chip, which says when the frame's content was not counted. The chips stack
vertically from the top-right corner in the order cursor, then camera, then
system, then passes, then content (the last two because their height varies
with the frame), so their on-screen position is fixed by the engine rather
than the authored coordinates.

The content chip lists one row per kind of content that has draws, as
`kind draws/triangles | draws/triangles`: the camera's view, then the
shadow maps drawn that frame, summed over them. The header says how many
maps that was (`shadow x3`), and `-` stands for a view that drew none of
the kind. The kinds are `static` (meshes), `planet_tile`, `instanced`, `skinned`,
`grass`, `water`, `transparent` (glass) and `particles`. Each row ends with
where its numbers were counted, and the two are never mixed:

- `pre-cull`: what was handed to the GPU's visibility cull, which then
  leaves out whatever is off screen or hidden. The row is what the scene
  holds at its current levels of detail, an upper bound on what was drawn;
  how much the cull kept is not counted. Every shadow map culls the whole
  scene again, so its rows are one map's share times the maps drawn.
- `drawn`: draws the engine issued itself. Grass shows `--` for triangles
  because the GPU picks how many blades each draw holds, and a particle
  emitter counts two triangles for every particle its pool can hold.

Decals, SDF volumes, lines, the sky and clouds have no row. Planar
reflections, glass reflection layers, probe captures and the grass pre-pass
draw content again without adding to its counts. On WebGPU the chip reads
`CONTENT not counted`.

The always-on frame-rate and GPU-memory readouts live on the separate
[`StatHud`](StatHud.md).

Every rendering world receives a `DebugHud` at start when it declares none,
and any label field left unset receives a chip, so the example below is
only needed to restyle them. The HUD only activates in developer contexts:
a debug build of the host binary, or a world launched through `cn run -f`;
release builds leave it inert even when declared. Declare an
[`EngineDefaults`](EngineDefaults.md) with `"debug_hud": false` to leave the
world without one.

## Parameters

- `passes_label`: A string. [`TextLabel`](TextLabel.md) that receives the per-step GPU-timing chip text. Optional.
- `content_label`: A string. [`TextLabel`](TextLabel.md) that receives the per-kind draw and triangle chip text. Optional.
- `mouse_label`: A string. [`TextLabel`](TextLabel.md) that receives the cursor-position chip text. Optional.
- `camera_label`: A string. [`TextLabel`](TextLabel.md) that receives the live camera-pose chip text. Optional.
- `sys_label`: A string. [`TextLabel`](TextLabel.md) that receives the thread / memory budget chip text. Optional.
