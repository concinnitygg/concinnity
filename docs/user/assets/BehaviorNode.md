<!-- Auto-generated - do not edit. -->

# BehaviorNode

One node run by a firing [Behavior](Behavior.md).

Nodes are the only way a behavior changes the world. There is no unbounded
loop and no recursion, so a behavior body always terminates.

## Values

- `{"if": {...}}`: Runs `then` when `cond` holds, `else` otherwise.
  - `cond`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The tested expression.
  - `then`: An array of strings or single-key objects (see [BehaviorNode](BehaviorNode.md)). Nodes run when `cond` holds. Defaults to `[]`.
  - `else`: An array of strings or single-key objects (see [BehaviorNode](BehaviorNode.md)). Nodes run when `cond` does not hold. Defaults to `[]`.
- `{"for_each": {...}}`: Runs `do` once per entity a declared query matched, binding each to `bind`.
  - `query`: A string. The declared query iterated.
  - `bind`: A string. The name each entity is bound to.
  - `do`: An array of strings or single-key objects (see [BehaviorNode](BehaviorNode.md)). Nodes run per entity. Defaults to `[]`.
- `{"after": {...}}`: Runs `do` once, `seconds` of simulated time after this node is reached. The names bound when the node was reached are still bound when the body runs, so a deferred block sees the `let`, `for_each` and `spawn` bindings that led to it. The delay is not persisted: a world reloaded before it elapses does not run the block.
  - `seconds`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). Seconds of simulated time to wait.
  - `do`: An array of strings or single-key objects (see [BehaviorNode](BehaviorNode.md)). Nodes run once the wait elapses. Defaults to `[]`.
- `{"let": {...}}`: Binds an expression to a name for the rest of the body.
  - `name`: A string. The bound name.
  - `value`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The bound expression.
- `{"set": {...}}`: Writes a world variable: assign `value`, or add it to the current value when `add` is `true`.
  - `var`: A string. The variable written.
  - `value`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The value assigned (or added).
  - `add`: A boolean. `false` assigns `value`; `true` adds it to the current value. Defaults to `false`.
- `{"set_local": {...}}`: Writes one of this behavior's per-entity locals.
  - `local`: A string. The local written.
  - `value`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The value assigned (or added).
  - `add`: A boolean. `false` assigns `value`; `true` adds it to the current value. Defaults to `false`.
- `{"set_transform": {...}}`: Writes an entity's transform. An omitted field is left unchanged, and an entity with no transform to write is left alone. The [`Camera3D`](Camera3D.md) is moved the same way: `position` places it, and `rotation_deg` aims it, `x` as its pitch and `y` as its yaw (a camera does not roll, and has no scale). A first-person or free-fly camera carries on from the written pose. A camera a [`CameraTrack`](CameraTrack.md) or a follow controller drives is put back on its path the next tick, so the write shows for one frame; move what it follows instead. A [`SkinnedMesh`](SkinnedMesh.md) with a `capsule` is moved with its capsule: `position` is where its feet go, and `rotation_deg`'s `y` is the way it faces, as authored on the mesh. It stays upright at the size it was authored, so `x`, `z` and `scale` are ignored. A new position puts it at rest there, its walk and its fall dropped. Writing the transform of an entity the simulation owns (one with a collider) teleports its body: it arrives at the written pose at rest, so the motion it had is dropped rather than carried across the jump. Its collider keeps the size it was built at; only the pose moves.
  - `entity`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The entity moved.
  - `position`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). New world-space position. Optional.
  - `rotation_deg`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). New Euler rotation in degrees. Optional.
  - `scale`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). New scale. Optional.
  - `cut`: A boolean. The move is a jump in what the camera sees: moving the camera itself, or the character it follows, somewhere it did not travel to. The first frame drawn afterwards starts afresh rather than blending with the frames before the jump. Leave it off for a move that continues smoothly from frame to frame. Defaults to `false`.
- `{"spawn": {...}}`: Creates a copy of an existing placement at a world position. Binding `bind` makes the copy addressable for the rest of the body. The nodes after it can move, hide, reparent, wake or despawn the copy in the same tick, and its `position` reads as the one it was spawned at. Queries first find it on the next frame. When no copy can be made, those nodes do nothing, and `alive` on the name is `false` from the next frame.
  - `template`: A string. The placement copied (e.g. a [Prop](Prop.md)). Optional.
  - `position`: An array of 3 floats. World-space position of the copy. Defaults to `[0.0, 0.0, 0.0]`.
  - `rotation_deg`: An array of 3 floats. Euler rotation of the copy in degrees. Defaults to `[0.0, 0.0, 0.0]`.
  - `scale`: An array of 3 floats. Scale of the copy (`[1, 1, 1]` keeps the template's size). Defaults to `[1.0, 1.0, 1.0]`.
  - `lifetime`: A float. Seconds the copy lives before auto-despawning (`0` lives forever). Defaults to `0.0`.
  - `bind`: A string. Name the new entity is bound to for the rest of the body. Optional.
- `{"despawn": {...}}`: Removes an entity and its children from the world.
  - `target`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The entity removed.
- `{"reparent": {...}}`: Re-points an entity's parent edge.
  - `child`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The entity moved.
  - `parent`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The new parent, or unset to detach to a root.
- `{"show": {...}}`: Makes a hidden entity (and its children) visible again.
  - `target`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The entity revealed.
- `{"hide": {...}}`: Makes an entity (and its children) invisible without removing it. A hidden entity keeps simulating; `show` reverses this.
  - `target`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The entity hidden.
- `{"wake": {...}}`: Wakes an entity's physics body, so one authored asleep (see [`PropBody`](PropBody.md)) or settled at rest is simulated again. An entity with no dynamic body is left alone.
  - `target`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The entity whose body wakes.
- `{"sound": {...}}`: Plays an [`AudioClip`](AudioClip.md) flat on the main mix (no 3D position).
  - `clip`: A string. The clip played. Optional.
  - `kind`: A string (see [CueKind](CueKind.md)). Playback behavior: a looping `music` track or a one-shot `sound`. Defaults to `"sound"`.
  - `volume`: A float. Linear gain applied to the clip (`1.0` leaves it unchanged). Defaults to `1.0`.
- `{"scene": {...}}`: Jumps the world to a named [Scene](Scene.md).
  - `scene`: A string. The scene jumped to. Optional.
  - `transition`: A string (see [SceneTransition](SceneTransition.md)). The transition. Defaults to `"FadeBlack"`.
- `{"screen": {...}}`: Shows a [Screen](Screen.md), replacing the top of the screen stack.
  - `screen`: A string. The screen shown. Optional.
- `{"story": "<StoryPlayback>"}`: Controls the world's [Story](Story.md) playback. See [StoryPlayback](StoryPlayback.md).
- `"save"`: Writes the world's logic state to disk: every world variable, plus which `once` behaviors have fired. Per-entity locals are not saved. The state is restored the next time the world starts, so a behavior gated on a saved variable carries across runs. Timers, delays, and cooldowns restart fresh; entities are not saved. A world with no `save` node never reads or writes state.
