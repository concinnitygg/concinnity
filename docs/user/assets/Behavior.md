<!-- Auto-generated - do not edit. -->

# Behavior

A unit of world logic: an event source, the entities it runs against, its
state, the world it reads, and the nodes it runs.

A behavior with an empty `scope` runs once per firing, world-scoped. A
behavior with a `scope` runs once per matching entity, each with its own
copy of `locals`, and `"self"` resolves to that entity.

Every behavior reads the world as it was when the tick began. A node that
changes it, such as `set`, `set_local` or `set_transform`, takes effect only
after every behavior has run that tick, so an expression after it, in the
same body or in another behavior, still reads the old value until the next
tick. To use a new value at once, give
it a name with `let` and read that with `bind`: a jump that sets
`grounded` to `false` and then tests `{"local": "grounded"}` still sees
`true` that tick. A `set` with `add` adds to the value as it is when the
effect applies, so two of them in one tick both count.

`locals` and `queries` are declared here and resolved to dense slots once,
when the world starts, so nothing is looked up by name while it runs. A
query naming an unknown component is a build error.

`once` limits a behavior to a single firing; `cooldown` enforces a minimum
number of seconds between firings; `delay` postpones the nodes after the
firing decision, which is made at fire time rather than after the delay.
Timers, delays, and cooldowns freeze while a menu is open, like the rest of
the world clock.

Nodes and expressions nest at most 32 levels deep, counting each node and
each expression inside another as one. Bind a long expression's parts with
`let` to flatten it.

A `set_transform` node moves an entity: `entity` names it, and the optional
`position`, `rotation_deg` (Euler degrees) and `scale` vectors replace
those parts of its transform. It moves the [`Camera3D`](Camera3D.md) too, with
`rotation_deg`'s `x` as the camera's pitch and `y` as its yaw, and a
[`SkinnedMesh`](SkinnedMesh.md) with a `capsule`, which it puts at rest at the
new place, facing `rotation_deg`'s `y`. `"cut":
true` marks the move as a jump, of the camera or of what it follows: the
first frame drawn afterwards starts afresh rather than blending with the
frames before it.

```json
{"set_transform": {"entity": {"named": "cam"}, "position": {"vec3": [0, 2, 8]},
  "rotation_deg": {"vec3": [-10, 90, 0]}, "cut": true}}
```

## Parameters

- `on`: A string or single-key object (see [BehaviorSource](BehaviorSource.md)). The event that fires this behavior. Defaults to `"start"`.
- `scope`: An array of strings. Component names selecting the entities this behavior runs against. An empty list runs it once, world-scoped, with no `"self"`. The names are matched against the components entities carry while the world runs, which are not always the ones a world declares: the build expands some types away, compiles others into the resource stream, and a load-time pass decomposes the rest. `"Prop"` is the common case and works, resolving to the marker decomposition leaves on every prop's entity, model- and mesh-backed alike; `"PropBody"` narrows that to the props with a dynamic body. A name with no runtime counterpart is a build error rather than a scope that silently matches nothing. Defaults to `[]`.
- `locals`: An array of [BehaviorLocal](BehaviorLocal.md) objects. Per-entity state. Each matching entity gets its own copy, reset to the declared value when the world starts. Locals are never persisted. Defaults to `[]`.
- `queries`: An array of [BehaviorQuery](BehaviorQuery.md) objects. World reads, resolved once per tick into a stable-ordered entity list. Defaults to `[]`.
- `do`: An array of strings or single-key objects (see [BehaviorNode](BehaviorNode.md)). The nodes run, in order, each time the behavior fires. Defaults to `[]`.
- `once`: A boolean. Fire at most once per run. Defaults to `false`.
- `delay`: A float. Seconds between the firing decision and the nodes running (`0` runs them immediately). Defaults to `0.0`.
- `cooldown`: A float. Minimum seconds between firings (`0` allows every firing). Defaults to `0.0`.
