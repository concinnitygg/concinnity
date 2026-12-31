# 16. Behaviors and world logic

## 16.1 The behavior VM

A `Behavior` is a tree of typed nodes compiled once at start, with every name
resolved to a dense slot; an unresolvable piece compiles to a node that never
fires rather than failing. Each tick, behavior bodies evaluate against a read-only
view of the world and append _effects_; effects apply after every body has run,
so evaluation order is unobservable. Evaluation fans out across the job pool when
the work measured on the previous tick predicts the fan-out will pay off;
results are identical either way. Nodes and expressions nest at most 32 levels
(`Behavior::MAX_DEPTH`), which bounds the recursion: the cook rejects a deeper
behavior, decoding one from a blob fails before it can exhaust the stack, and
compiling one drops what lies past the limit.

**Triggers:** start, tick, timer (interval, repeat), a variable changing, entering
or exiting a trigger volume, interacting with an interactable prop, and being
spawned.

**Firing rules:** `once`, a cooldown that counts down every tick, and a `delay`
that postpones the nodes while the decision to fire is made at fire time. A
repeating timer fires at most once per tick. Timers, delays, and cooldowns freeze
while a pausing menu is open.

**Scope.** An empty scope runs one world-wide instance. Otherwise there is one
instance per matching entity, each with its own locals and clocks, and `self`
names that entity.

**State.** Values are bool, 32-bit int, float, and 3-vector. World variables are
declared and typed by `Variables` (implicit ints otherwise); `BehaviorLocal`
state is per instance and never persisted; the `save` node persists variables
and `once` flags.

**Queries.** `BehaviorQuery` resolves a component set into an entity list once
per tick, in stable order. Spatial expressions (nearest, count within radius,
raycast) use a per-query neighbor index rebuilt each tick: a linear scan for
light use, a k-d tree once asks and candidates justify it, with identical answers.

**Expressions:** variables, locals, bindings, named entities, self, frame delta,
elapsed time, held keys, positions, distances, first, count, alive; vector
components and construction; arithmetic, abs, min, max, comparison, and boolean
logic.

**Nodes:** conditionals, loops, sequencing (`after`), bindings, variable and local
assignment, transform writes (optionally marked as a camera cut), spawn, despawn,
reparent, show, hide, wake, sound, scene and screen changes, story control, save.

Editing a behavior in a dev session re-resolves it in place, keeping unchanged
instances and variables; tracing is recorded only when asked for.

## 16.2 Actions

UI hit regions and key bindings fire structured actions: quit, change scene,
show, push, toggle, or hide a screen, start a story, capture a rebind or open a
setting's dropdown, change a bound value (set it, flip a boolean, add to a
number, or step a setting or whole number), or emit a named event, optionally
carrying a value, that the app's own systems read with the id of the element
that fired it.

A binding names a value wherever it lives: `setting:<key>` a user setting,
`var:<name>` a world variable (applied by the behavior system before its next
tick, and republished for bound labels when any changes), and `state:<name>` the
app's UI state, a resource kept apart from the world's variables that the app's
systems read and write directly, seeded at load from the world's `UiStateValues`
declarations. A label can show any bound value (a setting shows the display
text the settings system publishes for it), a hit region can be a slider that
drags a setting or a `state:` or `var:` float from 0 to 1 and places its handle
from the value, and a scroll group can collapse on a `state:` boolean its header
flips. The cook checks every binding and every use of one: an unknown setting,
an undeclared variable or state value, or a use that does not fit the value
(flipping a number, adding to a setting, a step past a setting's options,
dragging a setting that is not a slider) is a build error.

## 16.3 Spawning

`Spawner` clones a template at an interval with a lifetime. The cook rejects an
interval under 0.01 seconds, and a spawner emits at most 16 copies a tick,
dropping any more that were due. Behaviors and the
API spawn and despawn by name. The spawn system drains despawn, spawn,
visibility, and reparent requests, in that order, before graphics each tick. A
copy a behavior binds to a name gets its entity when the behavior's effects
apply, so later effects can address it before the spawn system fills it in; if
no copy can be made, that entity is despawned. Despawning removes
the whole subtree and frees its GPU draw slots; hiding tags the entity hidden.
