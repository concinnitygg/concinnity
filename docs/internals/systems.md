# Systems

How the engine decides what runs in a tick, and how to add a system. The spec
covers the model in [the execution schedule](spec/execution-model.md#104-the-execution-schedule),
[the inter-system protocol](spec/execution-model.md#105-inter-system-protocol) and
[the system table](spec/execution-model.md#106-system-table).

## The pieces

| Piece          | Where                                           | Role                                                                                          |
| -------------- | ----------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `System`       | `concinnity-engine/src/ecs/system.rs`           | `init` once at start, `step` every tick, `access` declaring what `step` touches.              |
| `SystemEntry`  | `concinnity-engine/src/ecs/system_entry.rs`     | One table row: name, phase, gate, `after` / `before` edges, and a `present_when` description. |
| `SystemTable`  | same file                                       | A host's rows in run order, plus the load-time passes around them.                           |
| `CoreSystems`  | `concinnity-engine/src/schedule.rs`             | Every engine system's entry, written once and generic over the `SystemHost` that lends seams. |
| Host tables    | `HEADLESS_SYSTEMS` in `schedule.rs`; `SYSTEMS` in `concinnity-runtime/src/lend/mod.rs` | The headless simulation set, and the full set a windowed run starts from. |
| `Phase`        | `concinnity-engine/src/ecs/phase.rs`            | `Early`, `Logic`, `Late`, `PreRender`, `PostRender`.                                          |

No world declares a system. At `World::start`, each entry's gate inspects the
world's content and returns the built system or `None`. A world with no audio
content opens no audio device.

## Order

Table order is run order, and a table reads top to bottom as the tick.
`after` / `before` edges do not reorder anything: they are checked against
table order in tests and in debug builds, so a wrong edge fails loudly instead
of silently moving a system.

A system added from outside the engine with `World::add_system(phase, name,
system)` names a phase, not a neighbor, and runs after every table entry in
that phase. Its name must not collide with a table entry.

## Start-up

`World::start` runs, in order:

1. `complete_world`: fills in defaults a world left out (`defaults::run`), so
   an injected component can still bring its system in.
2. The gates, which build the system set.
3. `before_init`: load-time passes such as `ecs::decompose::run`, which turns
   each `Prop` into per-instance components and drains the `Prop` column.
4. Each system's `init`, with `init_first` entries going first. A system
   caches what it needs from the blob here; the blob's payloads are released
   right after. An `init` that cannot go on inserts a `StartFailure`, which
   ends the start with its error before the next system's `init`.
5. Schedule construction: edges are checked and the declared access is
   grouped into waves.

## Talking between systems

Systems share nothing but the world. They communicate through components,
singleton resources, and double-buffered events (see `ecs/resource.rs`,
`ecs/event.rs`). Cross-system protocol types live in
`concinnity-engine/src/protocol`. Every resource and event a system can name
gets an access id in `access_ids.rs`.

## Declared access

`System::access` returns an `Access` listing the components and resources
`step` reads and writes. The default claims everything, which is always correct
but conflicts with every other system. Debug builds assert every context touch
against the declaration (`ecs/access_check.rs`), so an under-declared system
fails its tests.

A system that reads time also names its clock with `on_clock`:
`SystemClock::Tick` for state advanced in fixed ticks, `SystemClock::Frame` for
once-per-frame presentation. Unit tests hold every table's systems to the
[clock rule](spec/execution-model.md#103-time).

`ecs/waves.rs` groups systems whose access does not conflict into waves, and
tests check them. Execution is still serial today: `World::step` walks systems
in table order. Declare access accurately anyway, since parallel execution will
rely on it.

## Adding a system

1. Write the system in the module that owns its concept, with a constructor
   (by convention `for_world(world) -> Option<Self>`) that returns `None` when
   the world has nothing for it. Gates also run from `World::system_manifest`,
   which discards the result, so the constructor must be cheap and free of
   side effects.
2. Implement `System`, with an `access` that declares what `step` touches and,
   if it reads time, the clock it steps on.
3. Add an entry to `CoreSystems` with its phase, gate, edges and a
   `present_when` sentence.
4. List the entry in each host table that should run it, at the right place in
   run order.
5. If it needs the machine (threads, audio, files), add a defaulted method to
   `SystemHost` and fill it in `concinnity-runtime/src/lend`. The engine itself
   stays `no_std`.
6. Test the gate (present and absent) and the step against a world built in
   the test.

## Rules

The [runtime code guidelines](../development/guidelines.md#runtime-code) apply
to every `step`. Beyond them, keep simulation deterministic for a fixed tick:
the same inputs produce the same world state, which is the invariant parallel
execution will rely on.
