# 9. Start-up sequence

## 9.1 Overview

```mermaid
sequenceDiagram
    participant P as Process
    participant A as App
    participant W as World
    participant S as Systems
    participant G as GPU backend

    P->>P: install heap tracking (optional)
    P->>P: install crash hooks
    P->>P: resolve state root
    P->>P: init logging + crash log ring
    P->>A: create app
    A->>A: load blob
    A->>W: construct world, reserve columns
    A->>W: push components, index names
    A->>W: install resource tables
    P->>A: start
    A->>A: compute thread + memory budgets, set thread roles
    A->>A: resolve render mode
    A->>W: start world
    W->>W: decompose props
    W->>S: build gated systems
    W->>S: init each system in run order
    S->>G: graphics init builds the backend
    W->>W: release resident blob payloads
    W->>W: build execution schedule
    W->>W: pre-create event queues
    P->>P: enter frame loop
```

## 9.2 Process initialization

**Heap tracking** is optional and installed by the binary, not the library. A
binary without it runs correctly; every reader of heap statistics treats them as
absent, so crash reports ship without heap figures and long-session drift
detection reports nothing.

**Crash hooks** install next: a panic hook that writes a report and chains to
the previously installed hook, plus a native fault handler on macOS and Windows.
The compiled backend is stamped as a crash-report note.

**Logging** installs with a ring-buffer layer so crash reports carry the recent
log lines.

## 9.3 Blob load

1. Read blob 0, validate the magic, schema hash, and metadata length.
2. Decode the metadata block.
3. For each component record: decode the baked bytes into the runtime component,
   attach its payload locator and its name.

Only blob 0's payload section is read into memory. Overflow blobs start unloaded
and are read on first access by a locator, so a large world does not pay the RAM
or I/O cost of every overflow blob at startup.

A load failure is classified before it is reported: _missing data_ when the
primary blob's path does not exist (the cook never ran, or the installation lost
its data folder), _unreadable data_ when the path exists but the load failed (a
truncated file, a schema the binary no longer understands, a failed read). Only
the first is the user's to fix ([section 24.3](errors.md#243-startup-failure)).

## 9.4 World construction

1. **Reserve.** The manifest's per-type counts size every column once, so the
   bulk load never reallocates mid-push.
2. **Push.** Each decoded component is pushed into its column, minting an
   entity. Named components are indexed into a name-to-entity map as they are
   minted.
3. **Publish.** The name index, the scene groups, and the mesh bounds are
   inserted as world resources.
4. **Install resource tables.** The resource stream is loaded into the per-kind
   tables.

## 9.5 Budgets and thread roles

Before systems start, the app computes two budgets and publishes them as
resources.

**Thread budget.** The shared job pool's worker count: `cores - 1` by default,
floored at one, or the world's `AppConfig.job_threads` capped at the core count.
It also carries the frame priority ([section 23.2](concurrency.md#232-thread-roles-and-priority)) to the pool and drivers.

**Memory budget.** A soft ceiling on host memory the runtime aims to stay under:
the lesser of 16 GiB and 70% of physical RAM, or an `AppConfig.max_memory_mb`
override capped at 85% of physical RAM. When the RAM query fails, the hard
ceiling (or the bare override) stands.

A host may lower either budget: the CLI passes the limits in the tool's settings
as the launch request's `Preferences`, and the smaller value wins. An exported
application is passed none. The budgets record that a limit lowered them, which
the server reports with the session.

Budget installation is idempotent: a rebuild recomputes the same values and pool
sizing does nothing.

## 9.6 Decomposition

A load-time pass gives each `Prop`'s entity the per-instance components it is
composed of: a transform, a mesh or model renderer (a `model` takes precedence
over a `mesh`, encoded as one renderer component or the other), an optional
collider and body, gameplay tags, scene membership, and parent/child links. The
pass then drains the `Prop` column; the entities survive on their per-instance
components, and cross-references between placements resolve through the name
index. The runtime has no `Prop` concept: it is an authoring convenience that
exists only until systems start.

## 9.7 System gating and init

The system table is the single registry _and_ the schedule: table order is run
order. Each entry pairs a system with:

- a **gate** that inspects world content and returns a constructed system or
  nothing;
- a human-readable **present-when** condition, used by documentation and
  `cn list --systems`;
- a **phase**, the band of the tick the entry runs in;
- **after** / **before** ordering edges naming other systems.

Gates construct their system, so every constructor stays cheap and free of side
effects: `cn list` constructs and discards each gated system to report what a
world would build. Device acquisition and payload reads belong in system init.

The phases are `Early`, `Logic`, `Late`, `PreRender`, and `PostRender`, and the
table's entries are in phase order. The tick simulates first and submits its
frame last, so the frame shows everything the tick resolved. A system written outside the engine is registered on
the world naming a phase; within a phase every table entry runs before every
registered system, so a registration never reorders the engine's own tick. A
registered name that repeats a table entry's is refused at start.

Systems are then initialized in run order. Graphics init is by far the largest.

## 9.8 Graphics initialization

Graphics init runs once, on the first tick:

1. **Resolve render settings.** Take each `GraphicsConfig` section's defaults,
   replace the fields the world's content supplies for its scale (a `Planet`
   raises the shadow reach to 250 m and adds a far shadow out to 4 km), then
   every field the world sets, cap the
   result under the quality ceiling ([section 12.17](rendering-techniques.md#1217-quality-tiers)), then apply persisted
   settings and launch options; the `ColorLut` strength and `StreamingConfig`
   join the same snapshot. A field the world leaves unset follows the quality
   tier, and a world with no `GraphicsConfig` resolves as one with every field
   unset. A live edit to the world's `GraphicsConfig` resolves over the same
   content defaults.
2. **Drain world content.** Window, graphics settings, meshes, procedural meshes,
   models, placements, shaders, textures, voxel worlds, block types, rooms.
3. **Decode geometry.** Mesh payloads, room geometry, skinned geometry with
   skeletons and morph targets. Mesh sources owned by a non-start scene skip
   decode: their draw records use the baked bounds and the mesh streamer decodes
   them on scene pin.
4. **Decode shaders.** Per-stage compiled payloads for the world's shader
   programs; deferred (non-start-scene) programs record where to re-read their
   container instead.
5. **Decode media.** Texture pool, material table, glyph atlases, environment
   map, color LUT. Deferred texture slots enter the pool as 1x1 placeholders.
6. **Build the draw list.** For each placement, append its geometry to the shared
   vertex and index buffers and record a draw object with its slice offsets,
   model matrix, and material and texture slots. A mesh with no placement gets
   one implicit draw at the origin.
7. **Probe the GPU.** A throwaway device handle classifies the adapter so the
   quality ceiling can shape the targets and pipelines the backend sizes at init.
8. **Construct the backend.** Hand everything above to the compiled backend,
   trimming scene feature requirements a world with no 3D content does not need.
9. **Wire streaming.** Build the texture, mesh, and chunk streamers from world
   content and backend support.
10. **Publish protocol resources.** Frame-rate cap, display modes, HUD
    preferences, settings state, render queues, the slot allocator.

The backend is parked in the world as a resource. Each step takes it and puts it
back, so the backend and the pipeline context are never held together.

## 9.9 Payload release

Once every system has initialized and cached what it keeps, nothing reads
compiled payloads at runtime. World start frees every blob section still
resident. Released sections error on read rather than reloading.

Streaming worlds are the exception: when the blobs are disk-backed, the streamer
re-reads payloads from their files on demand instead of holding RAM copies.

## 9.10 Schedule construction

Access declarations are final only once every system has initialized, so this is
the earliest point the schedule can be derived ([section 10.4](execution-model.md#104-the-execution-schedule)). Finally, the event
queues systems can touch are pre-created, so no queue map grows mid-tick.
