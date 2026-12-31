# 10. Runtime execution model

## 10.1 Windowed or headless

Whether a run has a window is resolved once, before world start, and published as
the render mode every render-band system is gated on. Four conditions are checked
in order, so the GPU is only probed for a world that would otherwise open a
window:

| #   | Condition                                   | Result             |
| --- | ------------------------------------------- | ------------------ |
| 1   | The world declares `AppConfig.headless`.    | Headless           |
| 2   | The world holds nothing flagged `renders`.  | Headless           |
| 3   | The build compiles no render backend.       | Fails to start     |
| 4   | The GPU probe finds no usable device.       | Fails to start     |
| -   | Otherwise.                                  | Rendered           |

The `renders` flag belongs to the registry, the same flag the cook's companion
pass reads to inject a `Window` (and, through the `Window`, an empty
`GraphicsConfig`), so a cooked world and one assembled in code answer
identically. It marks what draws: geometry, text, sprites, a screen, a window.
A camera, a light, or an unplaced mesh draws nothing by itself.

Content that draws needs a renderer: conditions 3 and 4 refuse the run with an
error naming `AppConfig.headless` rather than running it blind. Condition 4 is
narrow: no adapter or device at all. A GPU that is present and then fails to
build a backend is the same startup failure ([section 24.3](errors.md#243-startup-failure)). `cn list --systems`
applies conditions 1 and 2 only, so the schedule a world implies does not change
with the build host.

## 10.2 The frame loop

Two drivers exist.

**Pipelined (default for a rendering world).** Simulation and rendering run on
separate threads, and each step simulates just before its frame is recorded.

```mermaid
sequenceDiagram
    participant M as Main thread (render half)
    participant C as Channels
    participant S as Sim thread

    M->>M: reserve the frame's GPU slot, pump events
    M->>M: sample input
    M->>C: go-ahead (input)
    C->>S: go-ahead
    S->>S: pace, advance clock, step world
    S->>C: send render snapshot
    C->>M: render snapshot
    M->>M: replay ops, submit, draw frame
    M->>S: feedback (stats, recycled snapshot)
```

The main thread keeps everything the OS and GPU pin to it: the event pumps, the
backend, frame submission, and swapchain recreation. The sim thread owns the
frame pacer, the fixed-tick clock, and the world step, and produces snapshots.

The step waits for the render half's **go-ahead** before its clock reads the
time. While frames wait on the GPU, the render half reserves the next frame's
GPU slot first (the frames-in-flight wait), samples input, and only then lets
the step go, so the tick reads input taken just before its frame is recorded
rather than input that waited out the GPU. GPU and vsync backpressure land in
the wait for the go-ahead, where the fixed-tick accumulator counts it as
ordinary frame time. While frames do not wait on the GPU there is no wait to
move: the go-ahead comes as soon as a snapshot arrives, and the next step
overlaps that frame's submission. The loop switches after a few frames on the
other side of a 1 ms wait, so one frame across the bound does not flip it.

The snapshot channel is a **rendezvous** (capacity zero). This is load-bearing:

- Exactly one frame is in flight between the halves.
- Every snapshot is consumed exactly once, in order, which the model-push dedupe
  and slot-allocation ops depend on.

The feedback channel returns render stats, op-replay results, and the consumed
snapshot for buffer reuse. A crash on the sim thread is re-raised on
the main thread after the render half drains.

**Serial.** Both halves step on the main thread. This is the headless mode.

On macOS the loop pumps the Cocoa run loop on the main thread each tick so AppKit
callbacks and drawable presentation fire. In the pipelined driver the render
half's wait for a snapshot is sliced so the run loop keeps draining during a long
simulation frame.

## 10.3 Time

Simulation runs at a fixed 60 Hz tick regardless of frame rate. The accumulator
sits at the app level, after the frame pacer and before the world step:

```
elapsed     = now - last
if !paused: accumulator += max(elapsed, 0)
accumulator = min(accumulator, MAX_TICKS_PER_FRAME * TICK_DT)
ticks       = paused ? 0 : floor(accumulator / TICK_DT)
accumulator -= ticks * TICK_DT
alpha       = clamp(accumulator / TICK_DT, 0, 1)
```

Three resources are published each frame:

| Resource   | Field        | Meaning                                                                            |
| ---------- | ------------ | ---------------------------------------------------------------------------------- |
| Sim timing | `ticks`      | Fixed steps the simulation systems run this frame.                                 |
|            | `tick_dt`    | Seconds per step (1/60).                                                           |
|            | `time`       | Simulated seconds once this frame's ticks have run.                                |
| Sim blend  | `alpha`      | Accumulator remainder as a fraction of a tick; blends previous and current state.  |
|            | `drawn_time` | The simulated instant the frame's blended poses show.                              |
|            | `ticks`      | Ticks run since the previous frame, for presentation that tracks how far it moved. |
| Frame time | `dt`         | Real seconds since the previous frame, still measured while the world is paused.   |
|            | `elapsed`    | Monotonic seconds since the app started.                                           |

**Clocks.** Every system that reads time declares the clock it steps on beside
its access masks. A _tick_ system (physics, behaviors, sky rotation, the planet
frame, water spray, camera tracks) advances its state in the frame's fixed ticks
and reads sim timing, never frame time. A _frame_ system (input, camera
controllers, animation, story, audio, UI, HUDs, the renderer) advances once per
frame on frame time and reads no sim timing. Either may read the sim blend: frame
systems to show state between ticks, tick systems to write the blended poses they
hand to rendering. Unit tests over the system tables check each system's
declared clock against the resources it declares.

**Input.** Window input is sampled once per frame. Controllers turn each sample
into intent (a walk velocity, a facing, jump and interact presses) and leave the
simulation to act on it in its ticks: smoothing a walk, turning a character and
easing its speed all step by `tick_dt`. Held state applies to every tick from the
first one after its sample; a press applies to that first tick only, and waits
through frames that run no tick. Camera look stays per frame. The same input
timeline therefore simulates identically at any frame rate.

**Hitch clamping.** At most 5 ticks run in one frame; accumulated time past that
is dropped, so a long hitch degrades to slow motion instead of a tick spiral.

**Pause.** While a world-pausing screen is open the clock emits zero ticks and
stops accumulating but keeps the remainder, so the frozen frame keeps rendering
the same blend and resuming costs one normal frame.

**Fixed frame rate.** A launch option replaces measured frame time with a fixed
interval, which makes a whole run (including physics, particles, and camera
tracks) bit-identical across launches. Benchmarks and pixel comparisons use it.

When no app publishes timing (a world stepped directly), each step is exactly one
tick with no blending, which makes bare step loops deterministic.

## 10.4 The execution schedule

The schedule is built once per world start and rebuilt only when the system set
changes (a system that reports done is removed).

**Validation.** Each entry's declared `after` / `before` edges are checked
against table order. A contradiction is a startup failure, not a silent reorder.

**Conflict derivation.** Each system declares its access: which components and
resources it reads and writes, and whether it is exclusive. Two systems conflict
on a read-write or write-write overlap, or if either is exclusive. A conflicting
pair keeps its table order, which is what makes the schedule's observable state
identical to a plain serial walk.

**Wave assignment.** Systems are grouped into waves whose members neither
conflict nor have an ordering edge between them. Every predecessor is earlier in
table order, so one pass assigns levels:

```
level[i] = max(level[p] + 1 for p in preds[i])   or 0
```

**Parallelism today.** The tick walks systems in table order; parallelism comes
from systems fanning their own data-parallel work across the shared job pool,
gated by the schedule mode:

| Mode                 | Behavior                                                                                   |
| -------------------- | ------------------------------------------------------------------------------------------ |
| Parallel (default)   | Systems may fan safe internal work across the job pool.                                    |
| Serial               | Every system's work stays on the stepping thread. The determinism oracle and escape hatch. |

Both modes must produce identical world state; a schedule-determinism test is the
gate. The wave structure is derived regardless, because it is also the proof that
the declared accesses are consistent.

## 10.5 Inter-system protocol

Systems do not call each other. They communicate through three mechanisms.

**Resources:** per-frame singletons published by one system and read by others
the same tick. The important ones:

| Resource                | Published by                             | Read by                                         |
| ----------------------- | ---------------------------------------- | ----------------------------------------------- |
| Menu active             | Overlay (first in the schedule)          | Simulation, input, and the draw, the same tick. |
| Sim timing, frame time  | The app clock, before the step           | Physics, behavior, animation, presentation.    |
| Frame-rate cap          | Graphics                                 | The app-level frame pacer.                      |
| Camera-relative view    | Streaming                                | Graphics, for the draw.                         |
| Input mailbox           | The render half's go-ahead (or Graphics) | Input, first in the next tick.                  |
| GPU memory pressure     | Graphics, streaming                      | The streaming back-off valve.                   |
| Render queues           | Graphics init                            | Every op-recording system.                      |
| Pending history reset   | Cameras, scenes, settings, behaviors     | Graphics, to reset temporal history ([12.13](rendering-techniques.md#1213-anti-aliasing-and-temporal-stability)).    |

**Events:** two-frame-retained queues with per-reader cursors, for couplings
that must survive ordering changes (root motion, physics probes, setting
commands).

**Recorded ops:** the frame's backend effects ([section 11.2](rendering-architecture.md#112-op-recording)).

## 10.6 System table

Table order is run order. The rationale for each ordering edge is part of the
registry.

| #   | System              | Phase      | Present when                                                                                                          |
| --- | ------------------- | ---------- | --------------------------------------------------------------------------------------------------------------------- |
| 1   | Overlay             | Early      | The world runs with a window.                                                                                         |
| 2   | Input               | Early      | The world runs with a window.                                                                                         |
| 3   | Sky rotation        | Early      | The world declares a `SkyRotation`.                                                                                   |
| 4   | Planet              | Early      | The world declares a `Planet`.                                                                                        |
| 5   | Behavior            | Logic      | The world declares any `Behavior` or `Variables`.                                                                     |
| 6   | Physics             | Late       | The world declares a `PhysicsConfig`, `RigidBody`, `PropBody`, or `TriggerVolume`, or a skinned mesh bakes a capsule. |
| 7   | Water spray         | Late       | A `WaterSurface` names a `spray` emitter.                                                                             |
| 8   | First-person camera | Late       | The first controlled `Camera3D` has no follow block.                                                                  |
| 9   | Third-person camera | Late       | The first controlled `Camera3D` has a follow block.                                                                   |
| 10  | Camera track        | Late       | The world declares a `CameraTrack` and the `Camera3D` it drives.                                                      |
| 11  | Animation           | Late       | The world declares any `Animation` or `AnimationGraph`.                                                               |
| 12  | Story               | Late       | The world declares a `Story`.                                                                                         |
| 13  | Audio               | Late       | The world declares any `AudioEmitter`, `AudioCue`, story audio, or a `Behavior` with a sound node.                    |
| 14  | Screenshot          | Late       | The launch has a `--screenshot-at`, or takes the world's shots and the world declares a `Screenshot`.                 |
| 15  | Text input          | Late       | The world declares any `TextField`.                                                                                   |
| 16  | Stat HUD            | Late       | The world declares a `StatHud`.                                                                                       |
| 17  | Debug HUD           | Late       | The world declares a `DebugHud` and the binary is a debug build or a dev session.                                     |
| 18  | FPS counter         | Late       | The world declares an `FpsCounter`.                                                                                   |
| 19  | Spawn               | PreRender  | The world runs with a window.                                                                                         |
| 20  | Settings            | PreRender  | The world runs with a window.                                                                                         |
| 21  | Streaming           | PreRender  | The world runs with a window.                                                                                         |
| 22  | Loading overlay     | PreRender  | The world declares a `LoadingOverlay`.                                                                                |
| 23  | UI input            | PreRender  | The world declares any `HitRegion`, `Screen`, or `KeyBinding`.                                                        |
| 24  | Graphics            | PostRender | The world runs with a window.                                                                                         |
| 25  | Frame report        | PostRender | The run is benchmarked (`bench`).                                                                                     |

Key ordering constraints:

- **Overlay first.** It publishes the menu state that gates simulation, input,
  and the draw this same tick.
- **Sky rotation before graphics.** The rotated celestial frame is ready for the
  draw.
- **Behavior before spawn, settings, story, and audio.** The requests its rules
  emit drain the same tick.
- **Spawn, settings, and streaming before graphics.** A despawn is applied
  before the transform push, a setting change lands for this frame's submit, and
  a chunk world's camera rebase is ready for the draw.
- **Input first, graphics last.** The tick consumes the input sampled before it
  began, and the frame it submits at its end shows that input, the simulation
  and the cameras. Graphics initializes early all the same: its init builds the
  window, the backend and the indexes later inits read.
- **Planet before behavior, spawn, physics, and the cameras.** A move of a
  planet world's simulated frame lands before anything the tick places or
  moves, so a spawn request and its drain share one frame.
- **Streaming after the cameras.** The camera-relative view it publishes is the
  pose this tick's frame draws.
- **Loading overlay after streaming, before UI input.** It reads the residency
  status published this tick, and its screen commands apply the same tick.
- **Physics before the camera controllers.** Physics consumes the camera's
  previous-frame movement intent, a deliberate one-frame-lagged resolution.
- **Cameras and story before audio.** The listener reads the camera, and page
  audio is heard the same tick.
- **Cameras before screenshots.** A shot requested this tick shows the pose the
  cameras and the camera track just set.

Blobs are profile-agnostic (the cook injects a debug HUD into every rendering
world), so the running binary is the one place its own profile is knowable: a
debug build or a dev session activates the debug HUD, a release run leaves it
inert.

Headless worlds use a reduced table of the systems that need no operating system:
sky rotation, behavior, physics, and camera track.

## 10.7 The step

```
step():
  profile.begin_frame()          rotate timing buffers
  update_events()                advance every queue's double buffer
  scratch.reset()                hand the frame arena back
  for each system in order:
      time it
      match step result:
        Continue -> keep
        Done     -> remove the system, mark the schedule stale
        Stop     -> return Stop immediately
  rebuild the schedule if anything was removed
  report scratch overflow
  return Done if no systems remain, else Continue
```

`Done` retires one system and lets the world keep stepping the rest. `Stop` ends
the run. A failed graphics init returns `Stop`, never `Done`, which would leave
the process spinning with no window and no pacing.

## 10.8 Frame pacing

The frame-rate cap is applied at the app level, before the world steps, so no
system pays the sleep inside its own step time.

```
wait_until = previous_deadline if still in the future, else now
next       = wait_until + target_interval
```

When the previous deadline is still ahead, the cap is met exactly with no drift.
When it has passed (an overrunning frame), the deadline resets to now, so a slow
frame never triggers a catch-up burst. A cap change clears the deadline. A menu
view runs at the cap like any other frame. A minimized window is held to at most
30 fps whatever the cap, which idles the GPU while every frame's ticks still fit
under the per-frame tick limit, so the world keeps running at full speed.
