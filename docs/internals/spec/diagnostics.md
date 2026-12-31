# 25. Diagnostics and profiling

## 25.1 Crash reporting

Local files only: nothing is uploaded, and no hostname or username is recorded.

One file, `crash.log` in the writable root ([section 8](state-tree.md)). A run's first crash
rewrites it, and any later crash in the same run is appended after it, so the
root cause stays first. On macOS and Windows the run's first panic or native
fault adds `crash.dmp` beside it.

- **Panic hook:** writes the log and chains to the previous hook.
- **Native fault handler** (macOS, Windows): writes the minidump, then the log,
  gathering without blocking since the crashing thread may hold a lock.
- **Contents:** plain text, written section by section so a partial report still
  leads with what matters: kind and timestamp, message, crashing thread and
  location, backtrace, up to 16 bounded context notes (backend, GPU, world), the
  recent log lines, and heap and resident-size figures.
- **Device loss** writes the log without a minidump, leaving the dump to a crash
  that follows; as a run's first report it removes the dump an earlier run
  left.

## 25.2 Profiling

**Per-system CPU timing.** Every system's step is timed into a double-buffered
profile; the finished frame is the readable snapshot for the next frame's readers.

**Per-pass GPU timing.** Each render pass has a stable integer identity that is
also its timing slot ([Appendix A](render-passes.md)). Registering a pass and its timing name is one
declaration, so a pass cannot exist without a slot. Timing-only identities time
work recorded inside another node (the SSAO sub-steps, the reflection composite,
the sky).

**Content counts.** Each frame counts draws and triangles per kind of content
(static meshes, planet tiles, instances, skinned meshes, grass, water, glass and
particles), the camera's view apart from the shadow views. A kind is counted at
one fixed point, and a count is never moved to the other:

- _Before the cull_, for the kinds the GPU cull draws (static, planet tile,
  instanced, skinned): the records handed to the cull at their active levels of
  detail, tallied as they are packed. What the cull kept is known only on the
  GPU and is not counted. Each shadow view culls every record, so the shadow
  counts are one view's records times the views drawn that frame.
- _As drawn_, for the kinds the CPU issues draws for: water and glass by their
  indices, a particle emitter as its whole pool, and grass as draws alone, since
  the GPU picks each draw's blades.

Decals, SDF volumes, lines, the sky and clouds are not counted. Planar
reflections, glass reflection layers, probe captures and the grass pre-pass draw
content again without adding to its counts.

Metal, DirectX 12 and Vulkan count the same way. WebGPU does not count, and its
`RenderStats.content` stays `None`, so nothing shows a zero for it. The debug
HUD's content chip and the `profile` verb show the counts with the point each
was taken at (`pre-cull` or `drawn`); for `None` the chip reads
`CONTENT not counted` and `profile` gives `content: null`.

**Recording statistics.** Fan-out wall time, first-job latency, summed job time,
and per-pass recording time.

**Memory drift.** Long sessions track resident size against the tracked heap,
splitting growth into heap and non-heap parts with hysteresis so ordinary
fluctuation is not reported as a leak.

## 25.3 Benchmarks

Any application can be benchmarked by launching it with `bench` (`cn bench`, an
app's own `bench` command, or an app passing `LaunchArgs` with its `command`
set to `LaunchCommand::Bench` to `App::with_args`). `--stop-at SECONDS` ends
the run that far in, and its report is marked incomplete. A `BenchmarkConfig` asset customizes
the run: the camera's start pose, the travel, turn and boom legs it follows after
the warm-up, a subject it films, the drive keys that steer a rolling subject and
the moment the run picks it up, the named phases the run is measured in, the frame
budget, and the frame-rate cap. A world without one holds its starting camera for
ten seconds after a two-second warm-up; declaring one changes nothing on an
ordinary launch.

A world with a `Planet` whose config authors none of its route tours the planet
instead: one great circle through where the world starts, over the ground, the
shore and the sea, up into orbit, through the night and down into the sunrise,
built when the run arms from the world's planet, sea and sun. A subject with a
`RollingDrive` rolls itself into the sea first and is picked up there with no jump
in position or speed. `route` asks for the legs or the tour outright, and the run
logs which route it took.

A benchmarked run also takes the world's `Screenshot`s, each the frame drawn at a
moment of the fixed simulation clock, so the images match across hosts.

The run records one fixed-size row per frame (wall, CPU, GPU, per-pass, and
per-system times), reduces each column to count, mean, percentiles (50, 95, 99),
maximum, and over-budget count, and reports per phase as well as the whole run,
including the slowest frames. Each phase also lists the least, mean and greatest
of the view facts ([11.7](rendering-architecture.md#117-frame-structure)) over its frames: the camera's height over the ground
and the sea, how far the view moved in pixels, the direct light on the ground,
the nearest surface, the shares of sky and of surfaces no subject holds, and
each subject's distance, size on screen, share of the screen and nearest visible
part. The camera and the phases run on the fixed simulation clock, so the run is
reproducible across hosts. The run prints its report as text, and `--report FILE`
also writes every number in it to `FILE` as JSON, with times in microseconds.

`cn bench --state-dir DIR` keeps the run's settings, saves, caches and cooked
blobs in `DIR` and uses neither the person's settings nor the ones the app's own
menus saved, so a run depends only on the build, the app and its flags. `DIR` is
a new or empty folder, or one an earlier run was given; any other is refused, as
a run replaces files there by name. The GPU lock and the vendored tools stay the
machine's.
