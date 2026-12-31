# 11. Rendering architecture

## 11.1 Extract and submit

Rendering is split into two phases with a hard boundary.

**Extract** reads world state and fills an owned _render snapshot_. This is the
only per-frame world read the renderer performs.

**Submit** consumes the snapshot and drives the backend. It has no access to the
world, so the draw path cannot read live world state by construction.

The snapshot is self-contained, so a frame's draw inputs can outlive the world
access that produced them and cross to the main thread in the pipelined driver.
Its buffers keep their capacity across frames, so steady-state extraction
allocates nothing.

| Snapshot field | Contents                                                    |
| -------------- | ----------------------------------------------------------- |
| Frame scalars  | Camera, elapsed time, view mode, show flags, history reset. |
| UI intents     | Cursor visibility, menu mode, camera capture.               |
| Ops            | Recorded backend effects ([11.2](#112-op-recording)).       |
| Model pushes   | Changed model matrices.                                     |
| Poses, morphs  | Per-skinned-slot joint matrices and morph weights.          |
| Scene ops      | Fades and visibility changes, in record order.              |
| Text calls     | Glyph and sprite draws for the overlay.                     |
| Lines          | World-space line segments.                                  |

Variable-length per-slot updates use a span buffer: one flat values buffer plus
`(slot, start, len)` spans, so extraction copies into persistent storage and
submission replays one backend call per span.

## 11.2 Op recording

Systems that need backend effects (spawn slot churn, settings appliers,
streaming uploads) never touch the backend. They record ops with owned payloads,
naming destinations from the engine's slot allocator. Extraction moves the ops
into the snapshot and submission replays them in record order before the draw.

This is what lets spawn, settings, and streaming run on the sim thread while the
backend lives on the main thread. An op the backend refuses comes back one tick
later as a failure entry and is rolled back at the top of the next step.

## 11.3 Submission order

```
1.  replay recorded ops                   spawn slots, settings, uploads
2.  apply UI intents                      cursor, menu mode, camera capture
3.  window closed?                        -> wait idle, Stop
4.  update models                         model matrix pushes
5.  update skinned poses, morph weights   per skinned slot
6.  update skinned models
7.  replay scene ops                      fade, visibility, in record order
8.  update view                           before the draw, so Metal's event
                                          pump inside the draw sees fresh state
9.  draw frame                            the render graph executes
10. on success: reset failure streaks
    on failure: consult the frame policy  (24.4)
```

## 11.4 The render graph

Every backend dispatches its passes through one build-then-execute graph. The
graph owns pass order, barriers, lifetimes, and the description of transient
targets: extent, format, sample count, mip count, and usage are declared once in
the graph, and each backend translates that description into a native
descriptor.

**Construction.** A per-frame input record carries one flag per gated pass,
derived from live backend state and world content. The builder declares passes
with typed read and write edges on resource handles.

**Handles and versions.** A handle pairs a resource id with a version. A write
returns a handle to the post-write version; the old handle still names the
pre-write version. A read-modify-write chain (main writes the HDR target, fog
rewrites it, particles rewrite it again) is therefore an unambiguous DAG.

**Compilation** derives:

- **Execution order:** a topological sort over read-after-write,
  write-after-write, and write-after-read edges, ties broken by declaration
  order. Order is derived, never declared.
- **Barriers:** one per resource state transition. What a state means natively
  follows the usage the resource declares. A resource's _resting_ state between
  frames is declared per resource and per backend (the staggered shadow cascades
  rest sampled because a skipped slice keeps its last depth; main depth is fully
  rewritten and rests discarded), and a frame that ends a resource elsewhere is
  closed by one restoring transition. Where a read run spans two queues, the
  transition is issued by the producer.
- **Transient lifetimes:** the passes that touch each resource, the input to the
  aliasing planner.
- **Queue assignment:** see 11.5.

**Resource origins.** _Imported_ resources are engine-owned and outlive the frame
(the shadow maps, the froxel volume, the Hi-Z pyramid, the particle pools).
_Created_ resources are single-frame transients the aliasing planner may pack
into shared memory. A resource qualifies as transient only if its first touch
fully writes it, no later frame reads it, its whole lifetime is inside the graph,
and no configuration makes it the same GPU object as another graph resource.

**Aliasing.** The planner places each transient in the first compatible slot
whose every member the schedule orders strictly before it, else opens a new
slot; a slot is sized to its largest member. "Strictly before" is the schedule's
happens-before relation over the dependency DAG plus each queue's serial order,
not a pass-index comparison, because with async compute two resources with
disjoint index ranges can be live at once on two queues. Members of a slot agree
on depth-versus-color and sample count.
Pools are built at init while graphs compile per frame, so a grouping decided on
one graph applies to every later one. Three layers keep that sound: the pool
plans against its configuration with every gated pass forced on; a headless
sweep asserts no slot has overlapping members across the reachable input space;
and each executor asserts the same predicate per frame in debug builds.

**Conditional passes** use an invalid-handle sentinel, so call sites stay
branchless: reads and writes of an invalid handle are no-ops.

**Menu masking.** When an opaque menu backdrop hides the scene, the builder forces
every gated world pass off, collapsing the graph to a bare-clear main pass and the
composite.

## 11.5 Queues and async compute

The schedule plans two queues, graphics and async compute. A compute pass moves
to the async queue when some render pass is neither its ancestor nor its
descendant and every transition it takes part in is ordered by a data
dependency; cross-queue signal and wait pairs come from the same edges. Particle
simulation is declared early so it depends on nothing in the frame and can
overlap the whole raster front; cull, light cull, the froxel volume, and the
terminal Hi-Z build also land on the async queue.

Metal submits the two queues for real, with one event per queue and a full
barrier in both directions at the frame boundary. Vulkan and DirectX 12 flatten
the plan into one serial order on one queue.

Because async compute makes the schedule partially ordered, transient aliasing
uses the happens-before relation rather than pass order ([11.4](#114-the-render-graph)).

## 11.6 Recording

Non-composite passes are recorded in parallel on job-pool workers, each into its
own command buffer, and submitted in graph order. Each backend minimizes
per-frame host work: argument buffers and descriptor tables are rewritten only
when their contents change, per-frame uploads ride rings rather than fresh
allocations, and barriers are batched per pass.

## 11.7 Frame structure

A fully-featured frame, in dependency order:

```mermaid
flowchart TD
    subgraph pre["Pre-pass"]
        CULL["Cull (compute)"]
        GB["GBufferPrepass"]
        SSAO["SSAO bundle"]
        SHADOW["Shadow cascades"]
        LC["LightCull (compute)"]
        PSIM["ParticlesSim (compute)"]
        SPOT["SpotShadow"]
    end
    subgraph geo["Geometry"]
        MAIN["Main (+ sky)"]
        HIZ["HizEarly"]
        CULLLATE["CullLate"]
        MAINLATE["MainLate"]
    end
    subgraph dec["Scene decoration"]
        AE["AutoExposure (compute)"]
        RAY["Raymarch"]
        SSGI["SSGI"]
        FOGF["FogFroxel (compute)"]
        FOG["Fog"]
        PART["ParticlesDraw"]
        LINES["Lines"]
    end
    subgraph refl["Reflections"]
        PLANAR["PlanarReflection"]
        SSR["SsrResolve"]
        RT["RtReflections"]
    end
    subgraph post["Resolve and post"]
        TRANS["Transparent"]
        TAA["TaaResolve"]
        UP["Upscale"]
        BLOOM["Bloom"]
        HIZF["HizFinal"]
        COMP["Composite"]
    end

    CULL --> GB --> SSAO --> MAIN
    SHADOW --> MAIN
    SPOT --> MAIN
    LC --> MAIN
    PSIM --> PART
    MAIN --> HIZ --> CULLLATE --> MAINLATE
    MAINLATE --> AE --> RAY --> SSGI --> FOG --> PART --> LINES
    FOGF --> FOG
    LINES --> PLANAR
    PLANAR --> SSR
    PLANAR --> RT
    SSR --> TRANS
    RT --> TRANS
    TRANS --> TAA --> BLOOM
    TRANS --> UP --> BLOOM
    BLOOM --> HIZF --> COMP
```

The full catalog is [Appendix A](render-passes.md). Notable
structural decisions:

**The HDR chain.** A 16-bit float HDR target is written by the main pass and then
read-modify-written by each decoration pass in turn (raymarch, SSGI, fog,
particles, lines). Auto-exposure is pinned before the first decoration by a
write-after-read edge, so it always meters the undecorated scene.

**Two-pass occlusion.** The early pass culls against the previous frame's Hi-Z pyramid
and draws; a mid-frame compute pass rebuilds the pyramid from the early pass's depth;
the late pass re-tests the objects the early pass marked occluded and draws the disoccluded
survivors, depth-compositing with the early pass. Instanced and skinned geometry is not
Hi-Z tested, so it draws fully in the early pass.

**Terminal Hi-Z build.** The last compute pass reduces the frame's final depth
into the pyramid the next frame's early cull tests against. It is a graph node,
not an action after the graph, so main depth stays live to the end of the frame
and cannot be aliased away while the reduction reads it.

**View facts.** After the terminal Hi-Z build a compute pass samples the frame's
depth over a grid of at most 1024 square cells, each keeping one texel (moved
each frame along a low-discrepancy sequence, so a band thinner than a cell still
counts) and its nearest one, into a readback slot the CPU reads once the frame
retires, without waiting. Each sample is placed on what it shows: the sky, a
water surface met analytically (a planet's sea or a water rectangle, which the
depth does not hold), the planet's ground and what stands on it, the prop a
reflection probe rides, or anything else. Together with the camera's height over
the ground and the sea, how far the view moved, and the direct light on the
ground, that gives each frame's view facts: each subject's share of the screen,
the distance to its nearest visible part and its size, the sky's share, and the
focal length that turns any size at any distance into pixels. A measurement
stands for the frames after it until a newer one arrives, and a camera cut drops
it.

**Unified G-buffer pre-pass.** One jittered traversal writes view-space normal
and linear depth, perceptual roughness, and screen-space motion into an MRT, plus
its own depth. Each attachment is its own graph resource because their consumers
differ: ambient occlusion, SSGI, and reflections read normal and depth; only
reflections read roughness; only temporal passes read motion; only upscalers read
the pre-pass depth.

**Sky inside the opaque passes.** The sky is not a pass of its own; it is drawn
last inside every pass that renders the opaque scene ([12.8](rendering-techniques.md#128-sky-and-environment)).

**Reflections are exclusive.** Ray-traced and screen-space reflections occupy the
same slot; when ray tracing is live the builder inserts it and omits SSR.

**Upscaling replaces TAA.** A temporal upscaler performs temporal accumulation
itself, so inserting both would accumulate twice.

## 11.8 Backend variance

All three backends share one graph builder and one set of graph inputs. A
feature that is unavailable (unsupported GPU, not requested by the world, or a
pipeline that was not built) keeps its input flag false, and its node never
appears in that frame's graph. Feature gating is per frame and per device, not
per backend.

| Concern                    | Metal                                          | DirectX 12                                            | Vulkan                                                |
| -------------------------- | ---------------------------------------------- | ----------------------------------------------------- | ----------------------------------------------------- |
| Shader artifact            | MSL, built into metallibs                       | DXIL                                                  | SPIR-V                                                |
| Built-in shaders           | Compiled at engine build time, embedded        | Compiled at engine build time, embedded              | Compiled at engine build time, embedded              |
| Driver pipeline cache      | OS-maintained per-app cache                    | Pipeline library, persisted per adapter               | Pipeline cache, persisted per adapter                 |
| Graph barriers             | Mostly implicit; hazard-tracked heaps          | Explicit resource barriers from graph state           | Explicit pipeline barriers from graph state           |
| Queues                     | Graphics + async compute                       | One queue                                             | One queue                                             |
| Transient pool backing     | One hazard-tracked placement heap per slot     | One heap per slot, single-buffered                    | One allocation per slot per frame in flight           |
| Indirect draws             | Status buffer encoded into an indirect command buffer | Execute-indirect with a per-draw root constant | Indexed indirect, object id in the first instance    |
| Hi-Z build                 | Per-mip chain                                  | Single-pass downsampler                               | Single-pass downsampler                               |
| Ray tracing                | Metal intersection queries                     | DXR inline ray queries (SM 6.5)                       | Ray query + acceleration structures                   |
| Temporal upscaling         | MetalFX                                        | DLSS, XeSS, FSR 3                                     | DLSS, XeSS, FSR 3                                     |
| HDR output                 | scRGB and PQ                                   | scRGB and PQ                                          | Extended linear only                                  |
| Per-pass GPU timing        | Sampled per pass, sky inside main              | Timestamps, sky timed separately                      | Timestamps, sky timed separately                      |

Metal places each alias slot on its own hazard-tracked heap, which delays access
to every resource on the heap until in-flight modifications of any of them
complete. A planner that wrongly shared a slot would make Metal _serialize_ where
the explicit backends race, so Vulkan synchronization validation, not a Metal
pixel comparison, is the oracle for aliasing.

Vendor upscaling SDKs are optional at engine build time; when an SDK is absent
its upscaler is not offered. The Vulkan build on macOS runs over a portability
driver and is a testing backend; it has no ray queries.
