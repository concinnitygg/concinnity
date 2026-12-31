# 22. Memory management

## 22.1 Facilities

| Facility       | Purpose                                                                                                            |
| -------------- | ------------------------------------------------------------------------------------------------------------------ |
| Counters       | Global heap live, peak, and churn, sharded per thread, driven by the optional tracking allocator.                  |
| Ledger         | Tagged byte accounting (textures, meshes, audio, scratch) across host and device memory, against optional budgets. |
| Frame arena    | Bump allocator for per-frame working memory.                                                                       |
| Pool           | Fixed-capacity storage for a churning population.                                                                  |
| Inline vector  | A sequence that keeps its first element inline, for per-entity collections that usually hold one item.             |

## 22.2 What the counters measure

The counters measure the language runtime's heap, not "the engine". They see
every allocation the process makes through it (engine, tools, and libraries) and
none of the memory it never allocated: GPU driver allocations, mapped files,
thread stacks, and the binary image. The gap between tracked bytes and process
resident size is that remainder, not untracked engine waste.

The ledger explains a portion of both realms by name, and what it explains is a
**floor**, since it holds only what someone reports. GPU memory is accounted in
the ledger but allocated in the device layer, because device allocations are
heap-and-offset rather than pointers, their frees wait for frames in flight, and
placement rules differ per backend.

## 22.3 Frame scratch

The world owns a bump arena reset at the top of every step. A frame that outgrows
the reserve falls back to the heap and still renders; overflow is reported once
per frame, only while the count is climbing, with the observed peak that should
size the reserve.

## 22.4 Device memory

Each backend sub-allocates leases from large device heaps rather than allocating
per resource. Leases are scoped, placement respects heap-granular hazards (only
pools with compatible access patterns share a heap), and freed memory is deferred
until the frames that could still reference it have retired. Streamed geometry
and textures are staged through upload rings.
