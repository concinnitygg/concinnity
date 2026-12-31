# 21. Streaming and residency

## 21.1 Policy core

The streaming decision logic is pure: given each item's priority score, a
per-frame load budget, and a residency cap, it decides what to load and what to
evict. It performs no I/O, spawns no threads, and touches no backend.

| Item field  | Meaning                                                        |
| ----------- | -------------------------------------------------------------- |
| state       | Unloaded, pending, or resident.                                |
| score       | Lower is more urgent; squared camera distance.                 |
| last touch  | LRU tiebreak between equal scores.                             |
| bytes       | Resident GPU footprint, reported on load.                      |
| blocked     | Never loaded, and evicted if resident.                         |

Squared distance keeps the core free of square roots.

## 21.2 Pools

Three pools stream independently: albedo and normal textures, mesh geometry, and
voxel chunks. Each frame the streaming system scores every item against the
camera, plans loads and evictions, and dispatches to background workers. Results
return as recorded ops that upload at the next submission.

A texture is scored by the nearest draw that samples it (albedo and normal maps
share one pool). A mesh is scored by its bounds center; meshes are sub-allocated
from GPU heaps. Only static, frustum-cullable draws stream; rooms and dynamic
props stay resident so structural geometry never pops in.

## 21.3 Payload sources

When the blobs are disk-backed, the streamer re-reads each payload from its blob
file using the header-derived offset, so streamed bytes never stay resident in
RAM. A world cooked in memory streams from the in-memory payloads.

## 21.4 Scene residency

Content exclusively owned by an unpinned scene is _blocked_: never loaded, and
evicted if resident. Pinning a scene unblocks its group, and the streamer decodes
its textures, meshes, and shader containers off the main thread. A scene's load
state is unloaded, loading, resident, or draining, which the loading overlay
reports.

## 21.5 Back-off

**Device memory.** A GPU allocation failure during a draw or upload is recorded in
a shared resource; the streaming valve reduces the residency target.

**Process memory.** Resident set size is sampled about twice a second (driven by
the frame counter, since reading it is a system call). Sustained pressure narrows
the budget.
