# 2. Design principles

These constraints explain most of the structure that follows.

**Asset-driven, not script-driven.** There is no embedded scripting language and
no user-supplied bytecode. Runtime behavior emerges from asset composition: a
`Behavior` asset is a compiled tree of typed nodes over typed state, not a
program interpreted from source. The entire runtime surface is therefore
knowable at build time, which is what makes validation, system gating, and
ahead-of-time compilation possible.

**Cook once, play many.** Everything expensive happens in the cook: source
imports, mesh compilation and decimation, texture encoding, shader compilation,
image-based-lighting convolution, font rasterization. The runtime loads compiled
payloads and uploads them. No asset compiler ships in the player.

**Closed-world storage.** The set of engine component types is fixed when the
engine is compiled. An application may declare additional runtime-only types
beside them ([section 4.1](data-model.md#41-assets-components-and-resources)), but there is no open-world insertion of arbitrary
types at runtime. This buys dense storage, a bitmask scheduler, and exhaustive
dispatch.

**Gated systems.** No world declares a system. Each engine system has a _gate_
that inspects world content and returns a constructed system or nothing. A world
with no audio content opens no audio device; a world with no physics content
builds no physics simulation. A system written outside the engine is registered
on the world instead, naming the tick _phase_ it runs in.

**One-way dependencies.** The engine's parts form a directed acyclic graph. The
runtime vocabulary knows nothing about file paths; the compiled-format code
performs no I/O; the cook is never linked into a shipped player.

**Platform code stays behind a facade.** Metal, DirectX 12, and Vulkan live
behind one backend interface, with exactly one compiled into a build. Nothing
above that boundary names a concrete backend type, and vendor SDKs (upscalers,
ray tracing extensions) are confined to the backends that use them.

**Untrusted input is decoded defensively.** Compiled payloads and
artist-supplied source files are bytes the process did not produce. Their
decoders use bounds-checked readers and checked size arithmetic, so a truncated
or hostile file is an error, not a crash or an out-of-bounds read.

**Determinism where it is cheap.** Simulation runs on a fixed tick; parallel and
serial schedules must produce identical world state; physics, particles, and
camera tracks are bit-identical across runs given a fixed frame rate.
