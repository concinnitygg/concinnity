# Rendering

Where a frame is built and drawn, and the rules that keep three graphics APIs
behind one seam. The spec covers the model in
[rendering architecture](spec.md#11-rendering-architecture), the techniques
in [rendering techniques](spec.md#12-rendering-techniques), every pass in the
[render pass catalog](spec.md#appendix-a-render-pass-catalog), and
[shaders](spec.md#13-shaders).

## The split

| Layer                 | Where                                             | Owns                                                                                                     |
| --------------------- | ------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Layouts and math      | `concinnity-engine/src/gfx`                        | `repr(C)` structs shared with shaders (`gfx/render_types`), projection, frustum, LOD and other pure kernels. |
| Render prep           | `concinnity-engine/src/render`                     | Extraction, the frame plan, the render graph, per-pass record builders, and the backend seam.            |
| Graphics driver       | `concinnity-runtime/src/render`                    | `GraphicsSystem`: builds the backend, streams payloads, and submits each frame.                         |
| Backends              | `concinnity-device/src/{metal,directx,vulkan,webgpu}` | Everything that names a graphics API: resources, pipelines, the graph executor, upscaler SDKs.         |
| Shader toolchain      | `concinnity-shader`                                | dxc to DXIL and SPIR-V, spirv-cross to MSL, Tint to WGSL, binding layouts.                              |

Render prep owns no device or window. It builds a frame's work and hands it to
whichever backend implements the seam.

## A frame

1. **Extract** (`render/frame/extract`): read world state into an owned
   `RenderSnapshot`. All world reads on the frame path happen here, so
   submission cannot reach the world and extraction cannot reach the GPU.
2. **Plan** (`render/frame/plan`): decide the views, shadows, temporal state and
   which passes this frame needs.
3. **Build the graph** (`render/render_graph/frame`): `build_frame_graph`
   declares each needed pass with its reads and writes. The compile pass
   derives order, barriers, transient lifetimes and aliasing, and splits work
   across the graphics and async-compute queues.
4. **Execute** (`graph_exec.rs` in the Metal, DirectX and Vulkan backends):
   walk the `CompiledGraph`, translate its barriers, and record each pass.

Simulation systems that need a GPU change queue it as an op
(`render/frame/ops.rs`); the submit path replays ops in record order.

## The backend seam

`RenderBackend` in `render/backend/mod.rs` is the required half. Everything else
is a supertrait per feature, each in its own file under `render/backend`, so a
backend implements a feature in one place. Most methods have defaults, and the
default follows one rule:

- A **feed** (state the backend draws from) defaults to doing nothing and
  succeeding.
- A **request** (an outcome the caller builds on, such as a screenshot or a
  readback) defaults to `RenderError::Unsupported`, so "not done" is never
  mistaken for "done".
- A **window hint** defaults to doing nothing.

A caller that must know whether a feature lands checks `DeviceCapabilities`
first. Nothing above `concinnity-device` names a concrete backend type.

## Adding a render pass

1. Add its `PassId` to `pass_ids!` in `render/render_graph/passes.rs`, with a
   stable timing name.
2. Declare it in `build_frame_graph` under the condition that needs it, with
   every texture and buffer it reads and writes. A missing declaration means a
   missing barrier.
3. Put the record builders and any shared layouts in `render` and `gfx`.
4. Write the shader once in HLSL (below) and add its program to
   `render/shader/programs`.
5. Record it in each native backend's executor (`graph_exec.rs`) and its pass
   module.
6. Add it to the pass catalog in the spec.

## Shaders

Engine shaders are single-source HLSL in
`concinnity-engine/src/render/shader/hlsl`. `render/shader/programs` declares
each program (file, entry point, variant gates) as plain data, which both the
renderer and export iterate. Programs compile on first use through
`concinnity-shader` and are cached by content; an export compiles them ahead of
time. A build needs no shader compiler.

A shader edit is picked up by hot reload in a dev session, so iterate on a
running app rather than rebuilding.

## Rules

The [runtime code guidelines](../development/guidelines.md#runtime-code) apply
to every frame. Specific to rendering:

- **Shared CPU/GPU structs.** Every `repr(C)` struct a shader also declares has
  a unit test asserting its `size_of` and each field's `offset_of!` against the
  shader layout. `float3`, `float4` and `float4x4` are 16-byte aligned on the
  GPU, so pad explicitly or use packed types. Follow the `*_layout_matches_msl`
  tests in `gfx/render_types/tests.rs`.
- **Vendor code stays in its backend.** Upscaler SDKs, ray-tracing extensions
  and platform window code live in `concinnity-device` behind the backend's
  cfg. The API-independent half of the upscalers is `upscale_sdk`.
- **Gate effectively.** A pass that has nothing to do this frame stays out of
  the graph rather than running empty.
