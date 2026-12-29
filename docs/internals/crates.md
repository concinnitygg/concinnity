# Crates

Which crate owns what, and which way dependencies run. The spec's
[engine architecture](spec.md#3-engine-architecture) gives the parts and
their layering rules; this page maps them onto the workspace.

## The workspace

| Crate                  | Owns                                                                                                                   | `std` |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------- | ----- |
| `concinnity-core`      | Math, the allocation layer, thread fan-out, small shared primitives. Knows nothing of worlds.                          | no    |
| `concinnity-derive`    | Derive macros for asset schemas (`AssetFields`, `AssetDefault`, `BlobForm`, `Vocabulary`, `TaggedUnion`).              | n/a   |
| `concinnity-engine`    | The engine: ECS, the component registry, every system, render preparation, the render graph, bake kernels, blob format. | no    |
| `concinnity-host`      | What the engine needs from the machine: the state tree on disk, the thread pool, the clock, process readings.          | yes   |
| `concinnity-shader`    | The HLSL toolchain: dxc, spirv-cross to MSL, Tint for WebGPU, binding layouts.                                         | yes   |
| `concinnity-device`    | The GPU backends (Metal, DirectX 12, Vulkan, WebGPU), windowing, presentation, upscaler SDKs.                          | yes   |
| `concinnity-runtime`   | The run loop, the graphics driver, and the OS adapters lent to engine systems (audio out, gamepads, file stores, crash capture). | yes   |
| `concinnity-cook`      | The build side: the authored model, expansion, validation, import, payload compile, packing.                         | yes   |
| `concinnity-api`       | What the front ends share: authoring, the API and its tools, sessions, hot reload, the page agent, export, docs.       | yes   |
| `concinnity-cli`       | The front ends themselves: the `cn` commands and the local server behind `cn serve` and `cn mcp`.                      | yes   |
| `concinnity`           | The public facade and the two binaries, `cn` and the shipped player `concinnity`.                                     | yes   |
| `concinnity-net`       | Multiplayer sessions, apart from any engine: joining, leaving, returning, player limits, sharing what is in a world, connections on a local network. | yes   |
| `concinnity-web`       | The player for `wasm32-unknown-unknown`.                                                                               | yes   |
| `concinnity-toolchain` | Build-script support: backend cfg resolution, source hashing, the version stamp.                                       | yes   |
| `concinnity-testing`   | Test scaffolding, a dev-dependency only. See [Testing](../development/testing.md).                                                    | yes   |
| `xtask`                | `cargo xtask` tasks: the CI checks, version bumps, the checked-in reference docs, and capturing and comparing frames. | yes   |

Outside `crates/`, `apps/web` is the React UI that `cn serve` embeds and
`apps/marketing` is the public site, which also renders the user docs in
`docs/user/`.

## Dependency direction

An arrow points from a crate to one it depends on. The web player,
`xtask`, and the test and build-script crates are left out.

```mermaid
flowchart BT
    core[core]
    derive[derive]
    engine[engine] --> core
    engine --> derive
    host[host] --> engine
    shader[shader] --> core
    device[device] --> engine
    device --> host
    device --> shader
    runtime[runtime] --> device
    runtime --> host
    cook[cook] --> host
    cook --> shader
    cook --> engine
    api[api] --> runtime
    api --> cook
    cli[cli] --> api
    facade[concinnity] --> cli
```

The edges that matter:

- `concinnity-engine` is `no_std` and does no I/O. It reaches the machine only
  through seams a host fills in, such as `SystemHost` (`schedule.rs`) and
  `RenderBackend` (`render/backend`).
- `concinnity-cook` depends on the engine for the component vocabulary. The
  engine never depends on the cook, and the runtime never links it, so a
  shipped player carries no build code.
- Only `concinnity-device` names a graphics API. Everything above it drives a
  `Box<dyn RenderBackend>`.
- `concinnity-api` depends on neither clap nor `concinnity-cli`, and serves no
  HTTP.
- In `concinnity-runtime`, kira is named only in `src/audio`, and gilrs only
  in `src/gamepad.rs`.

## Where new code goes

- A new asset type or system: in the engine module that owns its concept, not
  in a catch-all. See [Assets](assets.md) and [Systems](systems.md).
- Anything that needs the OS (files, threads, devices): `concinnity-host` or
  `concinnity-runtime`, behind a seam the engine defines.
- Anything only the build needs (importers, encoders, validation that runs a
  compiler): `concinnity-cook`.
- Platform or vendor API code: inside its backend in `concinnity-device`, gated
  by the backend's cfg (`backend_metal`, `backend_dx`, `backend_vk`,
  `backend_webgpu`), which `concinnity-toolchain` resolves in each build
  script.
- Dev-only behavior (anything `cn` does that a shipped player must not):
  `concinnity-api`. Only arguments, what a command prints, and HTTP go in
  `concinnity-cli`.

Keep visibility narrow, as the
[guidelines](../development/guidelines.md#code-structure) describe.
