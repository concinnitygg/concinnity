# 3. Engine architecture

## 3.1 Parts

The engine is divided by job, so that each part's dependencies match what it
does and a shipped player carries none of the build machinery.

| Part                | Responsibility                                                                                                                                                                           |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Core**            | The runtime vocabulary and the CPU compute over it: components, entity storage, scheduling, the compiled-world format, render preparation and the render graph, physics, behaviors, animation, audio policy, input, UI, HUDs, settings, streaming pools, story playback, bake algorithms. Platform-independent, needs no operating system (`concinnity-core` for math, memory and fan-out; `concinnity-engine` for the rest). |
| **Host**            | What the engine needs from the machine it runs on: the state tree and its paths, the blob store, threads and their priorities, process memory queries.                                 |
| **Engine runtime**  | The application loop and the adapters that need an operating system: the graphics driver, the audio mixer, gamepads, the streaming load threads, and the file stores behind settings, saves and crash reports. |
| **Device**          | The hardware-facing layer: the Metal, DirectX 12, and Vulkan backends, windowing, presentation, upscaler SDK integration, and GPU memory allocation.                                   |
| **Shader toolchain** | Compiles the engine's single-source HLSL into each backend's format. Used at engine build time, by the renderer for hot reload, and by the cook for world shaders.                     |
| **Cook**            | The build side: parsing, expansion, validation, source import, payload compilation, packing, thumbnail baking.                                                                         |
| **Developer tooling** | Everything the developer CLI does: project scaffolding, build orchestration, the API, export packaging, documentation generation.                                                     |

The public framework is one library facade over these parts. It is tiered:

| Tier          | Contents                                                                                                      |
| ------------- | ------------------------------------------------------------------------------------------------------------- |
| Minimal       | The asset vocabulary, a `World` to build from it, and a headless app that steps it on a virtual fixed clock. No operating system, no GPU. |
| Standard      | The full runtime: windowing, the native render backend, audio, input, streaming.                              |
| Cook          | Adds in-process cooking, so a host can build a world from authored entries without the CLI.                   |
| CLI           | Adds the developer CLI.                                                                                       |

## 3.2 Products

| Product      | Purpose                                                                                                                                |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| `cn`         | Developer CLI: `cook`, `check`, `run`, `bench`, `add`, `rm`, `list`, `explain`, `export`, `docs`, `serve`, `mcp`, `vendor`, `version`. |
| `concinnity` | The shipped player. Loads compiled blobs relative to its own executable and plays them. No API, no compiler.                           |
| Library      | The framework facade, for applications that construct and run worlds in code.                                                          |

`cn run` and the player drive the same loop; they differ in where the state root
is anchored and how missing content is reported. `cn run -f` cooks a file in
memory and hot-reloads it, and `cn serve` and `cn mcp` run sessions an outside
caller opens and drives through the API. None of these paths exists in a shipped
player.

## 3.3 Platforms and backends

| Platform | Default backend | Alternatives                                   | Windowing                         |
| -------- | --------------- | ---------------------------------------------- | --------------------------------- |
| macOS    | Metal           | Vulkan over a portability driver (testing only) | AppKit                            |
| Windows  | DirectX 12      | Vulkan                                         | Win32                             |
| Linux    | Vulkan          | none                                           | GLFW (X11 and Wayland)            |
| iOS      | Metal           | none                                           | Host-owned view (`EmbeddedSurface`) |

On a platform that has one, a build always compiles the default backend, and
Vulkan joins it under the `vulkan` feature; the backend is then chosen at
launch. A build with no backend runs a world with nothing to draw, or one that
declares `AppConfig.headless`, and refuses any other. DirectX 12 can fall back to the WARP software adapter.

## 3.4 Layering rules

- Core performs no I/O and names no platform API. Its compiled-format code is a
  pure bytes-to-metadata transform; callers own reading and writing.
- The cook carries no backend selection and no native GPU dependency, so it runs
  on a build host with no GPU.
- The runtime systems communicate only through the world ([section 10.5](execution-model.md#105-inter-system-protocol)). The
  render path consumes an owned snapshot and cannot read live world state
  ([section 11.1](rendering-architecture.md#111-extract-and-submit)).
- Shared CPU/GPU data structures have one definition per side and a test that
  asserts their sizes and field offsets agree.

## 3.5 Execution phases

| Phase   | Where it runs                       | Inputs                         | Outputs                                     |
| ------- | ----------------------------------- | ------------------------------ | ------------------------------------------- |
| Cook    | Developer machine or build host     | `.jsonl` files, source files   | `data/` blobs, `cook-lock.json`, caches     |
| Run     | Developer machine or end-user device | Blobs (or an in-memory cook)  | Frames, audio, saves, settings, crash reports |
| Export  | Developer machine                   | One application, a built player | A platform bundle                          |

## 3.6 Implementation notes

- The engine is written in **Rust**. Core is written without the standard
  library (allocation only), which is what makes the minimal tier portable.
- Engine shaders are written once in **HLSL** and compiled with **dxc** to DXIL
  and SPIR-V; **spirv-cross** translates SPIR-V to MSL for Metal ([section 13](shaders.md)).
- Physics, the behavior VM, the render graph, the streaming policy, and the
  compiled-world format are the engine's own; none is a third-party library.
- Third-party components are used for audio mixing and output, gamepad input,
  image and audio decoding, font rasterization, and the vendor upscaler SDKs
  (FidelityFX, NVIDIA Streamline, Intel XeSS, MetalFX). The Windows ones are
  loaded when an app runs rather than linked, so a build needs none of them.
- Logging uses a structured logging layer whose filter can be set from the
  standard environment variable of the logging ecosystem; it defaults to `info`
  in debug builds and `warn` in release builds.
