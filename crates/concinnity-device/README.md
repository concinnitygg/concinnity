# concinnity-device

GPU backends for the [Concinnity](https://crates.io/crates/concinnity)
engine: the hardware-facing renderers, Metal (macOS), DirectX 12 (Windows),
Vulkan (Windows/Linux) and WebGPU (web browsers), plus the shared native
window and input layers.

The build script resolves the target into one `backend_*` cfg per backend it
compiles: the target's own, plus Vulkan beside it with the `vulkan` feature. A
web browser build compiles WebGPU alone, through `wgpu`; its tests run on the
desktop through wgpu's native layers.
The engine drives a backend through the `RenderBackend`/`SceneControl`
trait seam defined in `concinnity-engine`'s `render` module, obtained from
`init_backend` as a `Box<dyn RenderBackend>`; no consumer names a concrete
context type.

## Constraints

- Owns GPU submission and windowing only: no gameplay, ECS runtime, audio,
  or physics.
- The GPU-free render-prep (culling, draw building) lives in
  `concinnity-engine`; this crate consumes its output.
- macOS Vulkan runs over the MoltenVK ICD and is a testing path, not a
  shipping one.
