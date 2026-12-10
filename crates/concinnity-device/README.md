# concinnity-device

GPU backends for the [Concinnity](https://crates.io/crates/concinnity)
engine: Metal, DirectX 12, Vulkan and WebGPU, plus the native window and input
layers.

The engine drives a backend through the `RenderBackend` trait from
`concinnity-engine`, obtained from `init_backend`.

## Constraints

- Owns GPU submission and windowing only.
- GPU-free render prep (culling, draw building) lives in `concinnity-engine`.
