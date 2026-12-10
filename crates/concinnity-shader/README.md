# concinnity-shader

The HLSL shader toolchain shared by
[Concinnity](https://crates.io/crates/concinnity)'s cook, renderer and export.

`dxc` compiles each shader to DXIL and SPIR-V, and the Metal path takes the
SPIR-V through spirv-cross (behind the `spirv-cross` feature) to MSL and a
metallib. A compile depends only on its source text, entry point and target,
so development runs and exports produce identical output.

A resource's Metal index is the number on its `register()`, in the Metal class
its kind implies. `[[vk::combinedImageSampler]]` is not supported.
