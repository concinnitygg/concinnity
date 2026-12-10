# concinnity-toolchain

Build-script support for the
[Concinnity](https://crates.io/crates/concinnity) workspace: backend cfgs,
source hashing and the version stamp.

A build script that compiles the renderer emits one cfg per backend
(`backend_metal`, `backend_dx`, `backend_vk`, `backend_webgpu`):

```rust
// build.rs
fn main() {
    concinnity_toolchain::setup_graphics_backends();
}
```

A package that enables `concinnity`'s `vulkan` feature needs a `vulkan`
feature of its own, since a build script cannot see its dependencies' features.
