# 13. Shaders

## 13.1 Single source

Every engine shader is written once in HLSL. The toolchain:

```mermaid
flowchart LR
    H["HLSL source<br/>+ shared fragments"] --> D["dxc"]
    D --> X["DXIL<br/>(DirectX 12)"]
    D --> S["SPIR-V<br/>(Vulkan)"]
    S --> C["spirv-cross"]
    C --> M["MSL -> metallib<br/>(Metal)"]
```

Programs are assembled by splicing shared fragments and injecting variant and
backend defines; the assembled text is the key for a content-addressed cache. Every
resource declares an explicit register, from which the Metal binding index is
derived, and tests verify both the Metal and DXIL bindings against what each
host binds. Constants shared between host and shader are defined once and
verified by test.

## 13.2 Production and caching

Nothing is compiled at engine build time. Export compiles every declared engine
program for the player's graphics APIs and ships them in one file among the
compiled world's blobs (`data/shaders`). At runtime a program is fetched from
that shipped set when its source digest matches, else from the runtime cache
segment, else compiled and cached. A shipped player therefore compiles nothing
at start-up and needs no shader compiler; a development run compiles each
program on first use. Driver pipeline caches are persisted per adapter
([section 8.2](state-tree.md#82-cache-separation)).

In a development session, engine shaders hot-reload from the source checkout.

## 13.3 World shaders

A `Shader` asset is one or two `.hlsl` files defining hooks the engine's own
main-pass entries call:

- `shade`, required: computes the surface color for a vertex output and the
  object's data, and may call the engine's own surface shading.
- `transform`, optional: modifies vertices after skinning and instancing. The
  pre-pass uses the same hook, so depth, normals, and motion match the lit
  surface.

The cook splices the hooks into the engine templates under line directives and
compiles every entry the target backend consumes into the world, so diagnostics
name the author's file and line. Before compiling, it refuses a file that has an
`#include` or that declares anything a renderer would have to bind (a constant
buffer, a texture, a buffer or a plain global), so a shader reads nothing
outside the files the asset names and fails the same way for every backend.
Each world shader gets its own cull bucket and pipeline; shadow and depth-only
passes do not run the shade hook.

A `Shader` lists up to eight names in `params`, and a `Material` gives each a
number by name. The cook turns the names into slots of the material's row in the
parameter table, and splices in a `params` struct that each entry point fills
from that row, so both hooks read `params.<name>`. A name the shader does not
list fails the build.

`SdfVolume` fields are compiled the same way, defining a distance function and
shading (surface mode) or a density sample (volumetric mode), with up to 32
parameters.

The cook stores both kinds' Metal entries as MSL text. Export compiles each to a
metallib and ships it with the engine's programs, found by the digest of that
text.
