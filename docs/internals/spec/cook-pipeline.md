# 6. Cook pipeline

The **cook** turns an authored file, with what it includes, and its source files into blobs. It has a
front half (load, expand, validate) and a back half (compile, pack, write).
`cn cook` runs it; `cn run -f` and `cn export` run it too.

```mermaid
flowchart TD
    A[".jsonl file"] --> B["parse + resolve Include"]
    B --> C["structural validation"]
    C --> D["expansion passes"]
    D --> E["semantic validation"]
    E --> F["asset -> baked record"]
    F --> G["payload compilation"]
    G --> H["resource stream assembly"]
    H --> I["scene partition"]
    I --> J["payload packing"]
    J --> K["data/0 .. data/N"]
    J --> L["cook-lock.json"]
    K --> M["thumbnail bake"]
```

## 6.1 Front half

**Parse and structural validation.** Every line must be valid JSON with a known
type, an object `args`, and at most one well-formed `$id`. Duplicate ids are
rejected. Each anonymous entry is given its `<Type>#<ordinal>` label as its id so
every later pass addresses entries one way.

**Unknown fields.** Each authored entry's args are walked against its
type's schema, into nested objects, lists and tagged-union payloads. A key the
schema does not name is an error, with the closest valid key suggested when one
is a few edits away; an object of no described shape is not looked into. The
check needs the schema, which the authoring tools build with.

**Expansion.** A fixed, ordered sequence of passes rewrites the loaded entries. Order
matters because later passes must see what earlier passes produced:

| Order | Pass                 | Produces                                                                                                     |
| ----- | -------------------- | ------------------------------------------------------------------------------------------------------------ |
| 1     | Scene imports        | Materials, meshes, props, skins, clips, lights and a camera, from a `.glb` / `.gltf` / `.fbx`.               |
| 2     | Stories              | Screens, text labels, hit regions from a Markdown story graph.                                               |
| 3     | Camera shots         | Camera presets applied to scenes.                                                                            |
| 4     | Light rigs           | Directional, point, and spot light sets.                                                                     |
| 5     | Material palettes    | Named material groups.                                                                                       |
| 6     | Prefabs              | Instantiated prop templates.                                                                                 |
| 7     | Room textures        | Per-surface texture assignment.                                                                              |
| 8     | Companions (round 1) | The window and shader stack implied by everything above.                                                     |
| 9     | AppConfig            | Application name and window title for distribution.                                                          |
| 10    | Screen children      | Each screen's `children`, lifted out into elements that name the screen.                                     |
| 11    | Engine defaults      | Main menu, HUDs, loading overlay, font, for a rendering application.                                         |
| 12    | Menus                | Screens, sprites, labels, hit regions, key bindings.                                                         |
| 13    | Option selects       | Settings rows to their primitives.                                                                           |
| 14    | Sliders              | Continuous settings rows to their primitives.                                                                |
| 15    | Panels               | Background sprite plus title label.                                                                          |
| 16    | Companions (round 2) | Companions for everything rounds 9-15 added. Idempotent over round 1.                                        |

Two properties govern expansion:

- **Injection is visible.** Every asset the cook adds without an authored line
  is recorded in `cook-lock.json` with its full args, so it can be copied into
  a file verbatim as an override. `EngineDefaults` flags switch
  individual injected defaults off.
- **Authored wins.** If the files declare an asset with the same `$id` as one a
  pass would generate, the authored entry shadows it. Same id and same type is a
  patch-merge with the author's fields winning; same id and different type is a
  hard error. Shadowing is recorded in the lock file.

**Semantic validation.** Runs on the expanded assets: cross-references resolve,
singleton constraints hold, per-type validators pass, and arguments are in
range. Every error is collected and reported together. `cn check` runs the front
half alone.

## 6.2 Back half

**Asset resolution.** Each expanded asset becomes a _baked record_: the
serialized runtime component, its discriminant, its asset id, and a payload
locator if it has one. The asset-to-component translation happens here, so the
runtime never performs it.

**Payload compilation.**

| Asset kind                | Compilation                                                                                                              |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| Mesh / model              | Import (glTF, GLB, FBX, OBJ), tangent generation, QEM-decimated LOD chain, index narrowing.                              |
| Procedural mesh           | Generator evaluation (room, box, plane, cylinder, sphere, water grid, extrusion, loft, lathe, sweep), repeat, mirror, cuts, LODs. |
| Terrain                   | Height grid from generated noise or a decoded heightmap texture, plus each grass layer's decoded density mask.           |
| Skinned mesh              | Body generation with automatic skin weights, bind pose, sparse morph targets, root-motion track extraction, LOD alternates, character capsule. |
| Character model           | Validation against its schema, synthesized shape targets, optional shape bake into the mesh.                             |
| Texture                   | Decode (PNG, JPEG, BMP, TGA, GIF, DDS, KTX2, HDR) or procedural generation, mip generation, block compression.           |
| Cubemap / environment map | Equirectangular-to-cube projection, irradiance and GGX prefilter convolution, or procedural sky and star fields.          |
| Color LUT                 | `.cube` parse into a 3D lookup payload.                                                                                  |
| Font                      | Signed-distance-field glyph atlas rasterization with real metrics.                                                       |
| Audio clip                | Validate the source decodes and store its bytes unchanged, or synthesize a `tone` into a WAV clip.                       |
| Shader / SDF volume       | Splicing of the world's HLSL hooks into engine templates and compilation for the target backend ([section 13.3](shaders.md#133-world-shaders)).          |
| Voxel chunk               | Palette resolution and hidden-face meshing.                                                                              |

**Scene partition.** Content reachable only from one scene is grouped into that
scene's _scene group_. Content shared between scenes, or used outside any scene,
belongs to no group and loads with the world. Groups let a multi-scene world
defer decoding and residency until a scene is pinned ([section 21.4](streaming.md#214-scene-residency)).

**Packing.** Payloads are appended into blob images under a size ceiling (1 GiB
by default); payloads that do not fit spill into overflow blobs. Each payload's
final locator is written back into its record. Per-scene payloads are packed
after the global set.

**Cook cache.** Compiled payloads are memoized in the build cache segment
([section 8.2](state-tree.md#82-cache-separation)) keyed by a digest of their args and source files, so an unchanged
source is not recompiled. A cook reports how many payloads were reused versus
compiled.

**Thumbnail bake.** A disk build closes by rendering an asset thumbnail set with
a CPU rasterizer. A thumbnail failure never fails a cook that produced valid
blobs.

## 6.3 cook-lock.json

Written beside the blobs. Provenance metadata, not part of the container format.

```json
{
  "engine_version": "0.19.0",
  "built_at": "2026-10-09T21:13:39.337773Z",
  "blobs": [
    { "path": "data/0", "checksum": "f4f8...", "payload_bytes": 42352312 }
  ],
  "assets": [
    { "name": "gfx", "id": 0, "kind": "Component", "discriminant": 1, "args_hash": "6d2e...", "payload_blob": null }
  ],
  "resources": [],
  "injected": [],
  "shadowed": []
}
```

| Field            | Purpose                                                                              |
| ---------------- | ------------------------------------------------------------------------------------ |
| `engine_version` | Injected defaults come from the engine, so their content can change across versions. |
| `blobs`          | Per-blob path, SHA-256, and payload byte count.                                      |
| `assets`         | Every asset under its handle, with its id, discriminant, and args hash.              |
| `resources`      | Assets compiled into the resource stream rather than the record table.               |
| `injected`       | Everything the cook added with no authored line, with full args.                     |
| `shadowed`       | Generated assets the files declared their own copy of, with the pre-merge args.      |

The recorded ids let a process that loads pre-cooked blobs without an in-process
cook rebuild the handle table exactly as the cook recorded it.
