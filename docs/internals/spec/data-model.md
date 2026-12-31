# 4. Data model

## 4.1 Assets, components, and resources

Three vocabularies exist and are easy to confuse.

**Asset.** What an author declares in a `.jsonl` file: a `["Type", {args}]` entry
whose args may carry a `$id` other entries can name it by. This is the public
schema, documented in the [asset reference](../../user/assets/index.md).

**Component.** The runtime form of an asset that lives on an entity. Every engine
component type is registered once, in a single list, and its position in that
list is its discriminant: an 8-bit value that is both the blob tag and the
in-memory component id. It is _not_ a stable on-disk contract; reordering the
list changes every tag, which is safe only because every cook regenerates the
blob.

**Resource asset.** A compiled artifact addressed by a dense per-kind handle
rather than by entity: meshes, textures, materials, fonts, audio clips,
cubemaps, environment maps, color lookup tables, skinned meshes. These are
installed at load into per-kind tables that systems index by handle.

Some registered types never reach the blob in authored form:

- **Runtime-only** components are produced by systems and never authored
  (`SkeletonPose`, `FrameInput`).
- **Build-only** assets are authoring macros that expand away during the cook
  (`Include`, `SceneImport`, `StoryImport`, `CameraShot`, `LightRig`,
  `MaterialPalette`, `Prefab`, `CharacterModel`, `MainMenu`, `OptionSelect`,
  `Slider`, `Panel`).

An application may declare its own component types beside the engine's. They are
numbered from the first discriminant the engine does not use and get storage
like any other, but have no authoring name and no blob record: they are seeded
by application code. The component bitmask is 128 bits wide, which bounds the
engine and application sets together.

## 4.2 Identity

| Identity           | Meaning                                                                                                                                                       |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Asset id           | An asset's position in the expanded world, a dense 32-bit integer. The cook records each position's handle (its `$id`, or `<Type>#<ordinal>` when anonymous). |
| Typed reference    | A reference to another asset of a declared type. Authored as a `$id` string, validated against the target type and resolved to an asset id during the cook.   |
| Resource handle    | Dense index into the matching per-kind resource table.                                                                                                        |
| Entity             | Generational id minted when a component row is pushed.                                                                                                        |
| Payload locator    | `(blob_index: u32, offset: u64, len: u64)`: where a compiled payload lives.                                                                                   |

Names exist for authoring and diagnostics. By the time a frame is drawn, every
reference is a dense integer; the runtime never interns strings.

## 4.3 Entity storage

Storage is one column per component type. A column holds:

- the component values, densely packed;
- a row-aligned entity id per row;
- a row-aligned change tick per row;
- four column-level stamps.

```
Column<Transform>
  data      [ T0 ][ T1 ][ T2 ][ T3 ]
  entities  [ e7 ][ e2 ][ e9 ][ e4 ]
  ticks     [ 41 ][ 41 ][ 58 ][ 12 ]
  stamps    { changed, added, bulk, structural }
```

| Stamp        | Set when                                                                  |
| ------------ | ------------------------------------------------------------------------- |
| `changed`    | Any write of any kind. Drives whole-column change detection.              |
| `added`      | The last row was appended.                                                |
| `bulk`       | Whole-column mutable access was taken; every row must be assumed written. |
| `structural` | A row was added or removed; row positions and membership moved.           |

A consumer that tracks individual rows reads `bulk` and `structural` to decide
whether its per-row stamps still describe reality. Ticks are 32-bit and are
pulled forward when they fall more than half the range behind, so wraparound
never makes a stale row look fresh.

**Join index.** A side table maps an entity to its row in each column,
maintained by every structural edit. Removal is swap-remove, so the row moved
into the freed slot has its recorded position patched.

**Resources** are singleton values keyed by type, used for per-frame protocol
between systems ([section 10.5](execution-model.md#105-inter-system-protocol)).

**Events** are double-buffered queues with per-reader cursors. An event stays
readable for two update cycles, so every reader that runs after the writer sees
it, and each reader sees each event exactly once. This makes several system
couplings order-robust rather than order-critical.

**Hierarchy.** Entities may be parented. Transform propagation composes local
transforms down the hierarchy each tick, and despawning an entity removes its
whole subtree.
