# Cook

How `concinnity-cook` turns a world's `.jsonl` files and source files into
compiled blobs. The spec describes the [authoring format](spec.md#5-authoring-format),
the [cook pipeline](spec.md#6-cook-pipeline) and the
[compiled format](spec.md#7-compiled-format).

## Stages and their modules

The crate's modules follow the stages in order. `concinnity-cook/src/lib.rs`
lists them.

| Stage                    | Module                         | Does                                                                                                         |
| ------------------------ | ------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Parse                    | `authoring/world`              | Reads `["Type", {args}]` lines into `WorldJsonlAsset`s, resolves `Include`, checks names and types (`load_world`). |
| Unknown fields           | `check/unknown_fields`         | Walks each authored entry's args against its type's schema and reports every key it does not name.          |
| Expand                   | `build_only`, `ui`             | Expands every build-only type into the assets it stands for, and injects companions and engine defaults.    |
| Check                    | `check`                        | Semantic validation: per-asset args, cross-asset references, world-shape rules. Collects every error.       |
| Desugar and partition    | `pipeline/desugar`, `pipeline/partition` | Rewrites source-backed and generated assets into inline data; splits components from resources.   |
| Compile                  | `compile`, `import`, `codec`   | Turns each asset's args and source files into its payload. `import` reads scene files, `codec` decodes images. |
| Pack                     | `pipeline/pack`, `blob`        | Compiles payloads on the build pool and packs them into blobs, filling each locator.                        |
| Lock                     | `pipeline/lock_provenance`     | Records what each resource came from, for `cook-lock.json`.                                                  |

`build_only::prepare_world` runs the read-only front half (parse, expand,
check) once and returns everything the compile stage needs. Validation without
compiling (`pipeline/validate.rs`) stops there. `pipeline/entry.rs` holds the
public entry points that run the whole thing.

## Shared with the engine

The engine owns the vocabulary and the payload formats; the cook owns producing
them:

- Component and resource types, their registry rows and bake-time validators
  are in `concinnity-engine` (see [Assets](assets.md)).
- Payload decoders and shared payload types are in `concinnity-engine/src/bake`.
  A compiler in `compile` encodes what a decoder in `bake` reads, so change
  them together.
- The blob container is `concinnity-engine/src/blob`. Its stamp hashes the
  stored types, so a blob from a build with a different schema refuses to load
  instead of misreading.

## The build cache

`cache` stores expensive, deterministic outputs (IBL convolutions, scene
imports, thumbnails) under a hash of their inputs. It is best-effort: a miss
recomputes, and deleting `cache/` only costs time. A cache entry's key must
include every input that changes the output; a missing input serves stale
results.

A reference to another asset compiles to that asset's position in the world,
which any added, removed or moved asset shifts. So a cached payload never holds
one: `pipeline/pack` compiles payloads with empty name tables, and every cook
bakes the records, where references belong. What a payload does read of other
assets goes in `BuildAsset::dependency_args`.

## Rules

- Source importers read files the process did not produce. Use bounds-checked
  readers and checked arithmetic so a malformed file is an error, never a
  panic or an out-of-bounds read.
- Collect errors rather than stopping at the first, so one cook reports
  everything wrong with a world.
- The cook needs no GPU. It must run on a build host with no graphics device.
- Output is deterministic: the same inputs produce the same blob bytes.
