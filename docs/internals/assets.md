# Assets

How an asset type is defined, registered and documented, and what adding one
takes. The spec's [data model](spec.md#4-data-model) defines assets,
components and resources; the [asset reference](../user/assets/index.md) lists every
type and field.

## Three groups

Every declarable type is in exactly one group, and the group decides where it
is listed:

| Group      | What it is                                                                 | Listed in                                                       |
| ---------- | -------------------------------------------------------------------------- | --------------------------------------------------------------- |
| Stored     | A component: has a column, a `ComponentTag`, and can live on an entity.    | `stored:` in `for_each_component!`, `concinnity-engine/src/ecs/registry.rs` |
| Resource   | Compiled into the blob's resource stream and addressed by a per-kind handle. | `resource:` in the same macro                                   |
| Build-only | An authoring macro the cook expands away before a blob is written.        | `concinnity-cook/src/authoring/registry/build_only.rs`          |

Stored entries are further marked `external` (authored in a world) or
`runtime` (only minted by a running world, such as `Transform` or
`SkeletonPose`).

## Where a type lives

A type is defined in the engine module that owns its concept, beside the
runtime code that uses it: `Decal` in `render/decal`, `AudioEmitter` in
`audio`, `GraphicsConfig` in `settings`. Its row in the registry is what makes
it a component. `concinnity-engine/src/components/mod.rs` only re-exports every
type into the one flat namespace that worlds and the cook name them by.

When an authored form differs from the component it bakes into, the authored
schema is re-exported from `components/cook.rs` under the asset's name, and the
registry row names it with `args:` (or `ui_args:` for a form in the cook's
`ui` module).

## The registry row

The row's position is the component's discriminant: its blob tag and its
in-memory id. Reordering rows is allowed, since every cook regenerates blobs and
the blob stamp changes with it, but the total must stay under 128 (the width of
`ComponentMask`).

The flags in a row's braces are documented above `cn_impl_components!` in
`registry.rs`. The ones that come up most:

| Flag            | Meaning                                                                                      |
| --------------- | -------------------------------------------------------------------------------------------- |
| `compiled`      | Has a payload; the cook compiles it and fills `self.locator`.                                |
| `singleton`     | At most one per world.                                                                       |
| `renders`       | Holding one makes the world windowed and gives it a `Window`.                                |
| `live`          | Read every frame, so in-place writes apply. No build-time expansion may read its args.       |
| `consumed`      | Drained during `World::start`; `consumed: X` names the runtime component left in its place.  |
| `validate: f`   | The clamp in `components/validate.rs` applied when the record is baked.                      |
| `useful_blank`  | Meaningful with only default args.                                                           |

## Derives and documentation

An authored type derives `serde::Serialize`, `serde::Deserialize`,
`AssetFields`, `AssetDefault` and `BlobForm`, with `#[serde(default)]`. Field
defaults go in `#[asset(default = ...)]`. `concinnity-engine/src/render/decal/mod.rs`
is a compact example.

The type's rustdoc is the published asset reference: `cargo xtask docs`
renders it into `docs/user/assets/`, and `cn docs` prints the same pages. So:

- Write it for someone authoring the asset, human or agent. Say what the asset
  does and what each field means. Leave out how a dev tool treats it.
- Link other assets as `[Name](#name)`; the generator rewrites these.
- In a rust example, reach the type behind a hidden
  `# use concinnity_engine::components::X;` line, or
  `# use concinnity_cook::authoring::...;` for a build-only type.
- Regenerate the pages after any change to a type's rustdoc or fields (see
  [Building](../development/building.md#generated-docs)).

## Adding an asset type

1. Define the struct in the owning engine module, with the derives above and
   rustdoc on the type and every field.
2. Re-export it from `components/mod.rs`.
3. Add its row to `for_each_component!` with the flags it needs. A build-only
   type instead gets a module under `concinnity-cook/src/build_only` with its
   schema and expansion, and an entry in
   `concinnity-cook/src/authoring/registry/build_only.rs`.
4. Put range clamps in `components/validate.rs` and name them with
   `validate:`. Checks that need other assets or a compiler go in
   `concinnity-cook/src/check`.
5. For a `compiled` type, add its compiler under `concinnity-cook/src/compile`
   and its decoder under `concinnity-engine/src/bake`. See [Cook](cook.md).
6. Give it a consumer: a system whose gate looks for it (see
   [Systems](systems.md)) or a load-time pass.
7. If a saved edit should apply to a running world without a restart, add an
   applier under `concinnity-cli/src/hot_reload/appliers`. A type with no
   applier reloads the world.
8. Regenerate the reference docs.

## Authoring conventions

- In world data, set `$id` only on an entry something references.
- A reference field is a typed handle (`TextureHandle`, `Handle<K>`), resolved
  to a dense id by the cook. The runtime never looks up a string.
