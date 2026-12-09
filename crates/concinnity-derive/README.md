# concinnity-derive

Derive macros for the authored asset schemas of the
[Concinnity](https://crates.io/crates/concinnity) engine.

`#[derive(AssetFields)]` reads a schema struct's field types and generates the
authoring tables the build and the editor consult: which fields reference other
assets (and which asset types each may name), and which accept a closed
vocabulary. Deriving them from the types is what keeps the tables complete.

`#[derive(ReadableSerde)]` generates `serde::Serialize` and `serde::Deserialize`
for a type whose authored JSON uses serde attributes a binary format cannot read,
such as a `flatten`ed field or an internally tagged or untagged enum. The JSON
reads and writes that shape; the cooked blob encodes the type's plain fields in
declaration order. Only attributes that shape the readable form are accepted,
and any other serde key is a compile error, since dropping it could change the
binary form.

`#[derive(BlobForm)]` describes the fields and variants a type encodes into a
cooked blob, in order. The engine hashes every stored type's form into the stamp
a blob must match to load. A registered component a blob stores, or a field of
any described type, does not compile without one. A serialized payload is
described only once `describe_world` in the engine's `blob/form.rs` names it.

## Constraints

- Internal to the engine: `concinnity-engine` and `concinnity-cook` use it, and
  the facade does not re-export it. Components a library declares at runtime
  never reach an authored world, so they have no schema to describe.
- The generated code names `::concinnity_core::` and `::core` paths only, so it
  compiles inside the `no_std` core itself. `ReadableSerde` is the exception: it
  names `::serde`, so a crate deriving it depends on serde directly.
