# concinnity-derive

Derive macros for the asset schemas of the
[Concinnity](https://crates.io/crates/concinnity) engine.

- `AssetFields`: the authoring tables of asset references and closed
  vocabularies that the cook and the dev tooling consult.
- `ReadableSerde`: serde impls for types whose JSON form uses attributes a
  binary format cannot read, such as `flatten` or untagged enums.
- `BlobForm`: the field layout a type encodes into a blob, hashed into the
  stamp a blob must match to load.

Internal to `concinnity-engine` and `concinnity-cook`.
