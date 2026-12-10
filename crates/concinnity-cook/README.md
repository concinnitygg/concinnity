# concinnity-cook

The build side of the [Concinnity](https://crates.io/crates/concinnity)
engine: the authored asset model, validation, and the cook pipeline that
compiles an application into the blobs the runtime reads.

## Constraints

- Build-side only: the runtime crates never depend on this one.
- Importers report errors on malformed input rather than panic.
