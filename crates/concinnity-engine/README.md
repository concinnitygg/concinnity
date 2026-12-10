# concinnity-engine

The `no_std` engine of [Concinnity](https://crates.io/crates/concinnity): the
ECS, components, systems, render preparation and render graph, and the `.cnb`
blob format.

## Constraints

- `no_std`: math goes through `libm`, not std's float methods.
- Never depends on `concinnity-cook`, so a shipped app links no importers or
  compilers.
