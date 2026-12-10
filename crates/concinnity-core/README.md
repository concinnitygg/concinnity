# concinnity-core

The `no_std` foundation of the [Concinnity](https://crates.io/crates/concinnity)
engine: math, allocation, thread fan-out, and small primitives.

## Constraints

- `no_std`: math goes through `libm`, not std's float methods.
- Depends on no other Concinnity crate.
