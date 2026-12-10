# concinnity-host

Host services for the [Concinnity](https://crates.io/crates/concinnity)
engine:

- `store`: the project's on-disk state tree.
- `thread`: the worker pool and per-thread interner.

The two modules never depend on each other.
