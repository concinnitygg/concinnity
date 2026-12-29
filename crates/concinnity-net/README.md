# concinnity-net

Multiplayer sessions for the
[Concinnity](https://crates.io/crates/concinnity) engine: one player hosts a
world, and others join, leave and return to it. The host shares what is in the
world, and keeps every player's copy right when messages go missing.

The crate opens no connection itself. `Host` and `Client` take the bytes that
arrived and the current time, and hand back what to send and what happened.

Run its checks from this folder:

```sh
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```
