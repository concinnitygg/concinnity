# concinnity-net

Multiplayer sessions for the
[Concinnity](https://crates.io/crates/concinnity) engine: one player hosts a
world, and others join, leave and return to it. The host shares what is in the
world, and keeps every player's copy right when messages go missing.

`Host` and `Client` open no connection. They take the bytes that arrived and
the current time, and hand back what to send and what happened.

The `local` feature adds the connections: encrypted ones between computers on
the same local network, and the list of worlds there. They cannot reach past
that network, and no IP address is ever shown, logged or returned.

Run its checks from this folder:

```sh
cargo test --all-features
cargo clippy --all-features --all-targets -- -D warnings
cargo fmt --check
```
