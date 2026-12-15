# concinnity

[![crates.io][crates-img]][crates-link]
[![docs.rs][docs-img]][docs-link]
[![License][license-img]][license-link]

Build real-time 3D apps and games by describing them as assets, with no code.
An asset-driven app engine made for AI agents.

```bash
cargo install --locked concinnity
cargo add concinnity
```

```rust,no_run
use concinnity::components::TextLabel;
use concinnity::{App, World};

let mut world = World::new();
world.add_component(TextLabel {
    content: "Hello, world!".to_string(),
    centered: true,
    ..Default::default()
});

App::from_world(world).run().expect("the app runs");
```

This opens a window showing "Hello, world!".

## Features

| Feature  | Default | Description                                                          |
| -------- | ------- | -------------------------------------------------------------------- |
| `std`    | ✅      | The engine, the target's render backend, and the `concinnity` player |
| `cook`   | ✅      | Build worlds into blobs in process                                   |
| `cli`    | ✅      | The `cn` dev CLI (implies `cook`)                                    |
| `vulkan` |         | Vulkan beside Metal or DirectX 12                                    |

[crates-img]: https://img.shields.io/crates/v/concinnity.svg?logo=rust
[crates-link]: https://crates.io/crates/concinnity
[docs-img]: https://img.shields.io/docsrs/concinnity?logo=docsdotrs
[docs-link]: https://docs.rs/concinnity
[license-img]: https://img.shields.io/crates/l/concinnity.svg
[license-link]: https://github.com/concinnitygg/concinnity/blob/main/LICENSE
