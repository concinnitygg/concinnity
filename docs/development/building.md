# Building

Building, running and checking the workspace. Run every command from the
repository root.

## Setup

The workspace needs Rust 1.100 or newer. Running an app also needs a few
third-party binaries, chiefly the `dxc` shader compiler. Fetch the pinned
versions once per checkout:

```sh
cargo run -- vendor
cargo run -- vendor --status
```

`cargo run` builds and runs `cn`, the default binary of the default member.

## Backends

Each platform compiles its native backend: Metal on macOS, DirectX 12 on
Windows, Vulkan on Linux. `--features vulkan` adds Vulkan beside the native one
on macOS and Windows, and `--graphics-api vulkan` selects it at launch. Vulkan
on macOS runs over MoltenVK and is for testing only.

## Day to day

```sh
cargo build                                            # debug build of cn
cargo run -- run -f path/to/app.jsonl                  # run a world with hot reload
cargo run -- mcp                                       # serve the API over MCP
cargo fmt --all
cargo clippy --all-features --all-targets --workspace
```

Use debug builds: they build much faster. Build `--release` only when a
measurement needs it.

`cn mcp` lets an agent open a world, inspect and edit it, drive the camera and
take screenshots. The [API reference](../user/api.md) lists the tools.

## Generated docs

`docs/user/cli.md`, `docs/user/api.md` and `docs/user/assets/` are generated
from the build and carry an auto-generated marker; never edit them by hand.
After changing an asset's rustdoc or fields, a `cn` command's help, or an API
verb, regenerate them:

```sh
cargo xtask docs
```

CI fails on a stale page (`cargo xtask docs --check`). `cn docs` prints the same
pages for the installed version.

## Web apps

`apps/web` (the UI `cn serve` embeds) and `apps/marketing` (the public site)
are npm workspaces sharing the root lockfile:

```sh
npm ci
npm run check
```

## Dependencies

After adding or upgrading a crate dependency, run `cargo deny check` to lint
licenses and advisories against `deny.toml`.

## Before a change is done

The Rust checks CI runs. CI also builds every target, runs `cargo deny`, and
checks the web apps.

```sh
cargo fmt --all --check
cargo clippy --locked --all-features --all-targets --workspace
cargo nextest run --locked --all-features --all-targets --workspace
cargo nextest run --locked --all-features --workspace --profile suites
cargo test --locked --all-features --doc --workspace
cargo xtask docs --check
```

A change that touches only hand-written Markdown (the pages under `docs/`
outside the generated ones, or the root `.md` files) needs none of these.
Check that its links and anchors resolve instead.

See [Testing](testing.md) for the test lanes and what a test must be.
