# AGENTS.md

This repository is the Concinnity engine itself. Work here changes the engine,
its build pipeline, or its tools. Building an application with the engine is a
different job, covered by `cn docs` and the skill `cn install-skill` adds to an
app project.

## What Concinnity is

An asset-driven engine for real-time 3D applications. An application is a list
of assets in `.jsonl` files: no scripting language and no application code.
The cook compiles those files and their source files into binary blobs, and the
runtime loads the blobs, builds the systems their content implies, and runs
them in a fixed-timestep loop while a Metal, DirectX 12, Vulkan or WebGPU
backend draws each frame.

The engine is young, but it is built to grow into large, demanding
productions. Prefer designs that would still hold up at that scale.

## Docs

- [docs/development/](docs/development/README.md): how to build, test and
  write code here. Read [Guidelines](docs/development/guidelines.md) before
  writing code.
- [docs/internals/](docs/internals/README.md): how the engine is built, how to
  extend each part, and the technical specification. The index says which page
  to read for which change.
- [docs/user/](docs/user/index.md): the user docs, published on the site as a
  whole. `cli.md`, `api.md` and `assets/` in it are generated; never edit them
  by hand.

## Layout

- `crates/`: the Rust workspace. [Crates](docs/internals/crates.md) says what
  each one owns.
- `apps/web`: the UI `cn serve` embeds. `apps/marketing`: the public site.

## Commands

Run from the repository root. [Building](docs/development/building.md) has the
rest.

```sh
cargo run -- vendor                     # once per checkout
cargo nextest run --workspace           # tests
cargo test --doc --workspace            # doctests
cargo clippy --all-features --all-targets --workspace
cargo xtask docs                        # after a schema, CLI or API change
cargo xtask ci                          # every check CI runs, before a PR
cargo run -- mcp                        # drive a running world over MCP
```

## Always

These apply to every change. Each links to the full rule.

- Builds, passes tests, and lints with no warnings.
  ([Rust](docs/development/guidelines.md#rust))
- No allocation on the per-frame path.
  ([Runtime code](docs/development/guidelines.md#runtime-code))
- Every loop and recursion on the tick path has a bound that asset data cannot
  lift. ([Runtime code](docs/development/guidelines.md#runtime-code))
- Invariants are `const` asserts or `debug_assert!`, not `assert!`.
  ([Runtime code](docs/development/guidelines.md#runtime-code))
- No panics in runtime code; ask before adding one.
  ([Runtime code](docs/development/guidelines.md#runtime-code))
- No new environment variables without approval.
  ([Runtime code](docs/development/guidelines.md#runtime-code))
- A `// SAFETY:` comment on every `unsafe` block.
  ([Rust](docs/development/guidelines.md#rust))
- Tests are hermetic and add coverage nothing else gives.
  ([Testing](docs/development/testing.md))
- en-US spelling and ASCII text in code, comments and docs.
  ([Text](docs/development/guidelines.md#text))
- Fit features into the architecture; propose a refactor rather than bolt one
  on. ([Design](docs/development/guidelines.md#design))
- Regenerate the reference docs, and update any internals or development page
  the change makes wrong. ([Docs](docs/development/guidelines.md#docs))
