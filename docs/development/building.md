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

CI fails on a stale page (`cargo xtask ci docs`). `cn docs` prints the same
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
licenses and advisories against `deny.toml`. `cargo xtask ci` does when
`Cargo.lock` gains, drops or moves a third-party crate.

## Versions

Every published crate shares the workspace version, and the root manifest pins
each one to it exactly (`version = "=X.Y.Z"`). Move them all at once:

```sh
cargo xtask bump X.Y.Z
```

It sets the workspace version and the pins and refreshes `Cargo.lock` for the
workspace crates alone. If anything else in `Cargo.lock` would move, it fails
and leaves both files as they were. A test fails when a pin drifts from the
workspace version.

## Before a change is done

Run the checks CI runs:

```sh
cargo xtask ci
```

It runs these steps in order, prints each command, stops at the first failure
and ends with a summary:

| Step      | Runs                                                       |
| --------- | ---------------------------------------------------------- |
| `fmt`     | `cargo fmt --all --check`                                  |
| `deny`    | `cargo deny check`, when needed (below)                    |
| `clippy`  | `cargo clippy` over every target and feature               |
| `vendor`  | `cn vendor`, a quick no-op once the binaries are staged    |
| `test`    | `cargo nextest run`, suites excluded                       |
| `suites`  | `cargo nextest run --profile suites`                       |
| `doctest` | `cargo test --doc`                                         |
| `docs`    | `cargo xtask docs --check`                                 |
| `web`     | `npm ci` then `npm run check`, when needed (below)         |

`deny` runs when a third-party crate in `Cargo.lock` or `deny.toml` changed,
and `web` when anything under `apps/`, `package.json` or `package-lock.json`
changed, both compared with the merge base of `origin/main` (`--base` picks
another).
`--all` runs every step whatever changed, `--skip <step>` leaves one out, and
naming steps (`cargo xtask ci clippy test`) runs just those.

CI runs the same checks, though not all through this command. Its build job,
on macOS, Linux and Windows, runs `cargo xtask ci clippy`, `build`, `doctest`
and `test`, and `docs` on Linux, so one of those that fails there can be rerun
alone here. The `build` step, every target and feature, is CI's own: the lane
leaves it to clippy and the tests. Formatting, `cargo deny` and the web apps
run in their own jobs on Linux, the suites run on Linux only, under coverage,
and the vendored binaries come from a cached action.

A change that touches only hand-written Markdown (the pages under `docs/`
outside the generated ones, the root `.md` files, or the skills under
`.agents/skills/`) needs none of these.
Check that its links and anchors resolve instead.

See [Testing](testing.md) for the test lanes and what a test must be.
