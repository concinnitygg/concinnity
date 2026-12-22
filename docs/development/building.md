# Building

Building, running and checking the workspace. Run every command from the
repository root.

## Setup

The workspace needs Rust 1.100 or newer and the
[platform prerequisites](#platform-prerequisites) below. Running an app also
needs a few third-party binaries, chiefly the `dxc` shader compiler. Fetch the
pinned versions once per checkout:

```sh
cargo run -- vendor
cargo run -- vendor --status
```

`cargo run` builds and runs `cn`, the default binary of the default member.

### Shader compiler

Engine shaders are HLSL, compiled at run time by
[`dxc`](https://github.com/microsoft/DirectXShaderCompiler) to DXIL and SPIR-V,
then on macOS through spirv-cross and the Metal toolchain, and for WebGPU
through Tint. `cn vendor dxc` fetches the pinned release (on macOS, one built
by [concinnitygg/deps](https://github.com/concinnitygg/deps)). `cn vendor tint`
fetches Tint, which the same repository builds from a pinned Dawn commit.
Without vendoring, put a
[DXC release](https://github.com/microsoft/DirectXShaderCompiler/releases) on
`PATH`. `cn cook` also needs `dxc` for assets that declare a `Shader` or an
`SdfVolume`.

Two environment variables affect where tools are found:

| Variable            | Locates                                                                     |
| ------------------- | --------------------------------------------------------------------------- |
| `VULKAN_SDK`        | The Vulkan SDK, whose `bin/dxc` is the last `dxc` candidate                 |
| `VK_ADD_LAYER_PATH` | Extra Vulkan layer directories, extended with the vendored validation layer |

## Platform prerequisites

### macOS

1. Install **Xcode** (the Command Line Tools alone are not enough):

   ```sh
   sudo xcode-select -s /Applications/Xcode.app
   sudo xcodebuild -license accept
   ```

2. Install the **Metal toolchain**, needed to run or export:

   ```sh
   xcodebuild -downloadComponent MetalToolchain
   ```

3. Fetch `dxc` with `cn vendor dxc`.

For the Vulkan backend, also install the
[Vulkan SDK](https://vulkan.lunarg.com/sdk/home) system-wide and check it with
`vulkaninfo --summary`.

### Windows

Install the **Microsoft C++ build tools** and a **Windows SDK**, through Visual
Studio 2022 or the standalone
[Build Tools](https://visualstudio.microsoft.com/downloads/), with the
**Desktop development with C++** workload. For the Vulkan backend, also install
the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home).

The repository has a symlink at `.claude/skills`. Before cloning, turn on
Developer Mode and run `git config --global core.symlinks true`, or Claude Code
will not find the dev skills. Codex reads `.agents/skills/` directly and is
unaffected.

The upscalers (FSR, XeSS, DLSS through Streamline) and the D3D12 Agility SDK,
which FSR on DirectX needs, are loaded at run time and are optional. `cn vendor`
stages them into `vendor/runtime-windows-x86_64/`; Streamline's license terms
must be accepted, or passed with `--accept-licenses`. After updating an SDK,
delete any stale DLLs left in `target/<profile>/`, since those load first.

### Linux

Package names are for Debian and Ubuntu:

```sh
sudo apt install \
  build-essential cmake pkg-config git python3 \
  libasound2-dev \
  libglfw3 libglfw3-dev \
  libwayland-dev libwayland-bin wayland-protocols \
  libx11-dev libxkbcommon-dev libxrandr-dev libxinerama-dev \
  libxcursor-dev libxi-dev libudev-dev libdbus-1-dev \
  libvulkan1 vulkan-tools mesa-vulkan-drivers
```

Then vendor `dxc` and the validation layer a debug build needs:

```sh
cn vendor dxc vulkan-validation
```

## Backends

| Platform | Backend    | Notes                               |
| -------- | ---------- | ----------------------------------- |
| macOS    | Metal      | `--features vulkan` adds Vulkan.    |
| Windows  | DirectX 12 | `--features vulkan` adds Vulkan.    |
| Linux    | Vulkan     | Only backend available.             |
| iOS      | none       | No window layer yet; runs headless. |
| Android  | none       | No window layer yet; runs headless. |

A build with two backends uses the native one unless run with
`--graphics-api vulkan`.

Vulkan on macOS runs over MoltenVK and is for testing only. Its known gaps
against Metal: directional lights render fully shadowed,
`GraphicsConfig.shadows.map_size = 0` corrupts geometry, worlds with more than
one texture exceed MoltenVK's sampler limit, and ray-traced reflections are
unavailable.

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
form a [pnpm](https://pnpm.io/installation) workspace sharing the root
lockfile. Install the pnpm version `package.json` names in `packageManager`,
then:

```sh
pnpm install
pnpm run check
```

A dependency both apps use has its version in the `catalog` in
`pnpm-workspace.yaml`, and each app lists it as `catalog:`. One that only one
app uses has its version in that app's `package.json`.

The web UI builds into `crates/concinnity-cli/ui/dist`, which the CLI embeds;
a build without it serves a placeholder page.
`pnpm --filter ./apps/web run build` builds it in. To work on it with hot
reload, run `pnpm --filter ./apps/web run dev` and `cn serve --dev`, then open
the address the server prints.

## Tools repository

The capture, diff and snapshot tools live in the
[tools](https://github.com/concinnitygg/tools) repository. Clone it into
`tools/`, which git ignores:

```sh
git clone https://github.com/concinnitygg/tools.git tools
python3 tools/cn.py --help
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

| Step      | Runs                                                                        |
| --------- | --------------------------------------------------------------------------- |
| `fmt`     | `cargo fmt --all --check`                                                   |
| `links`   | A check that relative links and anchors in the Markdown files resolve       |
| `deny`    | `cargo deny check`, when needed (below)                                     |
| `clippy`  | `cargo clippy` over every target and feature, where a warning fails it      |
| `vendor`  | `cn vendor`, a quick no-op once the binaries are staged                     |
| `test`    | `cargo nextest run`, suites excluded                                        |
| `suites`  | `cargo nextest run --profile suites`                                        |
| `doctest` | `cargo test --doc`                                                          |
| `docs`    | `cargo xtask docs --check`                                                  |
| `web`     | `pnpm install --frozen-lockfile` then `pnpm run check`, when needed (below) |

`deny` runs when a third-party crate in `Cargo.lock` or `deny.toml` changed,
and `web` when anything under `apps/`, `package.json`, `pnpm-lock.yaml` or
`pnpm-workspace.yaml` changed, both compared with the merge base of
`origin/main` (`--base` picks another).
`--all` runs every step whatever changed, `--skip <step>` leaves one out, and
naming steps (`cargo xtask ci clippy test`) runs just those.

CI runs the same checks, though not all through this command. Its build job,
on macOS, Linux and Windows, runs `cargo xtask ci clippy`, `build`, `doctest`
and `test`, and `docs` on Linux, so one of those that fails there can be rerun
alone here. The `build` step, every target and feature, is CI's own: the lane
leaves it to clippy and the tests. Formatting, `links`, `cargo deny` and the
web apps run in their own jobs on Linux, the suites run on Linux only, under
coverage, and the vendored binaries come from a cached action.

A change that touches only hand-written Markdown (the pages under `docs/`
outside the generated ones, the root `.md` files, or the skills under
`.agents/skills/`) needs only `cargo xtask ci links`.

See [Testing](testing.md) for the test lanes and what a test must be.
