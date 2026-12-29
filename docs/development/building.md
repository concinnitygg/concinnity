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

The web UI builds into `crates/concinnity-api/ui/dist`, which that crate embeds;
a build without it serves a placeholder page.
`pnpm --filter ./apps/web run build` builds it in. To work on it with hot
reload, run `pnpm --filter ./apps/web run dev` and `cn serve --dev`, then open
the address the server prints.

## Capturing and comparing

These commands help check a change to rendering or performance. They need a
GPU, a display and the [vendored tools](#setup), and no check runs them.

```sh
cargo xtask capture                          # save a frame, check the log
cargo xtask diff before.png after.png        # score two images, or two folders
cargo xtask noise                            # check that a still scene holds still
cargo xtask ab                               # compare with origin/main
cargo xtask ab --base HEAD app.jsonl         # compare with the last commit
```

`capture`, `noise` and `ab` build `cn` and run a `.jsonl` file under
`cn bench`: the planet example when none is named, or for `noise` a still room.
`--at` picks the moment of the run the frame is saved at, and flags after `--`
go to `cn bench`, such as `-- --graphics-api vulkan`. Runs go through
`cn bench --state-dir`, so your own settings and saves neither affect them nor
change. Their windows open in the background (`cn bench --background`);
`--foreground` opens them in front, which a `--base` from before `cn` took that
flag needs.

A run that saves a frame steps its clock at a fixed 60 a second, so each run
draws the same moment. A few pixels can still differ from one run to the next.

- `capture` turns the graphics API's validation layer on, and fails when the
  log shows an error, a panic or a validation message. It writes to
  `target/xtask/capture/`, or to `--out`.
- `diff` prints the root mean square difference (0 to 1), the share of pixels
  that differ by more than 2 levels of 255, and the largest difference. It
  ignores transparency.
- `noise` saves frames in a row and prints how much of the picture drifts over
  them: the share of its 8x8 pixel blocks whose brightness varies by more than
  2 levels of 255. It fails when that is more than `--max` percent (4). It
  draws on the high graphics quality; `-- --graphics-quality ultra` draws on
  another. Anything that moves counts, so give it a file with nothing in view
  that does. The frames and `drift.png`, which shows where the drift is, go to
  `target/xtask/noise/`, or to `--out`. A small flickering object, or a change
  slower than a few levels a second, can pass, so read the "levels at most"
  figure and `drift.png` as well. The share grows with `--frames`, and `--max`
  is set for 24. Compare runs of one machine only: a block covers less of a
  larger frame.
- `ab` runs this checkout, uncommitted changes included, and the ref in turn,
  each once for a frame and once for the times, `--repeats` times over (3). It
  prints how far apart the frames are beside how far apart runs of one side
  are, and the median times with the change and the spread of one side's runs,
  both as a share of the ref's time. A difference no larger than the one
  between runs of the same side means nothing; give more repeats to see a
  small one. A ref whose `cn bench` has no `--state-dir` and `--report` is too
  old to compare with, and is refused. So is one that pins other third-party
  tools and does not have the app, since `cn` takes its tools from where the
  app is.

`ab` checks the ref out under `target/xtask/ab/base/` and never touches your
branch, index or files. The build there is kept, so the next comparison with
the same commit starts at once and one with another commit builds only what
differs. It is as large as any debug build; delete the folder, or run
`cargo clean`, to clear it.

## The xtask crate

`cargo xtask` builds in seconds because its binary links no engine crate. Keep
it so: a task that needs the engine runs `cn` as a program and reads the files
it writes. The one exception is the `docs` binary, which `cargo xtask docs`
builds behind a feature.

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
and `web` when anything under `apps/` or `assets/`, `package.json`,
`pnpm-lock.yaml` or `pnpm-workspace.yaml` changed, both compared with the merge
base of `origin/main` (`--base` picks another).
`--all` runs every step whatever changed, `--skip <step>` leaves one out, and
naming steps (`cargo xtask ci clippy test`) runs just those.

CI runs the same checks, though not all through this command. Its build job,
on macOS, Linux and Windows, runs `cargo xtask ci clippy`, `build` and
`doctest`, then `test` on macOS and Windows and `docs` on Linux, so one of
those that fails there can be rerun alone here. The `build` step, every target
and feature, is CI's own: the lane leaves it to clippy and the tests.
Formatting, `links`, `cargo deny` and the web apps run in their own jobs on
Linux. The Linux tests run once, in the coverage job, which runs the suites
with them, and the vendored binaries come from a cached action.

On Windows the build job builds and tests the workspace crates at opt-level 0,
through a Cargo config file it writes, while their dependencies stay at the
dev profile's level. To reproduce a failure that shows up only there, set
`CARGO_PROFILE_DEV_OPT_LEVEL=0`, which builds the dependencies unoptimized as
well.

A change that touches only hand-written Markdown (the pages under `docs/`
outside the generated ones, the root `.md` files, or the skills under
`.agents/skills/`) needs only `cargo xtask ci links`.

CI skips its Rust jobs, the build job and the coverage jobs, for a change
whose files are all under `apps/`, `docs/development/`, `docs/internals/`,
`.agents/` or `.claude/`, or are a root `.md` file or one of the root pnpm
files. No Rust build, test or generated page reads those. A pull request is
judged by its own files, and a push to `main` by every file changed since the
last push whose CI run passed, so `main` is never green over an untested Rust
change.

See [Testing](testing.md) for the test lanes and what a test must be.
