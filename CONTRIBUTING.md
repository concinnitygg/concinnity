# Contributing

This project is in early development and doesn't have many established
workflows or guidelines yet. For now, this guide mainly covers building and
testing.

See the [technical specification](docs/internals/spec.md) for design, and
[internals](docs/internals/README.md) for how the code is organized.

## Rendering backends

| Platform | Backend    | Notes                               |
| -------- | ---------- | ----------------------------------- |
| macOS    | Metal      | `--features vulkan` adds Vulkan.    |
| Windows  | DirectX 12 | `--features vulkan` adds Vulkan.    |
| Linux    | Vulkan     | Only backend available.             |
| iOS      | none       | No window layer yet; runs headless. |
| Android  | none       | No window layer yet; runs headless. |

A build with two backends uses the native one unless run with
`--graphics-api vulkan`.

## Common prerequisites

Install [Rust](https://rustup.rs) 1.100 or newer.

Running an app from a checkout needs a few third-party binaries: the
[shader compiler](#shader-compiler), on Linux the Vulkan validation layer, and
on Windows the optional [runtime SDKs](#optional-runtime-sdks). Vendor them
once per checkout:

```sh
cargo run -- vendor
cargo run -- vendor --status
```

### Shader compiler

Engine shaders are HLSL, compiled at run time by
[`dxc`](https://github.com/microsoft/DirectXShaderCompiler) to DXIL and SPIR-V,
then on macOS through spirv-cross and the [Metal toolchain](#macos-metal), and
for WebGPU through Tint. `cn vendor dxc` fetches the pinned release
(on macOS, one built by [concinnitygg/deps](https://github.com/concinnitygg/deps)).
`cn vendor tint` fetches Tint, which the same repository builds from a
pinned Dawn commit. Without vendoring, put a
[DXC release](https://github.com/microsoft/DirectXShaderCompiler/releases) on
`PATH`. `cn cook` also needs `dxc` for assets that declare a `Shader` or
an `SdfVolume`.

### Environment variables

| Variable            | Locates                                                                     |
| ------------------- | --------------------------------------------------------------------------- |
| `VULKAN_SDK`        | The Vulkan SDK, whose `bin/dxc` is the last `dxc` candidate                 |
| `VK_ADD_LAYER_PATH` | Extra Vulkan layer directories, extended with the vendored validation layer |

## macOS (Metal)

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

## macOS (Vulkan)

Vulkan on macOS runs over MoltenVK and is a testing backend, not a shipping
one. In addition to the Metal prerequisites, install the
[Vulkan SDK](https://vulkan.lunarg.com/sdk/home) system-wide and check it with
`vulkaninfo --summary`. Build with `--features vulkan`.

Known gaps against Metal: directional lights render fully shadowed,
`GraphicsConfig.shadows.map_size = 0` corrupts geometry, worlds with more than
one texture exceed MoltenVK's sampler limit, and ray-traced reflections are
unavailable.

## Windows (DirectX 12)

Install the **Microsoft C++ build tools** and a **Windows SDK**, through Visual
Studio 2022 or the standalone
[Build Tools](https://visualstudio.microsoft.com/downloads/), with the
**Desktop development with C++** workload.

The repository has a symlink at `.claude/skills`. Before cloning, turn on
Developer Mode and run `git config --global core.symlinks true`, or Claude Code
will not find the dev skills. Codex reads `.agents/skills/` directly and is
unaffected.

### Optional: runtime SDKs

The upscalers (FSR, XeSS, DLSS through Streamline) and the D3D12 Agility SDK,
which FSR on DirectX needs, are loaded at run time and are not needed to build. `cn vendor` stages
them into `vendor/runtime-windows-x86_64/`; Streamline's license terms must be
accepted, or passed with `--accept-licenses`. After updating an SDK, delete any
stale DLLs left in `target/<profile>/`, since those load first.

## Windows (Vulkan)

In addition to the DirectX prerequisites, install the
[Vulkan SDK](https://vulkan.lunarg.com/sdk/home). Build with
`--features vulkan`.

## Linux (Vulkan)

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

## Before opening a pull request

Run the checks CI runs, from the repository root:

```sh
cargo xtask ci
```

It checks formatting, lints, runs the tests, suites and doctests, and checks
the reference docs. It also runs `cargo deny` when a third-party crate changed,
and checks both web apps (which needs Node) when anything under `apps/` or the
root `package.json` or `package-lock.json` changed.
[Building](docs/development/building.md#before-a-change-is-done) lists every
step and where CI runs it: clippy, vendoring, the tests and doctests on macOS,
Linux and Windows, the rest on Linux only.

The root `package.json` makes `apps/*` npm workspaces that share one lockfile,
so one install at the root covers both apps.

## Commit messages

Every commit subject and pull request title uses
[Conventional Commits](https://www.conventionalcommits.org/):
`<type>(<scope>): <summary>`.

- **Type**: one of `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`,
  `ci`, `chore`. It matches the branch, which is named `<type>/<topic>`.
- **Scope**: optional. The crate or app touched, without the `concinnity-`
  prefix (`cli`, `engine`, `device`, `cook`, `web`, `marketing`), or a platform
  or backend when the change is confined to one (`macos`, `vulkan`). Leave it
  out when the change spans several areas.
- **Summary**: lowercase, imperative, no trailing period, and about 72
  characters for the whole subject at most.

For example `feat(marketing): add a privacy policy page` or
`fix(cli): harden cn update against interrupted swaps`.

A body, if any, follows a blank line and may use bullet points.

## Web UI

The browser UI that `cn` serves is a React app in `apps/web`. Its build
lands in `crates/concinnity-cli/ui/dist`, which the CLI embeds; a build without
it serves a placeholder page. To build it in:

```sh
npm ci
npm run build -w apps/web
```

To work on it with hot reload, run `npm run dev -w apps/web` and
`cn serve --dev`, then open the address the server prints.

## Reference docs

The asset, command line and API pages under `docs/user/` are generated from the
rustdoc and tables compiled into the engine. After changing any of them,
regenerate the pages:

```sh
cargo xtask docs
```

## Testing

Tests run under [nextest](https://nexte.st); a plain `cargo test` fails tests
that claim process-global state. The suites run separately:

```sh
cargo nextest run --workspace
cargo nextest run --workspace --profile suites
cargo test --doc --workspace
```

The capture, diff and snapshot tools live in the
[tools](https://github.com/concinnitygg/tools) repository. Clone it into
`tools/`, which git ignores:

```sh
git clone https://github.com/concinnitygg/tools.git tools
python3 tools/cn.py --help
```
