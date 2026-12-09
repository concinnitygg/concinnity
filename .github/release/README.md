# Concinnity

An agent-friendly graphics application SDK.

## Contents

| Path                     | What it is                                                                                |
| ------------------------ | ----------------------------------------------------------------------------------------- |
| `concinnity`             | The command-line tool: create, cook, run, serve and export apps.                          |
| `concinnity-player`      | The player `concinnity export` ships with an app. Keep it beside the CLI.                 |
| `dxc/`                   | Microsoft's DirectX Shader Compiler, which compiles every shader, with its license files. |
| `LICENSE`                | The Concinnity license.                                                                   |
| `THIRD-PARTY-NOTICES.md` | The licenses of the open-source crates the binaries include.                              |

On Windows the executables end in `.exe`.

## Quick start

Put this directory on your `PATH`, or run the CLI from it, then:

```sh
concinnity new my-app
cd my-app
concinnity run
```

`concinnity --help` lists every command.

## Requirements

### macOS (Apple silicon)

- The Metal toolchain, to compile shaders:
  `xcodebuild -downloadComponent MetalToolchain`.
- These binaries are not notarized yet. If macOS refuses to open them after a
  browser download, clear the quarantine flag once:
  `xattr -dr com.apple.quarantine concinnity-0.*-macos-aarch64`.

### Linux (x86_64)

- glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and later).
- A Vulkan driver, and an X11 or Wayland desktop.
- ALSA and udev, which most desktops already have. On Debian or Ubuntu:
  `sudo apt install libvulkan1 libasound2 libudev1`.

### Windows (x86_64)

- A DirectX 12 GPU.
- The [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)
  (2015-2022, x64), which most Windows machines already have.
- Optional upscalers (FSR, XeSS, DLSS) and the D3D12 Agility SDK are not
  included. `concinnity vendor` fetches them into a per-user directory, and
  `concinnity export` ships them with your app.

## More

- Source and documentation: https://github.com/concinnitygg/concinnity
- [CLI reference](https://github.com/concinnitygg/concinnity/blob/main/docs/cli.md)
- [Tutorials](https://github.com/concinnitygg/concinnity/blob/main/docs/tutorials/index.md)
