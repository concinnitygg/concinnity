# Concinnity

Build real-time 3D apps and games by describing them as assets, with no code.
An asset-driven app engine made for AI agents.

## Contents

| Path                     | What it is                                                   |
| ------------------------ | ------------------------------------------------------------ |
| `cn`                     | The CLI: create, cook, run and export apps, and open the UI. |
| `concinnity`             | The player `cn export` ships. Keep it beside the CLI.        |
| `LICENSE`                | The Concinnity license.                                      |
| `THIRD-PARTY-NOTICES.md` | Licenses of the open-source crates the binaries include.     |

On Windows the executables end in `.exe`.

## Quick start

Put this directory on your `PATH`, then, from a folder of your own:

```sh
mkdir my-app
cd my-app
cn add Atmosphere
cn run
```

This starts an app in `app.jsonl` and opens a window on its sky.

`cn --help` lists every command.
`cn update` updates both programs to the latest release.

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
- ALSA and udev: `sudo apt install libvulkan1 libasound2 libudev1`.

### Windows (x86_64)

- A DirectX 12 GPU.
- The [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).
- Optional: `cn vendor` fetches the FSR, XeSS and DLSS upscalers, and
  `cn export` ships them with your app.

## More

- Source and documentation: https://github.com/concinnitygg/concinnity
- [CLI reference](https://concinnity.gg/docs/cli)
- [Tutorials](https://concinnity.gg/docs/tutorials/)
