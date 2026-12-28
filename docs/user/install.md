# Installation

## Requirements

- **macOS**: Apple silicon, Xcode, and its Metal toolchain:
  `xcodebuild -downloadComponent MetalToolchain`
- **Linux**: x86_64, glibc 2.35 or newer, a Vulkan driver, and a few libraries:
  `sudo apt install libvulkan1 libasound2 libudev1`
- **Windows**: x86_64, a DirectX 12 GPU, and the
  [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)

## Installing

On macOS or Linux:

```sh
curl -fsSL https://concinnity.gg/install.sh | bash
```

On Windows, in PowerShell:

```powershell
irm https://concinnity.gg/install.ps1 | iex
```

Then run `cn` to start the server and open the web app in your browser.

## Updating

```sh
cn update
```

If `cn` is running, restart it to use the new version.

## Uninstalling

Stop `cn` first. These commands delete it along with its settings, its
downloads, your prompt history (so Undo no longer works) and the saves of apps
you played with it. Your project folders are not touched.

On macOS or Linux:

```sh
rm -f ~/.local/bin/cn
rm -rf ~/.concinnity
```

On Windows, in PowerShell:

```powershell
Remove-Item -Force "$HOME\.local\bin\cn.exe"
Remove-Item -Recurse -Force "$HOME\.concinnity"
```

## Building from source

With [Rust](https://rustup.rs) installed:

```sh
cargo install --locked concinnity
```

Run it again to update, and `cargo uninstall concinnity` to remove it.
