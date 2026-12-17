# Concinnity

[![crates.io][crates-img]][crates-link]
[![docs.rs][docs-img]][docs-link]
[![License][license-img]][license-link]
[![deps.rs][deps-img]][deps-link]
[![Build Status][gh-img]][gh-checks]
[![codecov.io][codecov-img]][codecov-link]

Build real-time 3D apps and games by describing them as assets, with no code.
An asset-driven app engine made for AI agents.

## Features

### Client engine

- Command-line and MCP interfaces
- DirectX 12, Metal, and Vulkan rendering
- DLSS, FSR, XeSS, and MetalFX upscaling

## Quick start

Install the `cn` command on macOS or Linux:

```sh
curl -fsSL https://concinnity.gg/install.sh | bash
```

Or on Windows, in PowerShell:

```powershell
irm https://concinnity.gg/install.ps1 | iex
```

Then run `cn` to start the server and open the web app in your browser.

Where to go next:

- [Tutorials][tutorials]
- [CLI reference][cli-reference]
- [Contributing][contributing]

[crates-img]: https://img.shields.io/crates/v/concinnity.svg?logo=rust
[crates-link]: https://crates.io/crates/concinnity
[docs-img]: https://img.shields.io/docsrs/concinnity?logo=docsdotrs
[docs-link]: https://docs.rs/concinnity
[gh-img]: https://img.shields.io/github/actions/workflow/status/concinnitygg/concinnity/ci.yml?branch=main
[gh-checks]: https://github.com/concinnitygg/concinnity/actions/workflows/ci.yml?query=branch%3Amain
[deps-img]: https://img.shields.io/deps-rs/concinnity/latest
[deps-link]: https://deps.rs/crate/concinnity
[codecov-img]: https://img.shields.io/codecov/c/github/concinnitygg/concinnity?logo=codecov
[codecov-link]: https://codecov.io/gh/concinnitygg/concinnity
[license-img]: https://img.shields.io/crates/l/concinnity.svg
[license-link]: https://github.com/concinnitygg/concinnity/blob/main/LICENSE
[cli-reference]: docs/user/cli.md
[tutorials]: docs/user/tutorials/index.md
[contributing]: CONTRIBUTING.md
