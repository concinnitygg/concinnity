# Concinnity

[![crates.io][crates-img]][crates-link]
[![docs.rs][docs-img]][docs-link]
[![License][license-img]][license-link]
[![deps.rs][deps-img]][deps-link]
[![Build Status][gh-img]][gh-checks]
[![codecov.io][codecov-img]][codecov-link]

An agent-friendly graphics application SDK.

## Features

#### Client SDK

- Editor with graphical, command-line, and MCP interfaces
- DirectX 12, Metal, and Vulkan rendering
- DLSS, FSR, XeSS, and MetalFX upscaling

## Installation

On macOS or Linux:

```sh
curl -fsSL https://concinnity.gg/install.sh | bash
```

On Windows, in PowerShell:

```powershell
irm https://concinnity.gg/install.ps1 | iex
```

Or download the zip for your platform from the [Releases][releases] page, unzip
it, and put the extracted directory on your `PATH`.

For all install options, see [Installation][install].

## Quick Start

```bash
concinnity new my-app
cd my-app
concinnity run
```

Where to go next:

- [Tutorials][tutorials]
- [CLI Reference][cli-reference]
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
[install]: docs/install.md
[releases]: https://github.com/concinnitygg/concinnity/releases
[cli-reference]: docs/cli.md
[tutorials]: docs/tutorials/index.md
[contributing]: CONTRIBUTING.md
