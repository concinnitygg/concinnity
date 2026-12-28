<p align="center">
  <img src="assets/logo.svg" alt="" width="128" />
</p>

<h1 align="center">Concinnity</h1>

<div align="center">

A 3D engine where AI agents build what you describe.

[![crates.io][crates-img]][crates-link]
[![docs.rs][docs-img]][docs-link]

</div>

> [!WARNING]
> Concinnity is in early development and will change a lot, with no backward compatibility before 1.0.

## Features

- **Your own agents.** Use the Claude Code or Codex account you already have.
- **All in your browser.** Create, play, change and undo from one page.
- **A full 3D engine.** Realistic graphics, physics, animation and sound are built in.
- **Yours to share.** Export a standalone app for macOS, Windows or Linux.
- **Open source.** MIT licensed.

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

## Documentation

The [user documentation][docs] covers installing `cn`, tutorials, settings and every asset and command.

## Contributing

Bug reports, ideas, docs fixes and code are all welcome. See [Contributing][contributing] to get started.

## License

Concinnity is released under the [MIT license][license].

## Trademark

The MIT license covers the code, not the Concinnity name and logo, which Concinnity Labs LLC claims as its trademarks.

If you publish a fork, a modified version or a hosted service based on Concinnity, give it its own name and logo and say that it isn't affiliated with the project.

[crates-img]: https://img.shields.io/crates/v/concinnity.svg?logo=rust&labelColor=30363d&color=145840
[crates-link]: https://crates.io/crates/concinnity
[docs-img]: https://img.shields.io/docsrs/concinnity?logo=docsdotrs&labelColor=30363d&color=145840
[docs-link]: https://docs.rs/concinnity
[docs]: docs/user/index.md
[contributing]: CONTRIBUTING.md
[license]: LICENSE
