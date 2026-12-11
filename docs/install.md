# Installation

## With the install script

The install script downloads the latest stable release for your platform,
checks it against the release's `SHA256SUMS.txt`, and installs it under your
home directory. It needs no administrator rights, and running it again
replaces the installed release with the latest one.

On macOS or Linux:

```sh
curl -fsSL https://concinnity.gg/install.sh | bash
```

On Windows, in PowerShell:

```powershell
irm https://concinnity.gg/install.ps1 | iex
```

| Platform     | Installs to                     | Adds it to `PATH` in                                       |
| ------------ | ------------------------------- | ---------------------------------------------------------- |
| macOS, Linux | `~/.local/share/concinnity/bin` | `~/.zshrc`, `~/.bashrc` (`~/.bash_profile` on macOS) or fish's `config.fish` |
| Windows      | `%LOCALAPPDATA%\concinnity\bin` | The user `PATH`                                            |

To install a specific release, such as a pre-release, pass its version:

```sh
curl -fsSL https://concinnity.gg/install.sh | bash -s 0.20.1
```

```powershell
& ([scriptblock]::Create((irm https://concinnity.gg/install.ps1))) 0.20.1
```

To uninstall, delete the install directory and remove it from your `PATH`: on
macOS and Linux, delete the `# Concinnity` line and the line after it from your
shell startup file; on Windows, remove the directory from the user `PATH` in
Environment Variables.

## From a release

Every [release][releases] has a zip for each supported platform:

| Platform              | Asset                                     |
| --------------------- | ----------------------------------------- |
| macOS (Apple silicon) | `concinnity-<version>-macos-aarch64.zip`  |
| Linux (x86_64)        | `concinnity-<version>-linux-x86_64.zip`   |
| Windows (x86_64)      | `concinnity-<version>-windows-x86_64.zip` |

Unzip it and put the extracted directory on your `PATH`. The README inside the
zip lists the platform's runtime requirements. To check a download, compare its
SHA-256 against the release's `SHA256SUMS.txt`:

```sh
shasum -a 256 -c SHA256SUMS.txt --ignore-missing
```

## From crates.io

```sh
cargo install --locked concinnity
```

## From source

```sh
git clone https://github.com/concinnitygg/concinnity.git
cd concinnity
cargo install --locked --path crates/concinnity
```

## After a Cargo install

Building with Cargo needs Rust 1.100 or newer and the platform prerequisites in
[CONTRIBUTING.md](../CONTRIBUTING.md#common-prerequisites). Running an app also
needs the [shader compiler](../CONTRIBUTING.md#shader-compiler), which the
release zips include and a Cargo install does not. Vendor it once into the
per-user vendor directory:

```sh
concinnity vendor
```

`concinnity vendor --status` reports what is vendored.

[releases]: https://github.com/concinnitygg/concinnity/releases
