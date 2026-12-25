# Installation

## With the install script

The install script downloads the latest stable release for your platform,
checks it against the release's `SHA256SUMS.txt`, and installs it under your
home directory. It needs no administrator rights, and running it again
installs the latest release and switches to it.

On macOS or Linux:

```sh
curl -fsSL https://concinnity.gg/install.sh | bash
```

On Windows, in PowerShell:

```powershell
irm https://concinnity.gg/install.ps1 | iex
```

Each release goes in a folder of its own, `~/.concinnity/versions/<version>`
(`%USERPROFILE%\.concinnity\versions\<version>` on Windows). The command,
`~/.local/bin/cn`, is a link to the `cn` in that folder; on Windows,
`%USERPROFILE%\.local\bin\cn.exe` is a copy of it. When
`~/.local/bin` is not on your `PATH`, it adds it: on Windows to the user `PATH`,
and on macOS and Linux with one line in `~/.zshrc`, `~/.bashrc`
(`~/.bash_profile` on macOS) or fish's `config.fish`. To leave `PATH` alone,
pass `--no-modify-path` (`-NoModifyPath` on Windows):

```sh
curl -fsSL https://concinnity.gg/install.sh | bash -s -- --no-modify-path
```

```powershell
& ([scriptblock]::Create((irm https://concinnity.gg/install.ps1))) -NoModifyPath
```

If the `cn` in `~/.local/bin` belongs to another program, the script stops and
leaves it as it is. Move it aside and run the script again.

To install a specific release, such as a pre-release, pass its version:

```sh
curl -fsSL https://concinnity.gg/install.sh | bash -s <version>
```

```powershell
& ([scriptblock]::Create((irm https://concinnity.gg/install.ps1))) <version>
```

To uninstall, delete `cn` from `~/.local/bin` and the
`~/.concinnity` folder. If you no longer want `~/.local/bin` on your
`PATH`, delete the line ending in `# Added by the Concinnity installer` from your
shell startup file on macOS and Linux, or remove `%USERPROFILE%\.local\bin` from
the user `PATH` in Environment Variables on Windows.

`cn` keeps its own files, such as its settings and the SDKs `cn vendor`
downloads, in `~/.concinnity` too. Since a project keeps its own settings in a
`.concinnity` folder as well, `cn` does not take your home directory as a
project: run there, `cn` opens its page with no project, for you to add a
folder from.

What `cn` builds and writes for a project (its compiled data, caches, saves,
settings and crash reports) goes to a folder of that project's own in
`~/.concinnity/projects`, so the project folder holds only what you author,
plus the screenshots and exports you ask for. Earlier releases wrote these
into the project folder. While such a project still has its `cook-lock.json`,
each build or run moves its `saves` and `settings` over, unless the new folder
has its own by then; `data`, `cache`, `cook-lock.json` and the crash files are
no longer used, and `cn` says once that you can delete them. It moves and
names only what it wrote itself: a folder of one of these names that holds
your own files stays as it is. An application whose `AppConfig` set `home`
kept its saves and settings in that folder of the project instead; `cn` no
longer reads them there and does not move them, so move them yourself if you
want them.

Releases up to 0.20 kept `cn`'s own files, such as the SDKs `cn vendor`
downloads, in `~/Library/Application Support/concinnity` on macOS and
`%LOCALAPPDATA%\concinnity` on Windows. Newer releases no longer read them, so
you can delete those folders.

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

## Updating

`cn update` moves an install from the install script or a release zip to the
latest stable release, and says so when it is already the latest:

```sh
cn update
```

An install from the script gets the new release in a folder beside the current
one, and `cn` switches to it once it is complete. A `cn` that is running, such
as `cn serve`, keeps its own release until you restart it. The update keeps the
release it replaced and any still running, and removes older ones. A release
unpacked from a zip is replaced in place.

To update an install from crates.io or from source, install it again.

[releases]: https://github.com/concinnitygg/concinnity/releases
