# Security Policy

## Reporting a vulnerability

Please report security issues privately, not in a public issue, pull request
or discussion.

Report one through GitHub's
[private vulnerability reporting](https://github.com/concinnitygg/concinnity/security/advisories/new):
open the repository's **Security** tab and choose **Report a vulnerability**.
Only the maintainers can see the report.

Include what you can of:

- the affected version (`cn --version`) and platform,
- what an attacker could do, and what they need first,
- the steps or files that reproduce it.

Please don't post it in a public issue. A private report gives us time to fix
the problem before anyone can take advantage of it.

## What to expect

We aim to acknowledge a report within 7 days, and to keep you updated until it
is resolved. Once a fix is released, we publish a GitHub security advisory and
credit you, unless you would rather not be named. Please give us a chance to
release a fix before you disclose the issue publicly.

## Supported versions

Concinnity is before 1.0, and only the latest stable release gets security
fixes. Fixes ship as a new release, so update with `cn update` or the install
script.

## In scope

- The `cn` CLI, the engine and the player, in this repository.
- The release archives and the install scripts, `install.sh` and
  `install.ps1`.
- The local servers `cn` starts, which listen only on your own machine.
- The concinnity.gg site.

Issues in a third-party dependency belong with that project, but tell us too if
Concinnity is affected.

## How releases are verified

Releases are built from a version tag by the
[Release workflow](.github/workflows/release.yml) on GitHub Actions and
published on the
[Releases page](https://github.com/concinnitygg/concinnity/releases). Each
release lists the sha256 of every archive in `SHA256SUMS.txt`.

- **Install scripts.** `install.sh` and `install.ps1` download the archive and
  `SHA256SUMS.txt` from the release on GitHub over HTTPS, and refuse to install
  an archive whose checksum does not match.
- **`cn update`.** Checks the new archive against the release's
  `SHA256SUMS.txt` the same way before it replaces anything.
- **`cn vendor`.** Each tool and SDK it downloads is pinned in the engine's
  source to an exact release and sha256, and an archive that does not match is
  refused.
- **Demo.** `cn` downloads the demo project at a commit pinned in its source.
- **crates.io.** The crates are published from the same workflow, with
  crates.io trusted publishing rather than a stored token.

To check a release archive by hand, download it beside the release's
`SHA256SUMS.txt` and run `sha256sum -c SHA256SUMS.txt --ignore-missing` on
Linux, or `shasum -a 256 -c SHA256SUMS.txt --ignore-missing` on macOS. On
Windows, compare the hash `Get-FileHash <archive>` prints with the archive's
line in `SHA256SUMS.txt`; it prints uppercase, and case does not matter.

The checksums come from the same GitHub release as the archives, so they catch
a corrupted or altered download, not a compromised release. The binaries are
not code-signed yet: macOS builds are not notarized, and Windows builds have no
Authenticode signature.
