#!/usr/bin/env bash
# Install the latest stable Concinnity release for macOS or Linux:
#
#   curl -fsSL https://concinnity.gg/install.sh | bash
#
# or a specific release, such as a pre-release:
#
#   curl -fsSL https://concinnity.gg/install.sh | bash -s 0.20.0
#
# It installs to ~/.local/share/concinnity/bin and adds that to PATH in the
# shell's startup file.
#
# Everything runs inside main(), called on the last line, so a partial
# download never runs half a script.

set -euo pipefail

REPO="concinnitygg/concinnity"

say() { printf '%s\n' "$*"; }
err() { printf 'error: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" > /dev/null 2>&1 || err "$1 is required but was not found${2:+; $2}"; }

# The `<os>-<arch>` half of a release asset name, matching package.py's slugs.
host_slug() {
  local os arch
  os=$(uname -s)
  arch=$(uname -m)
  case "$os" in
    Darwin)
      # A shell running under Rosetta reports x86_64 on Apple silicon.
      if [ "$arch" = x86_64 ] && [ "$(sysctl -n sysctl.proc_translated 2> /dev/null)" = 1 ]; then
        arch=arm64
      fi
      case "$arch" in
        arm64 | aarch64) echo macos-aarch64 ;;
        *) err "Concinnity releases support Apple silicon Macs only (this Mac is $arch). Build from source instead: https://github.com/$REPO/blob/main/docs/install.md" ;;
      esac ;;
    Linux)
      case "$arch" in
        x86_64 | amd64) echo linux-x86_64 ;;
        *) err "Concinnity releases support x86_64 Linux only (this machine is $arch). Build from source instead: https://github.com/$REPO/blob/main/docs/install.md" ;;
      esac ;;
    MINGW* | MSYS* | CYGWIN*)
      err "on Windows, run this in PowerShell instead: irm https://concinnity.gg/install.ps1 | iex" ;;
    *)
      err "Concinnity releases support macOS, Linux and Windows only (this system is $os)" ;;
  esac
}

# The tag GitHub's "latest" release points at, from the redirect of
# /releases/latest, so no API token or JSON parser is needed. Pre-releases are
# never "latest".
latest_tag() {
  local url
  url=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest") ||
    err "could not reach github.com to find the latest release"
  case "$url" in
    */releases/tag/?*) echo "${url##*/}" ;;
    *) err "there is no stable Concinnity release yet; pass a version to install a pre-release: bash -s <version>" ;;
  esac
}

# Whether `dir` holds nothing but what a release zip installs, so replacing or
# deleting it can never take a user's own files (such as ~/.cargo/bin) with it.
is_release_dir() {
  local entry
  for entry in "$1"/* "$1"/.*; do
    # An unmatched glob stays as written and names nothing.
    [ -e "$entry" ] || [ -L "$entry" ] || continue
    case "${entry##*/}" in
      . | .. | .DS_Store) ;;
      cn | concinnity | concinnity-player | dxc | LICENSE | README.md | THIRD-PARTY-NOTICES.md) ;;
      *) return 1 ;;
    esac
  done
}

sha256() {
  if command -v sha256sum > /dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

# Add `dir` to PATH in the startup file of the user's login shell, once.
add_to_path() {
  local dir=$1 shown=$1 rc line
  case "$dir" in "$HOME"/*) shown="\$HOME/${dir#"$HOME"/}" ;; esac
  case "$(basename "${SHELL:-}")" in
    zsh)
      rc="${ZDOTDIR:-$HOME}/.zshrc"
      line="export PATH=\"$shown:\$PATH\"" ;;
    bash)
      if [ "$(uname -s)" = Darwin ]; then rc="$HOME/.bash_profile"; else rc="$HOME/.bashrc"; fi
      line="export PATH=\"$shown:\$PATH\"" ;;
    fish)
      rc="${XDG_CONFIG_HOME:-$HOME/.config}/fish/config.fish"
      line="fish_add_path -g \"$shown\"" ;;
    *)
      say ""
      say "Add $dir to your PATH to run cn from any directory."
      return ;;
  esac

  if [ -f "$rc" ] && grep -qF "$line" "$rc"; then
    return
  fi
  mkdir -p "$(dirname "$rc")"
  printf '\n# Concinnity\n%s\n' "$line" >> "$rc"
  say ""
  say "Added $dir to PATH in $rc."
  say "Restart your shell, or run this, to use cn now:"
  say "  $line"
}

main() {
  need curl
  need unzip "install it with your package manager (for example: sudo apt install unzip)"
  command -v sha256sum > /dev/null 2>&1 || need shasum

  local slug tag version asset base dir expected actual
  [ $# -le 1 ] || err "usage: install.sh [version]"
  slug=$(host_slug)
  if [ -n "${1:-}" ]; then
    tag="v${1#v}"
  else
    tag=$(latest_tag)
  fi
  version=${tag#v}
  asset="concinnity-$version-$slug"
  base="https://github.com/$REPO/releases/download/$tag"
  dir="$HOME/.local/share/concinnity/bin"

  if [ -e "$dir" ] && ! { [ -d "$dir" ] && is_release_dir "$dir"; }; then
    err "$dir holds files that are not part of a Concinnity release; move it aside and try again"
  fi
  if [ -e "$dir.old" ] && ! { [ -d "$dir.old" ] && is_release_dir "$dir.old"; }; then
    err "$dir.old is in the way and holds files that are not part of a Concinnity release; move it aside and try again"
  fi

  # Global, so the EXIT trap still sees it after main returns. Beside the
  # install, so the release moves into place by a rename, never a copy.
  mkdir -p "$(dirname "$dir")"
  tmp=$(mktemp -d "$(dirname "$dir")/.install.XXXXXX")
  trap 'rm -rf "$tmp"' EXIT

  say "Downloading Concinnity $version for $slug..."
  curl -fSL --progress-bar -o "$tmp/$asset.zip" "$base/$asset.zip" ||
    err "could not download $base/$asset.zip; check that release $tag exists and has a $slug build"
  curl -fsSL -o "$tmp/SHA256SUMS.txt" "$base/SHA256SUMS.txt" ||
    err "could not download $base/SHA256SUMS.txt"

  expected=$(awk -v f="$asset.zip" '$2 == f || $2 == "*" f { print $1 }' "$tmp/SHA256SUMS.txt")
  [ -n "$expected" ] || err "SHA256SUMS.txt has no checksum for $asset.zip"
  actual=$(sha256 "$tmp/$asset.zip")
  [ "$expected" = "$actual" ] || err "checksum mismatch for $asset.zip (expected $expected, got $actual)"

  unzip -q "$tmp/$asset.zip" -d "$tmp"
  for program in cn concinnity; do
    [ -f "$tmp/$asset/$program" ] || err "$asset.zip does not hold the expected $asset/$program"
  done

  # The CLI finds the player beside itself, so the whole release
  # directory is installed as one, replacing any earlier one.
  rm -rf "$dir.old"
  if [ -d "$dir" ]; then mv "$dir" "$dir.old"; fi
  if ! mv "$tmp/$asset" "$dir"; then
    if [ -d "$dir.old" ] && [ ! -e "$dir" ]; then mv "$dir.old" "$dir"; fi
    err "could not move the new release into $dir"
  fi
  rm -rf "$dir.old"

  say "Installed Concinnity $version to $dir"

  case ":$PATH:" in
    *":$dir:"*) ;;
    *) add_to_path "$dir" ;;
  esac

  say ""
  say "Get started:"
  say "  cn new my-app && cd my-app && cn run"
  say "Update to the latest release with: cn update"
  say "Platform requirements: $dir/README.md"
}

main "$@"
