#!/usr/bin/env bash
# Install the latest stable Concinnity release for macOS or Linux:
#
#   curl -fsSL https://concinnity.gg/install.sh | bash
#
# or a specific release, such as a pre-release:
#
#   curl -fsSL https://concinnity.gg/install.sh | bash -s 0.20.0
#
# It installs the release to ~/.concinnity/versions/<version> and links
# ~/.local/bin/cn to the cn in it. When ~/.local/bin is not on PATH, it adds it
# in the shell's startup file, unless given --no-modify-path.
#
# Everything runs inside main(), called on the last line, so a partial
# download never runs half a script.

set -euo pipefail

REPO="concinnitygg/concinnity"
PATH_COMMENT="# Added by the Concinnity installer"

# Color only for a terminal, and never when NO_COLOR is set (no-color.org).
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ] && [ "${TERM:-}" != dumb ]; then
  ACCENT=$(printf '\033[1;36m') GREEN=$(printf '\033[32m') RESET=$(printf '\033[0m')
else
  ACCENT='' GREEN='' RESET=''
fi
if [ -t 2 ] && [ -z "${NO_COLOR:-}" ] && [ "${TERM:-}" != dumb ]; then
  RED=$(printf '\033[1;31m') ERR_RESET=$(printf '\033[0m')
else
  RED='' ERR_RESET=''
fi

say() { printf '%s\n' "$*"; }
# A line under the summary, with a blank line after the last one.
NOTED=0
note() { say "  $*"; NOTED=1; }
err() { printf '%serror:%s %s\n' "$RED" "$ERR_RESET" "$*" >&2; exit 1; }
need() { command -v "$1" > /dev/null 2>&1 || err "$1 is required but was not found${2:+; $2}"; }

# `path` with the home directory shown as ~.
tilde() {
  case "$1" in
    "$HOME") printf '~\n' ;;
    "$HOME"/*) printf '%s/%s\n' '~' "${1#"$HOME"/}" ;;
    *) echo "$1" ;;
  esac
}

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
        *) err "Concinnity releases support Apple silicon Macs only (this Mac is $arch). Build from source instead: https://concinnity.gg/docs/install" ;;
      esac ;;
    Linux)
      case "$arch" in
        x86_64 | amd64) echo linux-x86_64 ;;
        *) err "Concinnity releases support x86_64 Linux only (this machine is $arch). Build from source instead: https://concinnity.gg/docs/install" ;;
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
# deleting it can never take a user's own files with it.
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

# The startup file of the user's login shell and the line that puts `dir` on
# PATH there, tab-separated, or nothing for a shell this does not know.
path_entry() {
  local shown
  shown="\$HOME/${1#"$HOME"/}"
  case "$(basename "${SHELL:-}")" in
    zsh) printf '%s\t%s\n' "${ZDOTDIR:-$HOME}/.zshrc" "export PATH=\"$shown:\$PATH\"" ;;
    bash)
      if [ "$(uname -s)" = Darwin ]; then
        printf '%s\t%s\n' "$HOME/.bash_profile" "export PATH=\"$shown:\$PATH\""
      else
        printf '%s\t%s\n' "$HOME/.bashrc" "export PATH=\"$shown:\$PATH\""
      fi ;;
    fish) printf '%s\t%s\n' "${XDG_CONFIG_HOME:-$HOME/.config}/fish/config.fish" "fish_add_path -g \"$shown\"" ;;
  esac
}

# Put `dir` on PATH in the shell's startup file, once, and print what to do
# next. `modify` is 0 to only print it.
add_to_path() {
  local dir=$1 modify=$2 entry rc line
  entry=$(path_entry "$dir")
  if [ -z "$entry" ]; then
    note "Add $(tilde "$dir") to your PATH to run ${ACCENT}cn${RESET} from any directory."
    return
  fi
  rc=${entry%%$'\t'*}
  line=${entry#*$'\t'}
  if [ "$modify" = 0 ]; then
    note "Add $(tilde "$dir") to your PATH to run ${ACCENT}cn${RESET}: echo '$line' >> $(tilde "$rc")"
    return
  fi
  if ! { [ -f "$rc" ] && grep -qF "$line" "$rc"; }; then
    { mkdir -p "$(dirname "$rc")" && printf '\n%s %s\n' "$line" "$PATH_COMMENT" >> "$rc"; } ||
      err "could not add $(tilde "$dir") to PATH in $rc; add it yourself or pass --no-modify-path"
    note "Added $(tilde "$dir") to PATH in $(tilde "$rc")."
  fi
  note "Open a new terminal to use ${ACCENT}cn${RESET}."
}

# Temporary: releases up to 0.20 installed to ~/.local/share/concinnity/bin and
# put it on PATH in the shell's startup file, where it would shadow the new cn.
# Remove this once those releases are no longer in use.
# Rewrite `rc` without the `# Concinnity` comment and the old PATH line after
# it, through the scratch file `scratch`, keeping `rc` itself (and any link to it).
drop_old_path_line() {
  awk '
    /^# Concinnity$/ { held = $0; next }
    held != "" { if (index($0, ".local/share/concinnity/bin") == 0) print held; held = "" }
    index($0, ".local/share/concinnity/bin") { next }
    { print }
    END { if (held != "") print held }
  ' "$1" > "$2" && cat "$2" > "$1"
}

remove_old_install() {
  local old rc removed=0
  # Where it was, and where it is once that folder has moved to ~/.concinnity.
  for old in "$HOME/.local/share/concinnity/bin" "$HOME/.concinnity/bin"; do
    if [ -d "$old" ] && is_release_dir "$old"; then
      rm -rf "$old"
      removed=1
    fi
  done
  for rc in "${ZDOTDIR:-$HOME}/.zshrc" "$HOME/.bashrc" "$HOME/.bash_profile" \
    "${XDG_CONFIG_HOME:-$HOME/.config}/fish/config.fish"; do
    if ! { [ -f "$rc" ] && grep -qF '.local/share/concinnity/bin' "$rc"; }; then continue; fi
    # Drop the `# Concinnity` comment and the PATH line after it.
    if ! drop_old_path_line "$rc" "$tmp/rc"; then
      err "could not remove the old Concinnity PATH line from $rc; delete it yourself"
    fi
    removed=1
  done
  if [ "$removed" = 1 ]; then
    note "Removed the previous install from ~/.local/share/concinnity/bin."
  fi
}

# Whether `command` is one an install may replace: a link into the folder of
# releases `versions`, even when the release it names is gone, or a copy of any
# cn, which holds this repository's name. A script that holds it, such as one
# that runs a build of the person's own, is theirs.
is_our_command() {
  local command=$1 versions=$2 dir
  if [ -d "$command" ]; then return 1; fi
  if [ -L "$command" ]; then
    dir=$(dirname "$(readlink "$command")")
    case "${dir##*/}" in . | ..) return 1 ;; esac
    dir=$(dirname "$dir")
    # The same folder can be named another way, through a link to it.
    [ "$dir" = "$versions" ] ||
      { [ -d "$versions" ] && [ "$(cd -P "$dir" 2> /dev/null && pwd)" = "$(cd -P "$versions" && pwd)" ]; }
  else
    # The name is searched for, and the file never run.
    [ -f "$command" ] && LC_ALL=C grep -qF "$REPO" "$command" 2> /dev/null &&
      [ "$(head -c 2 "$command")" != '#!' ]
  fi
}

# Stop unless `command` is ours to replace or not there at all.
check_command() {
  if [ -f "$1" ] && [ ! -r "$1" ]; then
    err "could not read $1 to see whose it is; move it aside and try again"
  fi
  if { [ -e "$1" ] || [ -L "$1" ]; } && ! is_our_command "$1" "$2"; then
    err "$1 was not put there by the install script; move it aside and try again"
  fi
}

# Take the lock `cn update` takes, waiting for an install or update that holds
# it, so only one at a time changes what is installed. The system lets go of it
# however this script ends. macOS has no flock command but has perl.
take_lock() {
  local tries=0 held
  exec 9>> "$1"
  while :; do
    held=0
    if command -v flock > /dev/null 2>&1; then
      flock -n 9 2> /dev/null || held=$?
    else
      perl -e 'use Fcntl ":flock"; use Errno; open(my $f, ">&=", 9) or exit 2;
        exit(flock($f, LOCK_EX | LOCK_NB) ? 0 : $!{EWOULDBLOCK} ? 1 : 2)' || held=$?
    fi
    if [ "$held" = 0 ]; then return; fi
    if [ "$held" != 1 ]; then err "could not lock $1; check that its file system supports file locks"; fi
    tries=$((tries + 1))
    if [ "$tries" -gt 60 ]; then err "another install or cn update is running; try again once it is done"; fi
    sleep 1
  done
}

# Remove the folder `tmp`, once a release set aside in it is back in its place
# when nothing took that.
cleanup() {
  if [ -d "$tmp/old" ] && [ ! -e "$release" ]; then mv "$tmp/old" "$release" || return; fi
  rm -rf "$tmp"
}

# Put the release in the folder `staged` in place as the folder `release`. One
# installed there already that is the same stays as it is, since a running cn
# may use it, and one that differs is replaced. The EXIT trap puts that one
# back when the new one does not get there.
place() {
  local staged=$1 release=$2
  if [ -e "$release" ] || [ -L "$release" ]; then
    if [ -d "$release" ] && diff -rq -x .DS_Store "$staged" "$release" > /dev/null 2>&1; then return; fi
    if [ ! -d "$release" ] || ! is_release_dir "$release"; then
      err "$release holds files that are not part of a Concinnity release; move it aside and try again"
    fi
    mv "$release" "$tmp/old" || err "could not replace $release"
  fi
  mv "$staged" "$release" || err "could not move the new release into $release"
}

main() {
  local modify=1 requested=''
  while [ $# -gt 0 ]; do
    case "$1" in
      --no-modify-path) modify=0 ;;
      -*) err "usage: install.sh [--no-modify-path] [version]" ;;
      *) [ -z "$requested" ] || err "usage: install.sh [--no-modify-path] [version]"; requested=$1 ;;
    esac
    shift
  done

  need curl
  need unzip "install it with your package manager (for example: sudo apt install unzip)"
  command -v sha256sum > /dev/null 2>&1 || need shasum
  command -v flock > /dev/null 2>&1 || command -v perl > /dev/null 2>&1 ||
    err "flock or perl is required but neither was found; install one with your package manager (for example: sudo apt install util-linux)"

  local slug tag version asset base versions bin expected actual
  slug=$(host_slug)
  if [ -n "$requested" ]; then
    tag="v${requested#v}"
  else
    tag=$(latest_tag)
  fi
  version=${tag#v}
  asset="concinnity-$version-$slug"
  base="https://github.com/$REPO/releases/download/$tag"
  bin="$HOME/.local/bin"
  versions="$HOME/.concinnity/versions"
  # Global, as `tmp` is, for the EXIT trap.
  release="$versions/$version"

  check_command "$bin/cn" "$versions"

  say "Setting up Concinnity..."
  say ""

  # Global, so the EXIT trap still sees it after main returns. Beside the
  # install, so the release moves into place by a rename, never a copy.
  # cn update removes one left by an install that was killed.
  mkdir -p "$versions" "$bin"
  tmp=$(mktemp -d "$versions/.staging-XXXXXX")
  trap cleanup EXIT

  if [ -t 2 ] && [ "${TERM:-}" != dumb ]; then
    curl -fSL --progress-bar -o "$tmp/$asset.zip" "$base/$asset.zip" ||
      err "could not download $base/$asset.zip; check that release $tag exists and has a $slug build"
    # Clear the finished progress bar.
    printf '\033[1A\033[2K' >&2
  else
    curl -fsSL -o "$tmp/$asset.zip" "$base/$asset.zip" ||
      err "could not download $base/$asset.zip; check that release $tag exists and has a $slug build"
  fi
  curl -fsSL -o "$tmp/SHA256SUMS.txt" "$base/SHA256SUMS.txt" ||
    err "could not download $base/SHA256SUMS.txt"

  expected=$(awk -v f="$asset.zip" '$2 == f || $2 == "*" f { print $1 }' "$tmp/SHA256SUMS.txt")
  [ -n "$expected" ] || err "SHA256SUMS.txt has no checksum for $asset.zip"
  actual=$(sha256 "$tmp/$asset.zip")
  [ "$expected" = "$actual" ] || err "checksum mismatch for $asset.zip (expected $expected, got $actual)"

  unzip -q "$tmp/$asset.zip" -d "$tmp" ||
    err "could not unpack $asset.zip; check that the disk has room for it"
  for program in cn concinnity; do
    [ -f "$tmp/$asset/$program" ] || err "$asset.zip does not hold the expected $asset/$program"
  done

  take_lock "$versions/.update.lock"
  place "$tmp/$asset" "$release"
  # Again, since another program can have put its cn there during the download.
  check_command "$bin/cn" "$versions"
  # The link is made beside cn first, so one rename switches cn from the old
  # release to the new one.
  ln -sf "$release/cn" "$bin/.cn.new" || err "could not write to $bin"
  mv -f "$bin/.cn.new" "$bin/cn" || err "could not move the new cn into $bin"
  exec 9>&-

  say "${GREEN}✔${RESET} Concinnity successfully installed!"
  say ""
  say "  Version:  ${ACCENT}$version${RESET}"
  say "  Location: $(tilde "$bin/cn")"
  say ""

  remove_old_install
  case ":$PATH:" in
    *":$bin:"*) ;;
    *) add_to_path "$bin" "$modify" ;;
  esac
  if [ "$NOTED" = 1 ]; then say ""; fi
  say "  Next: Run ${ACCENT}cn${RESET} to get started"
}

main "$@"
