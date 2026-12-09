"""Build and zip a release of `concinnity` and `concinnity-player` for this machine.

Stages the two binaries, the vendored dxc, LICENSE, the release README and the
crates' license notices (generated with cargo-about) into
`dist/concinnity-<version>-<os>-<arch>/`, then writes that directory's `.zip`
and a `.zip.sha256` beside it. `--help` lists the options.
"""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = Path(__file__).with_name("README.md")
BINARIES = ("concinnity", "concinnity-player")
TRIPLES = {
    "macos-aarch64": "aarch64-apple-darwin",
    "linux-x86_64": "x86_64-unknown-linux-gnu",
    "windows-x86_64": "x86_64-pc-windows-msvc",
}
SLUGS = tuple(TRIPLES)
NOTICES = "THIRD-PARTY-NOTICES.md"

_OS = {"darwin": "macos", "linux": "linux", "windows": "windows"}
_ARCH = {"arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64", "amd64": "x86_64"}


class ReleaseError(Exception):
    """A release that cannot be built, with the reason to print."""


def host_slug(system=None, machine=None):
    """The `<os>-<arch>` a release for this machine is named for."""
    system = (system or platform.system()).lower()
    machine = (machine or platform.machine()).lower()
    slug = f"{_OS.get(system, system)}-{_ARCH.get(machine, machine)}"
    if slug not in SLUGS:
        raise ReleaseError(f"no release is built for {slug}; one of {', '.join(SLUGS)} is")
    return slug


def exe_name(name, slug):
    """`name` as an executable file name on `slug`."""
    return f"{name}.exe" if slug.startswith("windows") else name


def release_name(version, slug):
    """The name of the staged directory and of its zip, without the extension."""
    return f"concinnity-{version}-{slug}"


def check_tag(tag, version):
    """Fail unless `tag` is the `v<version>` the workspace declares."""
    if tag != f"v{version}":
        raise ReleaseError(f"tag {tag} does not match the workspace version {version}")


def profile_dir(profile):
    """The directory under the target directory a Cargo profile builds into."""
    return "debug" if profile == "dev" else profile


def workspace():
    """The `concinnity` package's version and the workspace's target directory."""
    meta = json.loads(
        _run(["cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"])
    )
    version = next(p["version"] for p in meta["packages"] if p["name"] == "concinnity")
    return version, Path(meta["target_directory"])


def build(profile):
    """Build both binaries with `profile`."""
    cmd = ["cargo", "build", "--locked", "--profile", profile, "-p", "concinnity"]
    for name in BINARIES:
        cmd += ["--bin", name]
    subprocess.run(cmd, cwd=ROOT, check=True)


def find_dxc(vendor, slug):
    """The one dxc release vendored for `slug` under `vendor`."""
    found = sorted(p for p in vendor.glob(f"dxc-*-{slug}") if p.is_dir())
    if not found:
        raise ReleaseError(f"no dxc vendored for {slug} in {vendor}; run `concinnity vendor dxc`")
    if len(found) > 1:
        names = ", ".join(p.name for p in found)
        raise ReleaseError(f"several dxc releases vendored in {vendor} ({names}); keep only the pinned one")
    return found[0]


def stage_dxc(release, dest):
    """Copy a vendored dxc release to `dest`, keeping its executable at `dest/bin/`.

    The engine looks for `dxc/bin/<exe>` beside the running binary. Microsoft's
    Windows archive keeps it under `bin/x64/`, so that level is lifted.
    """
    shutil.copytree(release, dest)
    arch_dir = dest / "bin" / "x64"
    if arch_dir.is_dir():
        for item in arch_dir.iterdir():
            item.rename(dest / "bin" / item.name)
        arch_dir.rmdir()


def strip_dxc(dest, slug):
    """Strip the debug information Microsoft's Linux dxc ships with, over 300 MB of it."""
    if not slug.startswith("linux"):
        return
    for file in sorted(p for p in dest.rglob("*") if p.is_file() and _is_elf(p)):
        _run(["strip", "--strip-debug", str(file)])


def _is_elf(path):
    with path.open("rb") as f:
        return f.read(4) == b"\x7fELF"


def write_notices(path, slug):
    """Write the licenses of every crate the binaries link for `slug` to `path`, with cargo-about."""
    if shutil.which("cargo-about") is None:
        raise ReleaseError("cargo-about is not installed; run `cargo install --locked cargo-about --features cli`")
    here = Path(__file__).parent
    _run([
        "cargo", "about", "generate", "--locked",
        "--config", str(here / "about.toml"),
        "--manifest-path", str(ROOT / "crates" / "concinnity" / "Cargo.toml"),
        "--target", TRIPLES[slug],
        "--output-file", str(path),
        str(here / "about.hbs"),
    ])


def stage(out, name, bin_dir, slug, dxc):
    """Assemble the release directory `out/name` and return it."""
    root = out / name
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    for binary in BINARIES:
        exe = exe_name(binary, slug)
        shutil.copy2(bin_dir / exe, root / exe)
    stage_dxc(dxc, root / "dxc")
    strip_dxc(root / "dxc", slug)
    shutil.copy2(ROOT / "LICENSE", root / "LICENSE")
    shutil.copy2(README, root / "README.md")
    write_notices(root / NOTICES, slug)
    return root


def write_zip(root, path):
    """Zip `root` under its own name, keeping each file's permission bits."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for file in sorted(p for p in root.rglob("*") if p.is_file()):
            archive.write(file, file.relative_to(root.parent).as_posix())


def write_checksum(path):
    """Write `<path>.sha256` in `sha256sum` format and return the digest."""
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    digest = sha.hexdigest()
    Path(f"{path}.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def _run(cmd):
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "dist", help="output directory (default: dist/)")
    parser.add_argument("--profile", default="release", help="Cargo profile to build (default: release)")
    parser.add_argument("--vendor", type=Path, default=ROOT / "vendor", help="where dxc is vendored (default: vendor/)")
    parser.add_argument("--tag", help="fail unless this tag is v<workspace version>")
    parser.add_argument("--skip-build", action="store_true", help="package binaries already built")
    args = parser.parse_args(argv)

    try:
        slug = host_slug()
        version, target = workspace()
        if args.tag:
            check_tag(args.tag, version)
        dxc = find_dxc(args.vendor, slug)
        if not args.skip_build:
            build(args.profile)
        name = release_name(version, slug)
        args.out.mkdir(parents=True, exist_ok=True)
        root = stage(args.out, name, target / profile_dir(args.profile), slug, dxc)
        archive = args.out / f"{name}.zip"
        write_zip(root, archive)
        digest = write_checksum(archive)
    except ReleaseError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as e:
        print(f"error: {' '.join(map(str, e.cmd))} exited {e.returncode}\n{e.stderr or ''}", file=sys.stderr)
        return 1
    print(f"{archive}\nsha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
