---
name: dev-vendor-dep
description: >
  Add or update a third-party tool that `cn vendor` downloads from a
  concinnitygg/deps release (such as dxc or tint): pin its source in the deps
  repository, build and release it there, then pin the release and its sha256
  digests in the engine. Use when a vendored tool needs a new version, a new
  host, or adding.
---

# Vendor a tool through the deps repository

`cn vendor` never builds anything. Each tool comes from an upstream release
where one exists, or from a release of
[concinnitygg/deps](https://github.com/concinnitygg/deps), which builds tools
upstream publishes no build of from a pinned source commit. The engine pins
every archive's sha256 in `crates/concinnity-cli/src/vendor/tools.rs`.

A deps release is never edited once published. To change a build, bump the
component's release.

## 1. In the deps repository

Read its `README.md` first; it is the source of truth for this half.

1. In `build.py`, set the component's `release` and `commit`. For a new
   component, add a `Component` beside `DXC` and `TINT`: its upstream repo,
   the hosts deps builds it for, the CMake options and targets, the built
   files and license files to pack, and a comment saying why deps builds it.
   Add it to `COMPONENTS` in `build.py` and to the choices in
   `.github/workflows/build.yml`.
2. Build it locally on at least one host to catch mistakes early:
   `python build.py <name>`. A local archive is for testing only; never pin it.
3. Update the component's row in the deps `README.md` table, then open a PR
   in deps with these changes and get it merged.
4. Run the **Build** workflow for the component:
   `gh workflow run build.yml -R concinnitygg/deps -f component=<name>`.
   It builds on each host and creates the `<name>-<release>` release with one
   `<name>-<release>-<os>-<arch>.tar.xz` per host and a `SHA256SUMS.txt`.
   It refuses a tag that already has a release.

## 2. In the engine

1. In `crates/concinnity-cli/src/vendor/tools.rs`, set the component's
   `release`, and each host's sha256 from the release's `SHA256SUMS.txt`:
   ```sh
   gh release download <name>-<release> -R concinnitygg/deps -p SHA256SUMS.txt -O -
   ```
   For a new component, add a `Component` that takes `deps_release` as its
   source, with its payload, licenses (a link pinned to the source commit or
   release), and a rustdoc comment saying what it is and where it comes from.
   Add it to `NAMES` and `COMPONENTS` in `vendor/mod.rs`.
2. Update the tests in the same file that name the release in a URL or a
   license link. For a new component, add it to
   `every_host_downloads_pinned_shader_tools` and add a download URL test like
   `tint_downloads_from_the_deps_release`.
3. Run `cargo run -- vendor <name>` on each host the release covers that you
   can reach, and check the tool runs. `cargo run -- vendor --status` shows
   what is staged.
4. Regenerate the reference docs with `cargo xtask docs` if the CLI help
   changed, and update `docs/development/building.md` where it names tool
   versions or the hosts a tool ships for.
5. CI vendors only the components named in the `components` input of
   `.github/actions/vendor`: `dxc` by default on every host, and `tint` too in
   the Linux coverage jobs. For a new component, add it to that input in the
   `ci.yml` jobs where CI should exercise it; a digest for a host CI does not
   vendor on is checked only by the step above.
6. Ship it with dev-ship.

## Never

Pin a locally built archive, edit or replace an asset on a published deps
release, or loosen a sha256 check to make a download pass.
