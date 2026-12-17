---
name: dev-release
description: >
  Cut a Concinnity release: confirm main is green, bump the workspace version,
  open the release PR, push the tag, watch the Release workflow and write the
  release notes on its draft. Use only when asked to cut or prepare a release.
---

# Cut a release

A `v*` tag on `main` runs `.github/workflows/release.yml`. It packages `cn`
and `concinnity` for macOS, Linux and Windows, creates a draft GitHub Release,
checks the crates, publishes them to crates.io once a maintainer approves the
`crates-io` environment, and then deploys concinnity.gg. A tag with a `-`
(such as `v0.22.0-rc.1`) is a pre-release: its draft is marked as one, and the
site does not deploy.

Two steps are always the maintainer's, never yours: approving the `crates-io`
environment, and publishing the draft release.

## 1. Pick the version

Use the version you were given. If none was given, ask. Before 1.0, a release
with new features or breaking changes bumps the minor version, and a release
of fixes alone bumps the patch.

## 2. Confirm main is green

```sh
git fetch origin
git rev-parse origin/main
gh run list --workflow CI --branch main --limit 1 --json headSha,status,conclusion
```

The run's `headSha` must match `origin/main`, and it must have completed with
a `success` conclusion. If it is still running, wait for it.
A job that failed because no runner picked it up, or was cancelled before it
ran, is infrastructure: re-run it with `gh run rerun <run-id> --failed`. Any
other failure: stop and report it.

## 3. Bump the version

```sh
git fetch origin
git switch -c chore/release-X.Y.Z origin/main
```

Then move every workspace crate to the new version:

```sh
cargo xtask bump X.Y.Z
```

It sets the workspace version and every `=` pin in the root `Cargo.toml`, and
refreshes `Cargo.lock` for the workspace crates alone. If anything else in
`Cargo.lock` would move, it fails and puts both files back: stop and report
it. `git status` must then show only `Cargo.toml` and `Cargo.lock` changed.

## 4. Open the release PR

Commit with the subject `chore: release X.Y.Z`, push, and open the PR with the
same title, as dev-ship describes. The body is one sentence: it bumps every
crate to X.Y.Z, and tagging `vX.Y.Z` after it merges runs the release.

Wait for a maintainer to merge it.

## 5. Tag

```sh
git fetch origin
git log -1 --format='%H %s' origin/main
```

Tag the merged release commit, the one whose `Cargo.toml` says `X.Y.Z`.
First confirm CI passed on that commit itself:

```sh
gh run list --workflow CI --commit <commit> --json headSha,status,conclusion
```

Its run must have completed with a `success` conclusion. Handle a failure as
in step 2. Then tag it:

```sh
git tag -a vX.Y.Z -m "chore: release X.Y.Z" <commit>
git push origin vX.Y.Z
```

## 6. Watch the run

```sh
gh run list --workflow Release --limit 1
gh run watch <run-id>
```

Packaging takes the longest. Once the draft exists and the crates are
verified, the run stops at `Publish Crates`, waiting for the `crates-io`
approval.

## 7. Write the release notes

Put the notes on the draft with `gh release edit vX.Y.Z --notes-file <file>`.
For a pre-release, keep the warning the workflow wrote at the top.

The shape, as in 0.21.3:

1. A paragraph that leads with the most user-facing changes, in plain words:
   what someone running `cn` will notice.
2. A bullet for each notable change. Leave out internal changes (refactors,
   CI, internal docs) unless a user would notice them.
3. The full changelog, collapsed:

```markdown
<details>
<summary>Full changelog</summary>

* <PR title> by @<author> in <PR URL>
...

**Compare**: https://github.com/concinnitygg/concinnity/compare/vPREV...vX.Y.Z

</details>
```

GitHub generates the list:

```sh
gh api repos/concinnitygg/concinnity/releases/generate-notes \
  -f tag_name=vX.Y.Z -f previous_tag_name=vPREV --jq .body
```

Follow the docs' text rules: en-US spelling, ASCII, no em dashes.

## 8. Hand over

Tell the maintainer, with links:

1. Approve the `crates-io` environment on the Release run.
2. Publish the draft release once they have read the notes.

Then watch `Publish Crates` and, for a stable release, `Deploy the Site`, and
report how each ended.
