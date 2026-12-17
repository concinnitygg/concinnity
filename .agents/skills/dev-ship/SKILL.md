---
name: dev-ship
description: >
  Ship a finished, reviewed change to the Concinnity engine: bring the branch
  up to date with its base, run the pre-PR checks, commit, push, open the pull
  request and follow its CI. Use when a change is ready to commit and open or
  update as a PR. Not for cutting a release (see dev-release).
---

# Ship a change

Run every command from the repository root. Stop and report at any failure;
nothing here is worth forcing through.

## 1. Check the branch

Ship only from the change's own `<type>/<topic>` branch, such as
`feat/vendor-dxc` or `fix/metal-fullscreen`. The type is one of feat, fix,
perf, refactor, test, docs, build, ci, chore. On `main`, `release/*` or any
other branch, stop and ask.

The base is `main`, unless the branch is stacked on another open branch; then
the base is that parent branch.

## 2. Bring it up to date

```sh
git fetch origin
git merge origin/<base>
```

Merge, never rebase, so pushed commits are never rewritten. Resolve a conflict
from both sides' intent, not from the markers alone: read the other side's
commits and its PR. If the resolution would change how another open PR
behaves, or the intent is unclear, stop and ask.

If the parent of a stacked branch has merged, merge `origin/main` instead and
retarget the PR to `main` (step 6).

## 3. Run the checks

```sh
cargo xtask ci --base origin/<base>
```

It runs the checks CI runs, in order, stops at the first failure and ends
with a summary of what ran and what it skipped. It runs `cargo deny` only when
a third-party crate in `Cargo.lock` or `deny.toml` changed, and the web app
checks only when `apps/` or the root npm files changed, both compared with the
base. `--all` runs every step whatever changed.
[Building](../../../docs/development/building.md#before-a-change-is-done)
lists the steps and where CI runs each.

When it fails, fix the cause and rerun just that step, such as
`cargo xtask ci clippy`, before running the whole lane again. If `docs`
fails, run `cargo xtask docs` and add the regenerated pages to the change.
Fix formatting with `cargo fmt --all`.

A change that touches only hand-written Markdown (the pages under `docs/`
outside the generated ones, the root `.md` files, or the skills under
`.agents/skills/`) needs none of these. Check
that its links and anchors resolve instead.

CI runs clippy, the tests and the doctests on macOS, Linux and Windows. A
change confined to one platform or backend should also be run on that
platform before shipping when one is at hand.

## 4. Commit

Stage the change's files by path. Never `git add -A` or `git add .`, which
picks up stray local files. Check `git status` shows nothing staged that
should not be.

Write the message as
[Contributing](../../../CONTRIBUTING.md#commit-messages) describes:
`<type>(<scope>): <summary>`, with the branch's type.

## 5. Push

```sh
git push -u origin <branch>
```

Never force push or rewrite a pushed commit.

## 6. Open the pull request

If the branch has no open PR:

```sh
gh pr create --base <base> --title "<commit subject>" --body "<one or two sentences>"
```

The title follows the same format as the commit subject. The body is a brief
summary of what changed and why. For a stacked branch, name the parent PR in
the body.

If it already has one, the push updates it. Retarget it with
`gh pr edit <number> --base main` once a stacked parent has merged.

## 7. Follow CI

```sh
gh pr checks <number> --watch
```

- A job that failed because no runner picked it up, or was cancelled before it
  ran, is infrastructure: re-run that job.
- Any other failure is a bug in the change. Fix it as a new change, get it
  reviewed, and ship it through these same steps.

Never skip, disable or loosen a test or a lint to get green.

## Never

Commit to or push `main` or `release/*`, force push, rewrite pushed commits,
merge a PR, or delete a remote branch. A maintainer merges.
