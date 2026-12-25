---
name: dev-review
description: >
  Review a change to the Concinnity engine against this repository's rules and
  return a verdict: clean, or a numbered list of fixes. Use when asked to
  review a branch, worktree, diff or PR in this repository. Read-only: it
  never edits the code under review.
---

# Review a change

Review independently. Read the code itself; do not take the author's summary
as proof of anything. Never edit, stage or commit the code under review.

## 1. Gather the change

You need the branch or worktree, its base (`main` unless stacked), and the
intended commit message or PR description. If any is missing, ask.

```sh
git fetch origin
git diff origin/<base>...HEAD --stat
git diff origin/<base>...HEAD
git status --short
```

Include uncommitted and untracked files: an uncommitted change is still the
change. For a PR, `gh pr diff <number>` and `gh pr view <number>` give the same.

Read the pages that cover the areas touched: the
[Guidelines](../../../docs/development/guidelines.md),
[Testing](../../../docs/development/testing.md), and the
[internals](../../../docs/internals/README.md) page the index names for each
part of the engine the change touches.

## 2. Check it

Correctness first, then the rules.

**Correctness**
- Does it do what the message says, completely? Trace the main paths and the
  error paths. Look for off-by-one, unchecked arithmetic in decoders, missed
  cases in a `match`, races, and resources that are never released.
- Does it break any caller or any other platform or backend? Search for uses
  of everything whose behavior or signature changed.

**Risky changes**: ones that can delete, overwrite or restore a user's files,
or that must stay correct across crashes or parallel work
- Test real failures, such as killing the process partway through, and not
  only unit tests.
- Check the change against the failure cases agreed for it, where there are
  any.

**The rules every change follows** (AGENTS.md, "Always")
- Builds, passes tests, lints with no warnings; no new `#[allow]` without a
  reason.
- No allocation on the per-frame path.
- Every new loop or recursion on the tick path has a bound that asset data
  cannot lift.
- New invariants are `const` asserts or `debug_assert!`, not `assert!`.
- No new panics in runtime code (`unwrap`, `expect`, indexing that can go out
  of bounds, `panic!`).
- No new environment variables.
- A `// SAFETY:` comment on every new `unsafe` block, and it is correct.
- Tests are hermetic, specific, close to the code, and add coverage nothing
  else gives. A bug fix has a test that fails without it, where a hermetic one
  can.
- en-US spelling and ASCII in code, comments and docs; comments short and
  plain.
- Fits the architecture and the crate layering. If it bolts a feature on
  where a refactor would fit it cleanly, say so.
- Generated reference docs regenerated, and any internals or development page
  the change makes wrong is updated.

**Scope**
- Nothing unrelated to the stated change: no stray files, debug output,
  commented-out code or formatting churn.
- The commit message follows
  [Contributing](../../../CONTRIBUTING.md#commit-messages) and matches the
  branch's type.

For a rendering or performance change, `cargo xtask ab` compares the frames and
times with the base on a machine with a GPU and a display, and `cargo xtask
noise` checks that a still scene holds still.

Run the tests or checks that bear on a doubt when that settles it faster than
reading; `cargo xtask ci <step>` runs one CI step alone. Do not run the whole
lane as a matter of routine.

## 3. Report

Lead with the verdict.

- **Clean**: one line saying so, plus anything you checked that a reader
  might otherwise wonder about.
- **Fixes needed**: a numbered list. Each item names the file and line, says
  what is wrong and why it matters, and suggests the fix. Order by severity:
  bugs, then rule breaks, then smaller points. Say how likely each problem is
  to happen, so that a rare one is easier to move to a follow-up. Mark an item
  "optional" when it is a judgment call rather than a defect.

With either verdict, say what you ran and what you only read.

Report only real problems. Leave out style preferences the rules do not
state, and problems that existed before the change unless the change makes
them worse.
