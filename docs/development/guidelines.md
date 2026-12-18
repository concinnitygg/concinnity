# Guidelines

How code in this repository is written. Area-specific rules live with their
area in [internals](../internals/README.md); these apply everywhere.

## Design

- Build features into the architecture instead of bolting them on. If a
  feature only fits cleanly after a refactor, propose the refactor first.
- The project is pre-1.0 and keeps no backward compatibility. Formats, APIs
  and module layouts change freely when the design calls for it, and large
  refactors are welcome when they make the design right.
- Keep the crate layering in [Crates](../internals/crates.md). Platform and
  vendor code stays behind the device facade.
- When a better design exists than the one asked for, raise it with the
  maintainer and agree on it before writing the code.

## Code structure

- Break code into small, logical, unit-testable pieces and small files. Keep
  a function under about 100 lines.
- Keep visibility narrow: private by default, `pub(crate)` only where another
  module uses it, `pub` only for the crate's real surface.
- Prefer one shared implementation over near-copies. Fold duplicates together
  in code you are changing, or propose it when they sit elsewhere.
- Name and describe code for what it does, never for where it sits in a plan,
  roadmap or design doc.

## Runtime code

Code that runs in an app, as opposed to tests, the cook or dev tools:

- **No per-frame allocation.** Size buffers at init or on change, and reuse
  them. Allocation on the frame path shows up as hitches and is hard to find
  later.
- **No panics.** Return an error, skip the work, or clamp the value. A panic
  that seems truly necessary needs the maintainer's agreement first.
- **Bounded work per tick.** Every `loop`, `while` and recursion that runs
  each tick ends within a bound you can name: a constant, the length of a
  collection the engine sized, or an explicit budget. A bound that comes from
  an asset (a count, an interval, a nesting depth) is capped by the cook and
  checked again at load. Recurse only under such a cap; otherwise use an
  explicit stack.
- **Checked invariants.** Check what the compiler can with
  `const _: () = assert!(...)`. Check the rest with `debug_assert!`, and
  handle a failure in release by skipping, clamping or returning an error.
  A plain `assert!` is a panic.
- **No new environment variables** without the maintainer's approval.
  Configuration belongs in assets, settings, or launch arguments.
- **Decode defensively.** A blob is bytes the process did not produce. Use
  bounds-checked readers and checked arithmetic. The cook's rule for source
  files is in [Cook](../internals/cook.md#rules).

## Rust

- Code builds, passes tests, and lints with no warnings.
- Answer a clippy warning by fixing its cause. For `too_many_arguments`, add an
  argument struct or split the function rather than allowing the lint.
- An `#[allow]` or `#[expect]` meant to be temporary carries a comment saying
  what has to happen before it can go.
- Every `unsafe` block has a `// SAFETY:` comment above it explaining why it is
  sound, per the
  [standard library's policy](https://std-dev-guide.rust-lang.org/policy/safety-comments.html).
- Rustdoc examples are compiled doctests in every crate. An example uses only
  paths its own crate can reach, behind hidden `# use` lines where needed.
  Never disable doctests for a crate.

## Text

These apply to identifiers, comments, rustdoc, CLI help and docs.

- **en-US spelling**: `color`, `serialize`, `normalize`, `center`, `gray`,
  `catalog`, `behavior`, `meter`. It is the spelling serde, the graphics APIs
  and crates.io already use, so it is the only one that can be consistent.
- **ASCII** in new and changed text. Write `->` rather than an arrow, `x` rather
  than a multiplication sign, `+/-`, `--` or a comma rather than a dash, and
  straight quotes. ASCII types on any keyboard, greps reliably, renders the same
  in every terminal and editor, and cannot hide lookalikes such as a minus sign
  that is not a hyphen. Non-ASCII belongs only in string literals that are real
  output or test data, such as a terminal spinner's glyphs or a Unicode test
  input, written as `\u{...}` escapes where that stays readable. Older code
  still has non-ASCII in comments and rustdoc; leave it unless you are editing
  those lines.
- **Short.** A comment or doc says what a thing does, not every case it covers
  or how it works; the details belong in the code. A workaround for an
  outside bug (a driver, an SDK, the OS) gets a sentence or two and a link to
  the upstream issue. If it needs more than that, the code is probably wrong.
- **Plain.** No decorative divider lines, banners or emoji in comments.

## Docs

- Asset rustdoc is the published asset reference, read by people and agents.
  Describe the asset itself. Dev-tool behavior (`cn run`, hot reload, API
  verbs) belongs in that tool's docs.
- Keep agent-specific wording out of the asset docs.
- Regenerate the reference docs after any change they are built from (see
  [Building](building.md#generated-docs)).
- When a change alters what a page in `docs/internals/` or `docs/development/`
  says, update the page in the same change.
