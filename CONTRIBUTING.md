# Contributing to Concinnity

Thanks for your interest in Concinnity! Bug reports, ideas, documentation fixes
and code are all welcome. This guide covers how to report a problem, how to set
up a checkout, and what a pull request needs before it can merge.

## Ways to contribute

- **Report a bug** you hit while building or running an app.
- **Suggest a feature** or a better way to do something the engine already
  does.
- **Improve the docs**, from a typo to a missing tutorial.
- **Send a pull request** that fixes a bug or adds a feature.

Bugs and ideas go in
[GitHub issues](https://github.com/concinnitygg/concinnity/issues). Search the
open issues first, since someone may have reported it already.

### Not sure how to contribute?

Making something faster is a good place to start. [Set up a
checkout](#getting-set-up), open it in an AI coding agent, and ask it to run the
[`dev-optimize` skill](.agents/skills/dev-optimize/SKILL.md) on a part of the
engine that interests you.

## Reporting a bug

A good report lets someone else see the bug on their own machine. Include:

- the output of `cn version`;
- your operating system, GPU and graphics backend (Metal, DirectX 12, Vulkan
  or WebGPU);
- the smallest `.jsonl` app that shows the problem, or the steps to make one;
- what you expected to happen and what happened instead, with any error output
  and a screenshot if the problem is visual.

## Proposing a change

For a small fix, open a pull request directly. For a new feature, a new asset
type, or anything that changes how the engine is put together, open an issue
first to agree on the design. The engine is pre-1.0 and keeps no backward
compatibility, so a large refactor is welcome when it makes the design right,
but it is much easier to land when it has been discussed.

The [technical specification](docs/internals/spec/README.md) describes the design, and
[internals](docs/internals/README.md) describes how the code is organized and
which page to read before changing each part.

## Getting set up

You need [Rust](https://rustup.rs) 1.100 or newer and your platform's build
tools. Install the
[platform prerequisites](docs/development/building.md#platform-prerequisites)
first: on Windows, some of them must be in place before you clone. Then clone
the repository and fetch the pinned third-party binaries, chiefly the `dxc`
shader compiler:

```sh
git clone https://github.com/concinnitygg/concinnity.git
cd concinnity
cargo run -- vendor
```

[Building](docs/development/building.md) also covers the graphics backends
each platform builds and the everyday commands.

## Making a change

1. Create a branch named `<type>/<topic>`, such as `fix/shadow-acne`, where
   the type is one of the [commit types](#commit-messages).
2. Follow the [guidelines](docs/development/guidelines.md). The ones that
   catch people most often: no allocation on the per-frame path, no panics in
   runtime code, and en-US spelling and ASCII text throughout.
3. Add tests for new behavior, as [Testing](docs/development/testing.md)
   describes.
4. If you changed an asset's fields or rustdoc, a `cn` command's help, or an
   API verb, regenerate the reference docs with `cargo xtask docs`. Never edit
   the generated pages under `docs/user/` by hand.
5. Update any page under `docs/internals/` or `docs/development/` that your
   change makes wrong.
6. Run the checks CI runs:

   ```sh
   cargo xtask ci
   ```

   It checks formatting, lints and Markdown links, runs the tests and doctests,
   and checks the reference docs, along with `cargo deny` and the web apps when
   those changed.
   [Building](docs/development/building.md#before-a-change-is-done) lists every
   step. A change to hand-written Markdown alone only needs
   `cargo xtask ci links`.

## Commit messages

Every commit subject and pull request title uses
[Conventional Commits](https://www.conventionalcommits.org/):
`<type>(<scope>): <summary>`.

- **Type**: one of `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`,
  `ci`, `chore`. It matches the branch, which is named `<type>/<topic>`.
- **Scope**: optional. The crate or app touched, without the `concinnity-`
  prefix (`cli`, `engine`, `device`, `cook`, `web`, `marketing`), or a platform
  or backend when the change is confined to one (`macos`, `vulkan`). Leave it
  out when the change spans several areas.
- **Summary**: lowercase, imperative, no trailing period, and about 72
  characters for the whole subject at most.

For example `feat(marketing): add a privacy policy page` or
`fix(cli): harden cn update against interrupted swaps`.

A body, if any, follows a blank line and may use bullet points.

## Pull requests

- Keep each pull request to one change. Split unrelated fixes into their own.
- Say what the change does and why, and link the issue it closes.
- Note anything a reviewer can't see from the diff, such as a platform you
  could not test on.
- CI runs on macOS, Linux and Windows and must pass before a merge. If it
  fails on a platform you don't have, say so and a maintainer can help.

A maintainer reviews every pull request and may ask for changes before it
merges.

## Working with coding agents

The engine is built to be driven by AI agents, and many changes to it are made
with one. [AGENTS.md](AGENTS.md) gives an agent the project's rules, and the
`dev-*` skills under `.agents/skills/` hold the shared procedures for working
on the engine, such as reviewing and shipping a change. Whoever opens a pull
request is responsible for it, however it was written.

## License

Concinnity is released under the [MIT License](LICENSE). By contributing, you
agree that your contributions are licensed under the same terms.
