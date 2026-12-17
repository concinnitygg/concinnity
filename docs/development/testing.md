# Testing

How the workspace's tests run and what a test must be.

## Lanes

Tests run under [nextest](https://nexte.st), configured in
`.config/nextest.toml`. A plain `cargo test` fails the tests that claim
process-global state, because they rely on nextest's process per test.

| Lane      | Command                                                  | Runs                                              |
| --------- | -------------------------------------------------------- | ------------------------------------------------- |
| Default   | `cargo nextest run --workspace`                          | Unit and integration tests, suites excluded.      |
| Suites    | `cargo nextest run --workspace --profile suites`         | Suite targets, one at a time.                     |
| Doctests  | `cargo test --doc --workspace`                           | Every rust example in rustdoc, in every crate.    |

`cargo xtask ci test suites doctest` runs all three with `--locked
--all-features`, as CI does.
The other checks a change must pass are in
[Building](building.md#before-a-change-is-done).

A test whose name ends in `_on_gpu` lands in the `gpu` test group, which runs
at most two at a time. It takes the GPU through `concinnity_testing::gpu_lease`,
which also checks that nextest placed it in that group.

## The testing crate

`concinnity-testing` is a dev-dependency every crate can take. Use it rather
than rolling your own:

| Item                         | For                                                                                    |
| ---------------------------- | -------------------------------------------------------------------------------------- |
| `TempTree`                   | Every path a test writes, under a directory that deletes itself.                       |
| `fixtures`                   | Synthetic asset bytes, so a test needs no checked-in binary.                           |
| `own_process`, `TempCwd`     | Claiming process-global state (the working directory, globals) for one test.          |
| `gpu_lease`                  | The one lease on the GPU for a test that opens a device.                               |
| `suite`                      | One process that builds a fixture once and runs named cases against it.               |
| `eventually`                 | Waiting on another thread's work with a bound, so a hang fails instead of stalling.   |
| `quietest_allocs`            | Pinning a step's heap allocations while other tests allocate in parallel.             |

## What a test is for

A test earns its place by checking behavior no other test checks: a branch,
an error path, an edge case, an invariant, or a bug that came back once.
Line coverage, which CI measures with `cargo llvm-cov` and reports to
Codecov, is the signal for where that behavior is missing.

Before adding a test, look for one that already exercises the code. If one
does, add a case to it rather than a new test. Leave out tests that:

- repeat a checked path with more inputs of the same kind;
- restate the implementation, so any change to the code means changing the test;
- check a derive, a trivial getter, or the standard library;
- only check that something runs without crashing (no smoke tests);
- guard against one specific pattern in the source instead of testing behavior.

Fewer, sharper tests are better than many shallow ones. The tests under
[Tests the rules call for](#tests-the-rules-call-for) are deliberate
exceptions: they pin a contract (a GPU layout, an allocation count) that line
coverage cannot see.

## What a test must be

- **Hermetic.** A result never depends on the machine. No files outside the
  source tree, no home directory, no installed tools or releases, no
  environment variables, no dependence on where the test binary sits, not even
  behind `#[ignore]` or a skip-if-absent check. Pass paths and values into the
  code under test and point them at a `TempTree` or a fixture built in the
  test. A test that cannot be made hermetic should not exist. Two machine
  dependencies are sanctioned: the GPU, taken through `gpu_lease` in an
  `_on_gpu` test, and the tools `cargo run -- vendor` pins into `vendor/`.
- **Specific.** Assert the behavior under test, with a failure message that
  says what went wrong.
- **Close to the code.** New behavior comes with unit tests in the same crate,
  usually in a `tests` module or a sibling `*_tests.rs` file. Code under
  `examples/` needs none.
- **Bounded.** Anything that waits on another thread waits with a bound
  (`eventually`).

## Tests the rules call for

- A `repr(C)` struct shared with a shader gets a layout test (see
  [Rendering](../internals/rendering.md#rules)).
- A per-frame path that must not allocate can pin that with `quietest_allocs`.
- A fixed bug gets a test that fails without the fix, even on a covered line,
  when a hermetic test can reproduce it.
