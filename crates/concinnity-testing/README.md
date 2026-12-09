# concinnity-testing

Test scaffolding shared by the workspace. A dev-dependency only: nothing here
ships, and `publish = false` keeps it out of a release.

It depends only on `concinnity-core` and `concinnity-engine`, the bottom of
the workspace, so any crate can take it as a dev-dependency without a cycle
and without pulling a std or GPU tier into its graph.

- `TempTree` and `write_into`: every path a test writes, under a directory that
  deletes itself.
- `fixtures`: synthetic PNG, GLB and WAV bytes, built in memory, so a test needs
  no checked-in binary.
- `own_process`: claims process-global state, such as the working directory,
  for one test. cargo-nextest gives every test a process of its own; a second
  test reaching it in one process fails instead of racing. `TempCwd` claims it
  and moves the working directory into a tree that deletes itself.
- `forbid_windows`: arms the tripwire that turns a stray windowed run into a
  panic naming the backend, rather than a hang.
- `shared_cache_dir`: the one thing a test may keep between runs, for a
  content-addressed cache that exists to avoid recompiling.
- `source`: reading the workspace's own sources, for the guard tests that forbid
  a shape which at runtime would hang rather than fail.
