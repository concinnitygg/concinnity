# concinnity-runtime

The std runtime for [Concinnity](https://crates.io/crates/concinnity): the run
loop, the graphics driver, and the audio, gamepad, crash, allocator and file
store adapters that run a compiled world on an operating system.

## Constraints

- Never depends on `concinnity-cook` or any importer.
- Holds no logic that could run without std; that belongs in
  `concinnity-engine`.
