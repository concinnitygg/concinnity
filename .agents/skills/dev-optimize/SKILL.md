---
name: dev-optimize
description: >
  Look through one area of the Concinnity engine for ways to make it faster or
  lighter, test the likely ones with small focused measurements, and return a
  short ranked plan. Use when asked to optimize or speed up a crate, system or
  render pass, or to look for performance debt. It plans only: it leaves no
  code changed and opens no PR. Not for reviewing a change (see dev-review).
---

# Find what is worth optimizing

Read first, measure second. Reading is cheap and says what to measure; a
measurement is for one question that reading cannot settle. Do not start with
a benchmark of the whole engine.

The goal is an area with nothing left worth optimizing, and each run should
bring it closer. "Nothing worth doing here" is the result to aim for, but it
has to be earned: say it because the hot paths were read and the suspects were
tested, not because the search stopped early. Never pad the plan to avoid it.

## 1. Pick one area

A crate, module, system or render pass. If none was named, take one that runs
every frame over many items, and say why you chose it. Stay in it: note a
problem elsewhere in one line and move on.

Read the [internals](../../../docs/internals/README.md) page for the area and
the [runtime code rules](../../../docs/development/guidelines.md#runtime-code).

## 2. Look

Start at what calls the code: every frame, every tick, on a change, at load,
or in the cook. Then follow the path that runs most often over the most items.
Look for:

- **Repeated work**: recomputed each frame when its inputs rarely change, or
  computed at run time when the cook could have.
- **Work that grows with the wrong thing**: a scan of everything to find a
  few, nested loops over the same items, a lookup inside a loop.
- **Memory**: allocation on the frame path, copies and clones nothing needs,
  large records read for one field, pointer chasing, hashing where an index
  would do.
- **Waiting**: serial work over independent items, locks on a hot path, jobs
  too small to pay for handing them out, and the CPU waiting on the GPU, even
  if rarely: one stall is a visible hitch.
- **GPU**: passes, draws, uploads, barriers or targets a frame could do
  without, and work at a higher resolution or precision than it shows.
- **Load and cook**: the same file read, decoded or compiled twice.

Tech debt counts when it costs speed, memory, load time or cook time.

Before blaming one graphics backend, read how the others do the same thing.
When they differ, the difference is the first suspect.

Write down each suspect as the file and line, how often it runs, over how many
items in a demanding world, and what would replace it. Then estimate: items
times 1 to 10 ns each, against the frame time. Drop one now if that or the
code settles it: it runs once, over a handful of items, or a gate already
skips it, and it cannot stall a frame. Keep up to five.

## 3. Test each suspect

Before running anything, write what the test asks and what result would drop
the suspect. Take the first of these that can answer it, and stop once it has:

1. **A benchmark that exists.** The CPU ones are ignored tests beside the code
   they time, in `bench.rs`, `*_bench.rs` or a `bench/` folder. End the
   command below with `-- --ignored --list` instead to print their names, then
   run one by name; most print the time and allocations per item:

   ```sh
   cargo test -p <crate> --lib \
       --config 'profile.quick.inherits="release"' \
       --config 'profile.quick.lto=false' \
       --config 'profile.quick.codegen-units=16' --profile quick \
       -- --ignored --nocapture --test-threads=1 <name>
   ```

   The `quick` profile skips the link-time optimization that makes every
   `--release` rebuild take minutes. Use `--release` in place of those four
   flags only for a close call.
2. **A throwaway benchmark** of the one function, with today's code beside the
   replacement on the same data. Copy the shape of a neighboring benchmark,
   which uses `concinnity_core::bench`. Use a realistic item count, and a
   second one when the question is how the cost grows. Write all of them
   before building, so that they share one build.
3. **One short run of a world that uses the area**, for its share of a real
   frame. That share is the most any fix can save, so it drops a suspect fast.
   `crates/concinnity/examples/planet/planet.jsonl` is the usual one:

   ```sh
   cargo run \
       --config 'profile.quick.inherits="release"' \
       --config 'profile.quick.lto=false' \
       --config 'profile.quick.codegen-units=16' --profile quick \
       -- bench -f <world.jsonl> --background --no-vsync --limit-fps 0 \
       --stop-at 10 --state-dir target/optimize/state \
       --report target/optimize/report.json
   ```

   For each phase, the report gives the mean time of every GPU pass that ran,
   but only the six largest CPU costs, each at least 1% of the CPU work. One
   it leaves out is not free: it is under 1%, or smaller than the six listed.
   It breaks down the slowest frames too, which is where a rare stall shows.
   For a pass, a second run with its effect off (`cn bench --help` lists the
   flags and the `--hide-pass` names) and another `--report` file gives what it
   really costs. When neither turns the pass off, skip it with a throwaway
   patch. On Metal a pass's own time can read high, so trust the difference
   between whole frames. If no world uses the area, copy one to a scratch
   folder and add what is missing.
4. **`cargo xtask ab`**, for a prototype whose effect only a whole frame can
   show. It is the slowest. [Capturing and
   comparing](../../../docs/development/building.md#capturing-and-comparing)
   says how to read it.

3 and 4 need a GPU and a display; without them, mark GPU suspects untested.
Run timings one at a time on a machine that is otherwise quiet. For a small
difference, alternate at least three short runs of each side. Compare a saved
frame of a prototype with today's. Do not run the test suites: nothing is
changing.

A change to shared code should help overall, so test it on every backend it
reaches. For a problem on one backend, test moving it to the structure the
others already use before patching it in place: that can fix the cost and
remove the drift at once.

A fast function in a benchmark may still not matter in a frame. Turn per-item
costs into time per frame at a realistic count before keeping a suspect.

Before saying nothing is worth doing, check that the benchmarks and reports you
relied on could have shown the cost you were looking for. If one could not, the
missing metric is the finding: put improving that benchmark or report in the
plan.

Take out every throwaway benchmark and prototype, and check that `git status`
is as you found it.

## 4. Report the plan

Lead with the answer: how many changes are worth making, or that nothing is
left worth doing, with what was read and tested to show it. Then at most five,
most valuable first, each small enough for one PR:

- **What**: the file and line, and the change.
- **Cost today**: the measured number, what it was measured on, and its share
  of a frame, a load or a cook.
- **Gain**: what the test showed, or an estimate marked as one.
- **Proof**: the one command that will show it worked.
- **Risk**: the size of the change, which backends it touches, and whether
  behavior or the picture changes.
- **Backends**, when only one has the problem: whether the change moves it to
  what the others do or patches it in place, and why. Do not widen the drift
  without a measured reason.

After those, list suspects you could not test, marked as guesses, and one line
for each one you dropped with the reason. Say which machine and graphics API
the numbers came from, and list the backends you did not measure as untested.

Stop there. The maintainer picks what goes ahead.
