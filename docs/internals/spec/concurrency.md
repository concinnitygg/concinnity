# 23. Concurrency and threading

## 23.1 Threads

| Thread              | Role          | Owns                                                                                       |
| ------------------- | ------------- | ------------------------------------------------------------------------------------------ |
| Main                | Frame         | The window, OS event pumps, the GPU backend, frame submission, swapchain recreation.       |
| Sim                 | Frame         | Frame pacer, fixed-tick clock, world step. Present only in the pipelined driver.           |
| Job workers         | Frame worker  | The shared job pool, sized from the thread budget.                                         |
| Streaming workers   | Background    | Payload fetch and decode, one set per streaming pool.                                      |
| World shader build  | Background    | Compiling world shader pipelines off the frame path.                                       |
| Audio decode        | Background    | Clip decode, so a decode never blocks the mixer.                                           |
| Settings writer     | Background    | Persisting the settings file.                                                              |
| Dev tooling         | Background    | API transports, file watchers (dev sessions only).                                         |

## 23.2 Thread roles and priority

Every engine thread declares a role, which the host maps to the platform's
scheduling controls:

| Platform     | Frame threads                                                 | Background threads             |
| ------------ | ------------------------------------------------------------- | ------------------------------ |
| macOS, iOS   | User-interactive QoS                                          | Utility QoS                    |
| Windows      | Above-normal priority, exempt from power throttling           | Normal priority, efficiency mode |
| Linux        | No change                                                     | No change                      |

`AppConfig.frame_priority` chooses whether the frame threads are raised on
Windows: `normal` (none raised) or `all_threads` (main, sim, and job workers; the
default). A refused request is logged once and otherwise ignored.

## 23.3 The job pool

Systems run in table order, each with exclusive access to the world. The job pool
lets a single system fan its own data-parallel work (pose sampling, behavior
evaluation, physics, transform propagation, pass recording) across workers and
join before its step returns; it does not run whole systems concurrently. The pool
is dedicated rather than global, so worker count, names, and priority are
controlled. Trivial inputs run inline, and fan-outs whose cost is measured (such
as behavior evaluation) go wide only when the previous tick's measured work says
it pays.

## 23.4 Determinism

1. **Serial and parallel modes produce identical world state.** Conflicting
   systems keep table order, and fan-out applies only to independent work.
2. **Iteration order is stable.** Indexes that feed cross-frame decisions use
   ordered maps, so a rebuild produces the same order.
3. **Simulation is reproducible.** With a fixed frame rate, physics, particles,
   behaviors, and camera tracks are bit-identical across launches and worker
   counts.

## 23.5 Shutdown

One cancellation token is shared by every subsystem. An interrupt signal cancels
it, as does a window close, a stopping system, or a fatal render error. In the
pipelined driver whichever half ends first cancels the token, the other exits at
its next check, and a blocked send errors when its receiver drops.

Teardown waits for in-flight GPU frames, except after a device loss, when the
queue can never signal; the submission outcome carries that distinction.
