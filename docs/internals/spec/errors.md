# 24. Error handling

The engine draws a line between _bugs_ and _bad input_. A bug is a crash. Bad
input (a corrupt file, a missing asset, a GPU that stopped responding) is a typed
error that some layer is responsible for handling. Production code does not crash
on bad input.

## 24.1 Decode boundary

Compiled payloads and source files are decoded through bounds-checked primitives.
Two failure modes are covered that ordinary slicing would not catch:

1. **Running off the end of the buffer.** A sequential reader returns a result
   from every accessor, so a decoder cannot read past its input whatever lengths
   the input declares.
2. **Size arithmetic that overflows before it is compared.** A
   `width * height * 4` that wraps produces a small product that passes the length
   check. Checked-product and checked-sum helpers cover this.

## 24.2 Error classes

Every fallible seam returns an error whose variants are what that seam can fail
with, and wrappers keep their cause rather than flattening it.

| Seam                 | Classes                                                                                                                                  |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Blob parse           | Too short, bad magic, schema mismatch, truncated metadata, decode failure, trailing metadata. The file-reading caller adds the path and I/O cause. |
| Record decode        | Unknown component, unknown resource kind, not stored, decode failure naming the component.                                              |
| Payload read         | No payloads, no such blob, released, out of bounds, load failure.                                                                       |
| World                | Duplicate system name, already started, repeated engine defaults, bake failure, render unavailable, plus the three above.             |
| Authoring            | Unknown type, not authorable, not a component, invalid args (with the parser's report of what it found), encode failure.              |
| Program compile      | Every rejected entry with the compiler's output and located diagnostics, each reported once, naming the author's file and line.       |
| Render               | See below.                                                                                                                               |

**Render errors** are the backend boundary's vocabulary. Backends map native
failure codes into these classes at the detection site, and the frame loop
dispatches recovery on the class:

| Class                  | Meaning                                                                                                  |
| ---------------------- | -------------------------------------------------------------------------------------------------------- |
| Device lost            | No further GPU work can succeed. Reason: removed, reset, hung, surface lost, unknown.                    |
| Out of device memory   | A GPU allocation failed for lack of device memory.                                                       |
| Swapchain out of date  | The swapchain no longer matches the surface; the frame did not present. Transient.                       |
| Shader compile         | A shader failed to compile or link into a pipeline.                                                      |
| Other                  | Unclassified, carrying the original message.                                                             |

## 24.3 Startup failure

| Class            | Condition                               | User message                             | Log line                                                          |
| ---------------- | --------------------------------------- | ---------------------------------------- | ----------------------------------------------------------------- |
| Missing data     | The primary blob's path does not exist. | "Failed to find the data blob: `<path>`" | "no cooked data at `<path>`, run `cn cook` first" |
| Unreadable data  | The path exists but the load failed.    | "Failed to read the data blob: `<path>`" | "cooked data at `<path>` failed to load: `<status>`"      |
| No renderer      | Content that draws, and no backend or GPU. | "This app could not start its renderer." with the cause | "failed to start app: the renderer could not start: `<cause>`" |

Both messages name the path, because the path is the actionable part. Failures
are always logged, and also shown on screen when a window can be stood up, so a
double-clicked app says something rather than exiting silently. The error screen
is a window and a quit button using an embedded font, with no world or cooked
content. When no window can be created, the log line is repeated on stderr.

The developer path returns success after reporting (the run is over, not broken).
The shipped player exits non-zero.

A renderer that cannot be built is reported the same way, naming the driver as
the usual fix: the run already resolved to windowed ([10.1](execution-model.md#101-windowed-or-headless)), so the machine has a
GPU that refused rather than none.

## 24.4 Frame failure policy

Each render error class resolves to an action, with consecutive failures bounded
per class. Any successful frame resets every streak.

| Class                       | Action                                   | Bound           |
| --------------------------- | ---------------------------------------- | --------------- |
| Device lost                 | Stop without draining.                   | Immediate       |
| Swapchain out of date       | Skip the frame.                          | 120 consecutive |
| Out of device memory        | Skip the frame, publish memory pressure. | 5 consecutive   |
| Shader compile, other       | Skip the frame.                          | 3 consecutive   |

The backend recreates the swapchain itself, so one skip normally suffices; two
seconds of failures means recreation is not converging. Out-of-memory gets five
frames for the pressure signal to reach a consumer that can free something.
Exhausting a bound escalates to a controlled stop naming the class. Failures are
logged at the first of a streak and at escalation only.

Device loss skips every drain and writes a crash-style report, so a device loss on
another machine leaves the same local evidence as a crash.

## 24.5 Recorded op failures

An op the backend refuses does not fail the frame. It returns as a failure entry,
is applied to the world one tick later, and rolls back the speculative state (a
slot allocation, a residency mark) at the top of the next step.

## 24.6 Cook errors

The cook collects errors rather than failing at the first, so one invocation
reports every problem. Non-fatal products degrade rather than fail.
