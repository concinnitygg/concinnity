# Checks, failures and limits

## Check and cook, per task

When a worker calls `done`, the server checks the project and cooks its
applications, on a thread of its own and for one task at a time, while the other
workers carry on. Cooking after each task is what lets an error reach the worker
that caused it.

This happens only when the task or an earlier one of the prompt changed a file
an application may build from: any file in the assets folder, any `.jsonl` file
(`area::builds`), or a file an application's entries name, such as a story, a
shader or a picture (`used::sources`). Any other change, such as to code or
docs, is checked by nobody but its worker.

### Whose problem it is

`check::route` sorts what the check finds, by who wrote the line:

- **In a line the task wrote**, even if it was there before the prompt: back to
  the worker as its next message, at most twice; then the task fails.
- **In a line another running task wrote** (`theirs`): to nobody. This task
  waits, so a line another task has half done fails no task but its own.
- **There before the prompt, in a line no task wrote**: to nobody. It is noted
  as `elsewhere`.
- **In what a failed task changed**, until the rest is planned again: to nobody.
  It is noted as `elsewhere`, for the next plan.
- **With no file named**: to the task only when it is new, the task wrote and no
  other task runs; otherwise a new one is handled as any other, below, so two
  tasks never wait on each other for it.
- **A file in an area that no application includes**: like the first kind, to
  the task that made it, or once that is over to one that wrote there. One a
  done task made is also sent once to the task checked, whose change may have
  taken its `Include` out.
- **Any other**: noted as `elsewhere`, and sent to the task once, in case its
  change caused it or it can mend it.

Files no application includes (`used.rs`), such as the areas of a deleted one,
may lack what they need and are never cooked. Their areas are named as `unused`
and their problems left out, unless a task of the prompt wrote there. A file an
application included when the task began goes back to it once, in case its
change took the `Include` out. While an `Include` does not resolve, or a file at
the top does not parse, every file counts as used.

Who wrote a line is told by its text (`lines.rs`). Each write notes as the
task's the lines that were not in the file before, so a line it leaves as it was
stays whose it was, though it writes the whole file. One the person writes is no
task's. A problem with a file and no line is that of the task that last changed
the file, unless it was there before the prompt. A check during which a task's
file changes is made again, up to five times (`check::settled`).

The same problem in several assets of one type in a file is shown as one line,
to the agent and the page alike (`problem.rs`):
`coins.jsonl:21-40: Behavior 'coin' and 19 more: ...`. Counts such as
`elsewhere_count` still count each.

### Waiting for another task

A task whose own check is clean while another running task has problems waits
uncooked. It is checked again when another task ends, or when a check of one
ends other than by waiting too. When every running task waits on another, none
can cook, so each ends as clean without a cook.

### The cook

After a clean check with nothing left `elsewhere`, the server cooks each
application with a child `cn cook`, using the cook's payload cache.

A cook error names no file of its own, though a shader's names its file and
line. It goes back whole, within the same retries, to the first of these that
applies:

1. the running task that wrote the source file it names, such as a picture;
2. the running task that wrote the line of the asset it names;
3. when no task wrote that line, a running task that wrote in the area its id is
   in (`<area>.`);
4. the task just checked.

Two kinds go to no task, and only when no running task wrote the source file. An
error in an asset whose line no task wrote, in a file [changed past the server's
writes](commands.md#files-commands-change), shows on the prompt, and the task
just checked is told of it once. One in an area a failed task wrote in is noted
as `elsewhere` when it would otherwise reach the last of the list.

A cook that runs for 15 minutes is ended and fails the task. A Stop ends it, and
so does the end of the server, however that comes: the server holds the cook's
stdin open, and once that closes the cook ends itself and all it started. On
Linux it first undoes the kernel's kill that guards every child
(`PR_SET_PDEATHSIG`), which would end it alone and leave its shader compilers
running.

### The last look

What a prompt shows of the project once it is over, its `elsewhere` and
`unused`, always describes the project as the prompt left it. When something was
written since the last check that passed, or none did, the server checks the
project once more after the last agent is gone, and cooks it when the check is
clean (`looks_last` in `runner/checks.rs`). The prompt shows as checking until
then. What it finds is only shown: no task is sent it. A prompt that changed no
file an application may build from gets no last look.

A Stop skips or ends this look, and the prompt then says nothing of the project
unless its last check still holds. A server that stops during it leaves the
prompt cut short.

## When a task fails

A task fails when its check still fails after its retries, its cook fails, its
agent exits or cannot start, or the prompt reaches its token limit. What it
changed stays: the server never puts a file back by itself, and only the
prompt's Undo does.

After a failure no new task starts. Once the running ones have finished, a new
planner starts, with the first one's brief and a fresh outline. It is told:

- the request, the look and the user's latest answers;
- what each finished task did, changed, decided and left unsolved;
- every failed task, with why and the files it changed;
- the problems the prompt has left in the project (`check::left_by`);
- each task not run, with its brief and files.

What the first planner read and reasoned is not carried over. The new plan's
tasks replace the ones not run, or an `answer` with no tasks ends the prompt
failed. A prompt replans at most twice, then fails. The token limit is not
planned around: the prompt fails at once.

## Token limit and stopping

`agent_token_limit` is per prompt, unset by default for no limit, and read only
from the person's own settings, not a project's. It counts tokens and not money,
since prices differ by provider, model and plan.

What counts is the input a model read afresh plus the output it wrote. Input
read back from a provider's cache is left out: every turn reads the whole
conversation that way, and it would swamp the count.

- **Claude Code** reports usage on each assistant message, counted once per
  message id. A message can tell its output short while it streams, so the
  result line's `modelUsage` settles the total at the end of each turn.
- **Codex** reports a running total (`thread/tokenUsage/updated`).

The server sums every agent's count at each report, so in the middle of a turn
too, and at the limit it fails the prompt, kills its agents and skips the tasks
not run. Agents have no cap of their own. None starts when fewer than 10,000
tokens are left; the prompt fails for its limit instead.

Stop kills every live process of the prompt at once and ends a cook in progress.
The running tasks are marked stopped and those not run skipped. What the tasks
changed stays.
