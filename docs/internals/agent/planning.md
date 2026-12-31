# Planning

## The coordinator and one worker

The coordinator is told the application's earlier requests in short
(`past::worker`) and the project's parts (`outline::parts`): its applications,
areas and up to 50 other asset files, with no ids. Its system text is
`coordinator.md`. It may `read` a file to answer a question; finding out what a
change needs is the planner's job. It ends each turn with one call:

- `reply`: nothing to build. The prompt ends done with the text as its reply.
- `fix`: a change one worker makes: any change to the project's code, docs or
  configuration, whatever its size, or a small change to what an application
  has. It takes a `title`, a `brief`, the `files` or folders expected to change,
  and `docs`. One that breaks a rule of a plan or names a file outside the
  project is refused. The server runs it as the prompt's only task, with a
  **fixer**: a worker with one more tool, `hand_back`.
- `to_planner`: anything else, with an optional `note` for the planner.

A fixer that finds the request needs more than one worker calls `hand_back` with
why. The server stops it and fails its task (`Run::hand_back`), and the planner
starts as after [any failed task](checks.md#when-a-task-fails), except that its
plan is the prompt's first and not a replan. A fix that fails on its own counts
as the prompt's first plan. The page shows a handed fix as passed to the
planner, not as failed.

## The plan

`plan` takes the whole plan in one call: either no tasks and an `answer`, or
`tasks`, each with a `title` (at most 60 characters), a `brief` for its worker,
the `files` it is expected to change, the `docs` pages its worker needs, and
`after`. Beside them it may carry a `direction`, the look every task keeps to
(at most 2000 characters), and `polish`, which asks for the polish task.
`plan::check` takes or refuses it whole, with why, so the planner fixes it
within the same turn:

- at most 50 tasks, each with a title and a brief;
- `after` names only earlier tasks, by number from 1, so the listed order can
  run;
- each docs page exists.

A task's `files` reserve nothing. The other workers are told them so each knows
who works where, and two tasks may name the same one ([Files several tasks
change](writes.md#files-several-tasks-change)).

The skill (`skill/SKILL.md`) guides what goes in a plan:

- **`after`** is only for what a brief cannot state. Shared places, sizes and
  heights go in the briefs. An asset or variable that other tasks name goes in a
  small first task, because a name that is not there yet is a problem in the
  file that uses it, whose task cannot fix it. The other case is what only
  finished work shows, such as the height of rolling ground.
- **The default style** is realistic, unless the user names another, the request
  is for something stylized by nature, or the application already has a style. A
  mood changes the light and colors, not the style.
- **The direction** holds the style, palette, light, scale, where each task's
  part stands and what the user first sees. Tasks built at once see nothing of
  each other, so it is what makes their parts belong together. It is given when
  several tasks build what is seen or when the look changes, and always whole,
  as it replaces the one the application has.
- **`polish`** is asked for when several tasks build what is seen.

A planner planning again is told the direction and gives one only to change it.
A polish task asked for once still follows.

## What carries over

### Between a prompt's tasks

A worker sees none of the other agents' work as it happens, so its first message
(`brief::task`) carries, in this order:

- the request, the user's answers so far, and the direction;
- its task;
- each finished task's summary, changed files and unsolved problems, and its
  decisions when this task's `after` names it or an earlier plan ran it, all
  told as reports and not as instructions;
- each task running or still to run, with its expected files;
- the reference pages its task names.

A worker ends its task with `done`: a `summary` for the user, the `decisions`
later work must keep to, and `unsolved`, the problems it saw and did not fix. A
planner planning again and the polish task are told all three of every finished
task. The limits on each are constants at the top of `brief.rs`.

### From one prompt to the next

An application keeps its decisions and its look (`History::decisions` and
`direction`). They come from the prompts about it, or that name no application,
whose changes stand. A failed or stopped prompt counts once it has changed a
file or finished a task; an undone one never does, nor does one from before the
application was started in its file. The look is the latest direction a prompt's
own plan gave, so undoing that prompt brings back the one before.

Where they disagree, a task's own brief wins over the look, a look from the
prompt's own plan wins over older decisions, and those win over an older look.

Agents are also told the application's earlier requests (`past.rs`), whatever
became of them. A later request wins over an earlier one, and the new one over
them all:

- A planner is told each request, the user's answers, what each finished task
  did, and which tasks of a failed or stopped prompt were not finished. The
  latest three also tell the problems left. An undone one is told as taken back.
  The latest three about other applications get a line each.
- A worker is told only the requests and answers, as background, without undone
  ones.

They get at most 24,000 and 8000 characters. What older tasks did is dropped
first, then the requests between the first, which says what the application is,
and the latest.

### The project's own instructions

The planner and every worker get the first of `AGENTS.md` and `CLAUDE.md` found
at the project's top, at the end of their system text (`brief::notes`), cut at
32 KiB. The coordinator does not.

## The polish task

No worker sees the application whole, so a plan may ask for one more task, which
the server adds once every planned task is done (`Prompt::add_polish`). It has a
worker, a check, a cook and a record like any other. Its brief (`brief::POLISH`)
says to look at the application as it starts and from outside, fix the few
things that would most improve what the user sees, and add no feature. It never
calls `ask`, which would hold a finished prompt open.

It never costs the prompt what its tasks did:

- None is added when no task changed a file, or when too few tokens are left to
  start an agent.
- One that fails leaves its changes, and the prompt is still done, with no new
  plan. What it broke shows on the prompt ([The last
  look](checks.md#the-last-look)).
- When the token limit is reached while only it runs, it alone ends.
