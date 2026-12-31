# Page agent

How a prompt typed on `cn serve`'s page turns into changes to a project: a
coordinator agent reads it first and replies, sends a change straight to one
worker, or passes it to a planner agent, which plans the work; workers carry out
the tasks, several at once where the plan lets them, and the server owns
everything in between. The code is
`concinnity-api/src/agent/`; its `mod.rs` lists the modules. The spec's
[API](spec.md#262-api) section says how `/agent` is reached and guarded, and
the [API reference](../user/api.md#page-agent) lists the agents' tools.

The agents are programs the user installed and signed in to, each a
**provider**: Claude Code (`claude`) and Codex (`codex`) today. The user picks
the provider, its model and how that runs by the prompt bar. The server starts,
feeds and stops them; it runs no model loop of its own. Anything that is not judgment, such as scheduling, write
checks, check and cook, undo, budget and the summary, is server code.

## Modules

| Module     | Does                                                                                           |
| ---------- | ---------------------------------------------------------------------------------------------- |
| `provider` | The agent programs (`PROVIDERS`), and each one's protocol (`Adapter`).                         |
| `process`  | The running program: spawn with the session child's guard, read its output, kill its tree.     |
| `locate`   | Finds a provider's program (its configured path, else `PATH` and its installer's folders).     |
| `files`    | The file tools of every agent, whose program's own are off.                                    |
| `runner`   | One prompt on its own thread: drives its coordinator, planner and workers over one channel.    |
| `prompt`   | The prompt's state as the page sees it (`RunView`), its tasks, replans, summary and spend.     |
| `run`      | One agent's state (`Run`, shown as a `TaskView`): steps, said text, question, files.           |
| `plan`     | The planner's plan, the coordinator's change for one worker, and their checks.                 |
| `brief`    | What each agent is told: system text and first message.                                        |
| `outline`  | The project as the planner is first shown it, and its parts as the coordinator is.             |
| `tools`    | The MCP tools each role is offered at `/agent`, and their handlers.                            |
| `area`     | Area names and folders, and the applications the server starts.                                |
| `scope`    | What any agent may reach and write at all: the project's folder, but for `.git`.               |
| `sandbox`  | Whether a worker's commands run here, and what they may write: the scope, as the sandbox takes it. |
| `watch`    | The child process that starts an agent that runs commands on Unix, and ends all it started once it ends, is stopped or the server ends. |
| `check`    | The server's check and cook after a task, and who each problem goes to.                        |
| `problem`  | A problem a check found, and how a list of them is shown.                                      |
| `used`     | Which asset files the applications use, and which none does.                                    |
| `stage`    | The small world a task is looked at on, and copies of what its areas reference elsewhere.      |
| `look`     | A worker's pictures of its own work, its plays, and the session both run in.                   |
| `sessions` | The host's sessions, called as the page calls them.                                            |
| `writes`   | Every write to the project a prompt makes: compared, noted for its undo, then made.            |
| `lines`    | Who wrote each line of a file, told by its text.                                               |
| `journal`  | Undo, by the files' contents: the record of each prompt's writes, and what was there before.   |
| `past`     | What an application's earlier requests tell a new prompt's agents.                             |
| `history`  | Each project's past prompts, and each application's decisions and look kept from them.         |
| `generated` | The files agents made, and the application each was made for.                                 |

## A prompt, start to end

One prompt is live at a time across the server, in a project folder the server
knows, and never while an upload is going on. What can be told without an agent
is told before one is asked: `agent/status` carries what is wrong with the
settings (`problem`) and with the folder (`refusal`), and whether each program
is found and signed in, so the page says why and holds Send (`blocked` in
`agent.ts`). `agent/prompt` refuses the same cases. A folder with no
application is not one of them: it may be a new project, or one with no
application at all, such as a code repository.

`agent/prompt` takes an optional `app`: the file of the application the prompt
is about, as `apps/list` names it (`arena.jsonl`). It must be an
application directly in the project's folder, spelled as the folder spells it,
or the prompt is refused. The
prompt's `RunView` carries it as `app`, so the page can tell each
application's prompts apart. The server uses that application wherever a
prompt needs one: a task that wrote in no area is looked at in it. Every agent's
system text names its file, from which a worker includes what it makes. A
prompt with no `app` uses the project's only application; in a project with
several it still runs, and its agents tell from the request which one it means.

`agent/prompt` with `new: true`, and no `app`, asks for a new application,
whatever the project already has. Its `RunView` carries `new`. Nothing is made
until the planner's first plan, which carries the application's `title`:
a request that is answered, turned down, stopped or failed before that leaves
the project as it was. A first plan with no title is sent back once, and then
the request's own first words are the title. Before the first task the server
starts the application (`area::start_new`): an `AppConfig` with the title as its
name, alone in a file directly in the project's folder. From then on the prompt is
about that file as if `app` had named it, and its `RunView` carries `app`, and
`new_app`, the text the file was started with.

The file is named by the server alone (`project/app_name.rs`, which names the
one `cn add` starts too): the title in lower case with a dash between words, in
the letters of any alphabet, at most 48 characters cut at a word. One that
Windows keeps for itself gets `-app` at its end, and one with no letter or digit
is `app`. While the name is taken it gets a number, `pong-2.jsonl`. Taken means
that anything directly in the project's folder or its archive has
that name, whatever its ending or case, or that a prompt whose changes are kept
started an application there, though the file is gone, as its undo still needs
it. The title gets a number only when another application, there or archived,
has the same one. The file is created only where there is none, so one that
someone else makes at the same moment is left alone and the next name is tried.

The file is in the prompt's undo record like any other it writes, so
`agent/undo` takes it away. When the prompt ends having written nothing else,
as one stopped before its first task, the server takes the file away itself,
only while it reads as it was started (`NewApp::take_away`), so a file changed
since stays. An optional
`starter`, one line of at most 60 characters and only with `new`, is what the
person picked to start from on the page; the agents are told it as the kind of
application asked for.

1. The server starts the **coordinator**, on the picked model at its lowest
   effort, so the person hears back soon. It [replies, sends the change to one
   worker or passes the prompt on](#the-coordinator-and-one-worker). Only the last
   starts the planner.
2. The server starts the **planner**, on the picked model and effort. Its
   brief is the skill's planner part, the application's [decisions so far and
   earlier requests](#what-carries-over), and an outline of the project
   (`outline.rs`): each application, each area, and per file its entries by
   type and its `$id`s, capped at 200 files and 400 ids. The outline saves the
   reads it would otherwise make. Its first message is the request, with the
   look the application has so far when it has one, and the coordinator's
   note when it left one.
3. The planner picks each task's reference pages from the list of topics,
   opening one only when the plan depends on it, and calls `plan` once, or
   `ask`s the user first. A plan with no tasks carries an `answer`, which ends
   the prompt done with that answer as its summary. A turn that ends with
   neither a plan nor a question fails the prompt, with what the planner said
   as why.
4. The planner ends once its plan is in. The server runs the plan's tasks,
   each with a fresh **worker** (below): each task starts once the tasks its
   `after` names are done and a worker is free, so tasks with nothing between
   them run at once, up to `agent_workers` (default 4, at most 50).
5. When the last task is done, a plan that asked for it is followed by the
   [polish task](#the-polish-task), and then the prompt is done. Its summary
   is the one task's summary, or each task's title and summary, each on its own
   line. Its decisions are the workers', with repeats dropped. Neither the
   coordinator nor the planner has a closing turn.

A task that fails starts a new planner, which may plan again (see
[When a task fails](#when-a-task-fails)).

## Roles and tools

Each agent reaches its tools over MCP at `/agent` with a bearer token the
server makes for that agent as it starts and drops once it ends or its input
is closed (`Passes` in `runner/agents.rs`), so a worker that has finished can
reach nothing, let alone the next task's run. `admits` maps a live token to its
role, its number among the prompt's agents and a worker's task (`Pass`), and
the router serves that pass the tools of its role, each list built once.
`tools/list` and each call are filtered by role, so neither sees the other's
tools, and MCP clients see none of them. A worker's calls act on its own task, so workers
running at once never reach each other's. The runner also numbers each
agent it starts, and drops anything a program that is no longer the live one
still writes.

| Role        | Tools                                                   | File tools                                |
| ----------- | ------------------------------------------------------- | ----------------------------------------- |
| Coordinator | `docs`, `reply`, `fix`, `to_planner`, `ask`             | `read`, `find`, `search`                  |
| Planner     | `docs`, `plan`, `ask`                                   | `read`, `find`, `search`                  |
| Worker      | `docs`, `check`, `look`, `play`, `ask`, `done`          | `read`, `find`, `search`, `write`, `edit`, `delete`, `move` |
| Fixer       | a worker's, and `hand_back`                             | a worker's                                |

An agent program's own file tools are off, so all an agent reads and writes
goes through the server's file tools (`files.rs`), but for what a worker's
commands change ([Commands](#commands)). They reach every
file in the project's folder, hidden ones such as `.env` too, as Claude Code's
and Codex's own do, and nothing outside it, through a link or `..` either
(`Scope::find`, judged by the real path). Nothing in a `.git` folder is ever
written, deleted or moved, though it may be read (`Scope::writable`), and
neither is what cn keeps for itself: the `archive`, `trashing` and
`thumbnails` folders in the project's `.concinnity` folder, and cn's own
per-user folder where it lies in the project. A text
file is read up to 4 MB, and a file with a zero byte early on is no text.
`find` and `search` pass by `.git`, `node_modules`, `target` and
`.concinnity` folders, any folder holding a `CACHEDIR.TAG`, links and the
partial files writes leave, by a fixed list rather than the project's
`.gitignore`, at most 200,000 entries and 32 folders deep. What an agent
checks, looks at, plays and has cooked reads the project as a person's own
build does.
`read` shows a picture as a picture, and ends a long answer in time for the
agent to be shown it, saying which line to read on from. `Role::tools` in
`tools.rs` names each role's tools; the adapter writes the command line from
them.

Each adapter confines its program to the server's tools. Claude runs with
`--restricted` (no web, the user's settings, plugins and hooks ignored), an
empty `--tools` (`Bash` alone for a worker that runs commands), `--strict-mcp-config` with only this server, and
slash commands off. It also adds to its request, unasked, each file a message
names with `@` and what git says of the folder it runs in, so its attachments
are off and it is started in an empty folder among the run's files. Codex runs as `codex app-server`, with a
thread started with a read-only sandbox (the `cn` profile for a worker that
runs commands), no approvals, no web search, its shell (but for that worker),
apps, plugins, memories, skills, agents of its own and other features
off, the user's own MCP servers turned off and only this one on, with its
tools approved ahead, since Codex otherwise refuses each call for want of an
approval. Its token reaches it as this server's `Authorization` header in the
thread's settings, over its input, never on its command line, in a file or in
its environment.

### Commands

A worker or fixer runs commands with its program's own shell: the coordinator
and the planner never do. The user's `agent_sandbox` setting ("Sandbox agent
commands", on by default, in their own settings file alone, since a project's
file must not let what it runs out of the sandbox) says how, and
`sandbox::commands` reads it once per prompt into `Commands` (`root`, `kept`,
`sandboxed`), which every adapter and the instructions take their mode from.

On, commands run in the program's own sandbox, where it starts (the
provider's `sandboxed`, asked once per prompt): Claude Code's needs `socat` and
a `bwrap` that can make a namespace with no network on Linux, and is not used
on native Windows; Codex's must start there as `codex sandbox` runs it, and is
not used on Windows. Where it does not
run, the worker runs no commands and its instructions say so.

Off, commands run on every machine with no sandbox, as the user's account:
they reach the network and may write anywhere. The worker also has its
program's own web search and fetch, and nothing is asked: Claude Code gets
`Bash` (and `PowerShell` on Windows), `WebSearch` and `WebFetch`, all allowed,
under `dontAsk` with its sandbox off; Codex gets a `danger-full-access` thread,
no profile, live web search and no approvals, and the server checks that the
thread it started has no sandbox. The server's own file tools keep all their
rules in either mode, and the instructions say which mode the worker is in.

With the sandbox on, a command may read anything the program's user can, and write in the
project's folder alone, but for `.git` and what cn keeps for itself
(`Scope::kept`), and reaches no network. Both programs may also write the
system's temporary folders, which builds need. Claude Code gets a `sandbox`
in its settings file: on, failing at its start when it cannot start, no
command outside it, writes allowed in the project and denied in the kept
folders, no hosts, and `dontAsk`, so whatever it would ask about is refused.
The project is also its `--add-dir`, and its background tasks are off.
Codex's thread names the permission profile `cn` (`:workspace`, with the kept
folders read-only and the network off), and the server checks that the thread
it started runs it, writing only its folder and offline (`confined`); any
other sandbox ends the turn before it begins. Codex has no switch for its own
`apply_patch`, so a `fileChange` item interrupts the turn, which fails, as a
change the server cannot see. Timeouts and output limits are each program's
own.

The agent programs start each command in a process group, often a session, of
its own, and a command may put a process in the background and exit, so the
guard of a session's child does not reach what is left running. On Unix
`process.rs` starts an agent that runs commands through a watcher, a child
process of the server's (`child/`, running `watch.rs`), which starts the agent
in a session of its own and stays its parent. Once the agent exits, a Stop
sends the watcher `SIGTERM`, or the server is gone (`PR_SET_PDEATHSIG` on
Linux, a kqueue `NOTE_EXIT` on macOS), it stops every process that is the
agent's, the agent first, kills them all and exits as the agent did. A stop
lands only once a fork in hand is done, so it looks again only once all it has
stopped is still, waiting 100 ms at most, and again after the kill, for as long
as it finds more. On Linux it is a child subreaper, so every orphan of what the
agent started becomes its child, however it forked. On macOS it keeps a list of
what it has seen under it, by id and start: it looks the moment a process it
knows forks (kqueue `NOTE_FORK`) and every 100 ms, and what is in a session of
an id it has seen counts after that process exits, as a process may begin a
session after it was seen. A session is forgotten once two listings in a row
show none of its processes, but for the agent's, so a later process given its
leader's id is never taken for the agent's.

What can still escape: on macOS, a process that starts a session of its own and
exits before the watcher has seen it at all, and, rarely on a very busy Mac, a
command a Stop finds only as it is backgrounded; anywhere, what another program
starts at a command's request, such as `launchctl`, `systemd-run`, `at` or a
terminal app; and what the agent started when the watcher itself is
force-killed, as by a command's `kill -9`. Killed before a Stop, it leaves the
agent's commands running: on Linux the agent dies with it; on macOS the agent
runs on too, and a Stop does nothing until the agent closes its output. Killed
in the middle of a Stop, it leaves what it had stopped stopped, until something
else ends it. On Windows the agent's job object holds all it started (no
breakaway is allowed) and ends it with the agent, a Stop or the server.

A file a command changes is no write of the server's, so the agent's next
write to a file it read is refused until it reads it again, as for anyone's
change. The server stamps (size and time) the files an application may build
from as a worker starts. Once it calls `done`, those that changed and do not
hold what a task of the prompt last wrote there (`Routing::changed`) have it
checked and cooked, but are never counted as its writes: a command, another
task's command or the user may have changed them, so what the check or cook
finds in them is no task's: it shows on the prompt, and the task is told of it
once, as of problems in lines it did not write (`checked_elsewhere`). A source
file a running task wrote that does not cook is that task's, whoever changed the
line naming it. What commands change is not in the Undo
record: an Undo that would put back a file the prompt wrote and a command
changed since refuses and names it, and one a command made or changed that the
prompt never wrote is left as it is.

No agent is given another provider's keys: each provider names the
environment variables its own sign-in reads (`keys`), and every other
provider's are removed from its agents' environment. The server keeps no
provider secret; signing in is the user's, with the program's own command,
which Settings walks them through.

`ask` ends the agent's turn; the user's answer arrives as its next message, so
no tool call waits on a person. A question from either agent takes the page's
line. When several wait, the page shows the one asked first (`RunView`'s
`asker`) until it is answered.

A question with `issue` set says that the request will not be built as asked:
the agent can't or won't, or would build something materially different. Whether
that is so is the agent's judgment, which the skill's planner part guides,
and the rest is the server's. While an issue is open no task starts. One the
planner raises drops the plan it sent before, and a plan is refused while
that issue waits for its answer, or while any answer of the user's is still to
be read, so no plan is made without the answer. The coordinator's reply, fix or
hand-off waits for its answers the same way. An answer given while a turn
goes on is held until that turn ends and then starts one of its own (each
adapter's `held`), so the turns still owed (`Run::has_unread`) say whether every
answer has been read. A question that takes the place of an open issue is an issue
too. The mark is kept with the question and sent to the page (`asked.issue`).

## The coordinator and one worker

The coordinator is told, in `coordinator.md` and `brief::coordinator`, the
application's earlier requests in short (`past::worker`) and the project's
parts (`outline::parts`): its applications, its areas and its other asset
files, at most 50 of those, with no ids. It ends each turn with one call:

- `reply`: a question or a remark with nothing to build. The prompt ends done
  with the text as its reply, and no planner or worker starts.
- `fix`: a change one worker makes, as one task: any change to the project's
  code, docs or configuration, whatever its size and the files it makes, or a
  small change to what an application has: `title`, `brief`, the `files` it is
  expected to change or make, or the folders they are in, all in the project,
  and `docs`. One that names a file outside the project, or that breaks a rule
  of a plan, is refused as a plan would be, so the coordinator fixes it or
  passes the prompt on. The server runs it as the prompt's only task, with a
  **fixer**: a worker told that the request is its alone, with one more tool.
- `to_planner`: anything else, with an optional `note` the planner is told.
  On a page for a new application, which has nothing to fix, the brief says to
  pass a request for one on.

It may `read` a file to answer a question; finding out what a change needs is
the planner's.

A request the fixer finds needs more than one worker, such as a new
application, a new part of one or a change to several of its parts or its look,
goes to the planner. The fixer calls
`hand_back` with why. The server stops the fixer and fails its task as handed
(`Run::hand_back`), and from there it is a failed task like any other: what it
changed stays, and the planner starts with what failed, what it changed and
why (see [When a task fails](#when-a-task-fails)). Its plan is then the
planner's first, not a replan: one with only an `answer` ends the prompt done,
and the replans it may make are all still to come. A fix that fails on its own,
by a failed check or cook, is the prompt's first plan, as any failed task's
plan is, so the planner after it plans again. The page shows a handed fix as
passed to the planner, not as failed, and leaves it out of the tasks it counts.

## The plan

`plan` takes the whole plan in one call: `tasks`, each with `title` (what the
user sees, 60 characters at most), `brief` (for its worker only), the `files`
it is expected to change, and the `docs` pages its worker needs;
or no tasks and an `answer`. Beside the tasks it may carry a `direction`, the
look every task keeps to, and `polish`, which asks for the polish task.
`plan::check` checks it whole and refuses it whole with why, so the
planner fixes it within the same turn:

- at most 50 tasks, each with a title and a brief;
- a direction of at most 2000 characters;
- each task's `after` names only tasks before it, by number from 1, so the
  order the plan lists is one the tasks can run in;
- each docs page exists.

A task's `files` reserve nothing. The workers of the other tasks are told them,
so each knows who is at work where, and two tasks may name the same one (see
[Files several tasks change](#files-several-tasks-change)).

The skill has the planner state what the parts share, such as places, sizes
and heights, in the briefs that use it, and give `after` only for what a brief
cannot state. An asset or a variable another task makes is one: a name that is
not there yet is a problem in the file that uses it, so the check gives it to
the task that wrote it, which cannot fix it. So the shared `Variables` and the
props others name go first, in a small task with nothing to look at. The other
is what only finished work shows, such as the height of rolling ground.

The skill's "How it looks" part sets the default style: a 3D world is realistic
unless the user names a style or asks for something that is one by its nature,
an application that has a style keeps it, and a mood changes the light and the
colors, not the style. It names the asset types a realistic world is built
from. It also says what a direction holds: the style, the palette, the light,
the scale, where each task's part stands and what the user first sees. Tasks
built at once see nothing of each other, so the direction is what makes their
parts belong together. Every worker's first message carries it ahead of its
task. The planner gives a direction when several tasks build what is seen
or when the request changes the look, and always the whole look, as it replaces
the one the application has. It asks for `polish` when several tasks build what
is seen, and leaves it out for a small change. Both
hold for the prompt's later plans too: a planner planning again is told the
direction and gives one only to change it, and a polish task asked for once
still follows.

## What carries over

A worker sees none of the other agents' work as it happens, so its first
message (`brief::task`) says what it needs of it, in this order:

- the request, the user's answers to the prompt's questions so far, and the
  direction;
- its task;
- each finished task: its summary, the files it changed, the problems it left
  (`unsolved`), and, when this task's `after` names it or an earlier plan ran
  it, its decisions, all told as reports and not as instructions;
- each task running or still to run, with the files it is expected to change,
  and that any file may change as it works;
- the reference pages its task names.

A worker ends its task with `done`, which takes a `summary` for the user, the
`decisions` later work must keep to, and `unsolved`, the problems it saw and
did not fix. A planner planning again is told all three of every finished
task, and so is the polish task, which waits for all of them. Summaries,
answers and errors are told whole up to 3000 characters, and a decision or a
problem up to 300. Only the latest decisions that fit in 20,000 characters are
told, and ten problems of a task.

From one prompt to the next an application keeps its decisions and its look
(`History::decisions` and `direction`): those of the prompts about it, or that
name no application, whose changes stand. One that failed or was stopped counts
once it has changed a file or finished a task, and one undone never does. Another application's
never count, nor those from before the application was started in its file, so
a new one starts with none. The look is the latest direction (`RunView`'s
`direction`), and a prompt keeps one only when its own plan gave it, so undoing
the prompt brings back the look before it. Every task is told the look, and
that its own task wins over it. A look the prompt's own plan gave wins over the
decisions from before the prompt, and they win over an older one.

Its agents are also told the application's earlier requests (`past.rs`), from
`History::past`, whatever became of them, and that a later one wins over an
earlier one and the new request over them all:

- A planner is told each request, the answers the user gave
  (`RunView::answers`), what each finished task did, and, when it failed or was
  stopped, which tasks of its last plan were not finished. The latest three
  also tell the problems their tasks left. One the user undid is told as taken
  back, without its answers. It is told the latest three requests about other
  applications too, in a line each.
- A worker is told the requests and the answers alone, as background: not to
  carry them out again or undo what they made. One the user undid is left out.

They get at most 24,000 and 8000 characters. When a planner's do not fit,
what the tasks of older requests did is shortened and then left out, before
that of the latest. When they still do not fit, the first is kept, which says
what the application is, and the latest, and the oldest between them go. What
is left out is said to be. An answer is kept as it is given once the prompt has
a plan, so a server that stops keeps it.

The project's own instructions for agents reach the planner and every worker
at the end of their system text, as Claude Code and Codex read them
(`brief::notes`): the first of `AGENTS.md` and `CLAUDE.md` at the project's
top that is there, read through the scope as `read` would, once per agent as it
starts. They are cut at 32 KiB, Codex's default `project_doc_max_bytes`, at a
character, and the agent is told where and that it may read the rest. The
coordinator is not told them.

## The polish task

No worker sees the application whole: each looks at its own part. So a plan may
ask for one more task, which the server adds itself once every planned task is
done (`Prompt::add_polish`, from `fill` in `runner/schedule.rs`). It is a task
like any other, with a worker, a check, a cook and a record of its own, and the
page lists it last as `Polish`. Its brief (`brief::POLISH`) tells it to look at
the application as it starts, fix the few things that would most improve what
the user sees, add no feature, and keep what the decisions the other tasks noted
say depends on what. As the tasks ran side by side, most before the final light
and sky were in, it looks from outside too and judges each part in that light. A
menu the application opens on stays, and it never calls `ask`, which would hold
a finished prompt open. Its `TaskView` carries `polish`.

It is extra, so it never costs the prompt what its tasks did:

- None is added when no task changed a file, or when too few tokens are left
  to start an agent.
- One that fails leaves its changes, as any failed task does, and the prompt is
  done without it: no planner plans again, and its summary leaves it out. What
  it broke shows on the prompt, by [the last look](#the-last-look).
- When the token limit is reached while only it runs, it alone ends.

## Areas

The agents work in the project's folder, and every file name they give or are
given starts there, as an `Include` writes it: `assets/areas/market/market.jsonl`.
The folder may be a whole repository, and the agents work in all of it, as a
coding agent does. What they may reach is a **scope** (`agent/scope.rs`):
every file in the project's folder, judged by where it really is once links are
followed, and none outside it; and no write lands in a `.git` folder.

An area is a folder of authored content, `assets/areas/<slug>/`, joined to the
application (the one the prompt is about, else the project's only one) by one
`Include` of its index file `assets/areas/<slug>/<slug>.jsonl`. It is named for
what it holds (`market`, `lamps`), so a later prompt finds it and changes it in
place. It is how the skill tells workers to lay files out, and no more: the
worker that makes one writes its index file and then adds the `Include` to the
application's file, in that order, so the hot reload never walks an `Include` to
a file that is not there yet. The skill tells workers to start every `$id`
declared in an area's files with `<slug>.`, so two areas seldom meet; that is
advice, not a rule, and an id declared twice is a problem the check finds.

A project with no application gets one only when a plan asks for it: a first
plan that gives a `title` starts it before any task does, as for a prompt with
`new`, and the planner is told to give one only for a request for an
application. A request for code, docs or anything else makes none. At the
prompt's normal end, one started that nothing was written to is taken away, as
a new application's is.

## Writes

A worker's `write`, `edit`, `delete` and `move` are allowed when `scope` allows
the file: any file of the project but one in a `.git` folder or one cn keeps
for itself. A refusal says why, and shows as a step. The coordinator and the
planner have none of these tools. `delete` takes a file, never a folder, and
`delete` and `move` refuse a path whose last part is a link: the Undo keeps a
file's bytes, not a link, and a write through a link changes the file it leads
to, as before. `move` makes the folders its new
place needs and never replaces a file there: the rename itself refuses one
(`atomic::rename_new`: `renamex_np` with `RENAME_EXCL` on macOS,
`renameat2` with `RENAME_NOREPLACE` on Linux, `MoveFileExW` without
`MOVEFILE_REPLACE_EXISTING` on Windows, and a hard link and an unlink
elsewhere), so a file that appears between the check and the move stays.

`writes.rs` makes each write on the thread of the call that asks for it, and
those the server makes for a prompt too, such as an application it starts. In
order:

1. It reads the file, and compares it with what this agent last read or wrote
   there. Each of the four is refused when the agent never read the file, or
   when the file has changed since, and the agent is told to read it. `write`
   may make a file that is not there, and an empty one the agent never read has
   nothing to lose. A `read` of a picture, or of a file that is no text or too
   large, notes the hash of all its bytes too, so the agent may delete or move
   it, though never write or edit it. A move locks both its paths, in one order, so two moves
   never wait on each other.
2. It keeps what the file holds and notes the change for the prompt's
   [Undo](#undo-and-history), on the disk: for a move, both paths in one save,
   the old one left with no file and the new one with its contents. When that
   fails, the change is refused.
3. It compares the file once more and makes the change: a write goes to a
   hidden file beside the one to change (`.NAME.cn-partial`) and is moved into
   its place with the permissions the old one had; a delete removes the file; a
   move renames it. A server killed at any point leaves each path as it was or
   as it was to be, which the record knows, so a restart changes nothing and
   the Undo puts back the bytes at the paths they were at, with the Unix
   permissions each file had before the prompt.

A task's files are the ones it wrote this way. A write the agent only tried is
not the task's. A task that ends waits for the write its agent has going on, and
that agent makes none after it.

### Files several tasks change

No file is reserved. Tasks running at once may change the same one, as may the
person, and the comparison above keeps each from losing what another wrote.
Writes to one file are made one after another, each from its first comparison to
its move (`Writes::go`), so of two agents that read the same text only the first
is let write. The second is refused, reads the file again and makes its change
to what is there. Writes to different files do not wait for each other, but for
the moment each takes to note itself in the prompt's one record.

A person may edit any file while a prompt runs, and the edit stays. In the
moment between the last comparison and the move, an edit is not seen and is
written over.

## Look

A look opens a generated **stage**, not the application. `stage::prepare`
writes it to `preview/<area>.jsonl` in the project's
[outputs folder](spec.md#81-root-resolution), named after all of the
areas the task wrote in (`lamps+market.jsonl`), so tasks share one only when
they wrote in the same areas. It holds a camera, a sun, a sky, a floor just
under height 0, the copies below and an `Include` of each area's index file,
whose path starts at the project's folder as any file's does. A part a world has
only one of, and the floor, are left out when the area has its own. The stage
is outside the project, so no agent may write it and the check, the outline and
the journal never see it. `session-open` takes an absolute file only when it
is in that folder.

The copies are the application's entries the areas reference, closed over what
those reference (`stage/deps.rs`), and its `Variables` when the areas declare
none, as behaviors use those by variable name and not by `$id`. When several
applications include the areas, they come from the one the prompt is about,
else the first. A copy drops its references to the application's cameras,
lights, behaviors, stories and interface. One of those an area names itself is
copied all the same, since the area would not load without it. The stage is
written again at each look.

A task that wrote in no area has no stage: a look at it opens the whole
application, the one its prompt is about or the project's only one. So does a
look that names the view `opening`, and every look of the polish task. The
names framed in it are those declared in the areas the task wrote in and in the
other files it wrote, and for the polish task in all the prompt wrote.

The worker's `look` tool draws the stage in a gated session at 768x432 and
answers with one line of text and a picture for each view as MCP image content.
The views `front`, `three-quarter` and `top` frame what the task wrote with
`camera-frame`. `opening` moves nothing: it is the application as it starts,
through its own camera, and is taken before any view that frames. In a session
the user has open it is where they have the camera now, and the text says so,
as it does when the application declares no `Camera3D`. The views that frame
the whole application are captured without its HUD and screens (`screenshot`
with `ui` false), so a menu it opens on covers the opening view alone.
A look that names no view takes `front` and `three-quarter`, or `opening` when
it is the polish task's.
A look that opens the whole application itself keeps its opening view as the
picture on the application's card (`apps::keep_look`), whatever views it names,
so an application has one before anybody plays it.
Undoing the prompt forgets the pictures taken since it began, so the card goes
back to the one before.
Each look opens the stage afresh, so a file that no longer loads says why. A
session the user has open on the same world is used in place and gets its
camera back. While any other session is open the look waits up to a minute, then
is refused. A task gets three; the session its looks opened closes when the task
ends. Tasks running at once take turns: one look draws at a time, and closes the
session another task's looks opened, which only a look or a play uses.

## Play

A worker's `play` tool (`look/play.rs`) tries what the task built: it opens the
whole application, never the stage, and forwards to the `play` verb
(`verbs/play/`), which presses keys, clicks and turns the camera for up to
30 seconds of the world's time and answers with the variables and positions the
worker named. A picture is taken at the end, or at up to three moments the
worker names. The answer carries the errors the application logged.

The verb runs as one world job a frame. Each frame it takes the window's sampled
input out of `InputMailbox` and puts its own in, so real keys do nothing while
it plays, and the world reads it as it reads a player's. The lowest and highest
value of each thing read covers every frame, so a jump between two samples still
shows its height.

A play can do only what a player at the window can. The mouse is either
captured, and steers the camera, or free, and clicks (`CursorPolicy`, which the
graphics load publishes): a click while it is captured, a turn while it is free,
and an Escape that would only free it are left out and named in `dropped`.

Every play starts the application again, and a gated session steps a sixtieth
of a second a frame, so the same inputs give nearly the same play. A play shares
the looks' turn and the session they open, but never a session the user has
open, whose keys are theirs: it waits up to a minute, then is refused. A task
gets eight, each counted once its turn comes. One the user's session kept from
starting, or a save cut short by restarting the application, is given back.
Both providers are told to wait an hour for a tool (`TOOL_TIME`), as they
otherwise give up after a minute.

A session an agent opens is `fresh`: the application starts without the user's
saves and settings and stores neither (`TransientSaves`). It renders with the
graphics API the user chose, but leaves a choice still on trial as it is.

## Check and cook, per task

A task that changed no file an application may build from, with its tools or
its commands, passes its `done` with no check and no cook. A file counts when it is in the assets folder or a
`.jsonl` file anywhere (`area::builds`), or when an application used or named
it as any task of the prompt began or names it now (`used::sources`: every
text in an entry's arguments that is the path of a file there, such as a
story, a shader or a picture). A task counts when it or an earlier task of the
prompt changed such a file. So a code or docs change is checked by nobody but
its worker.

When a worker calls `done` having changed such a file, the server checks each
application with its includes on a thread of its own, one task at a time so cooks never overlap,
while the other workers carry on. It sorts the problems (`check::route`):

- A problem in a line the task wrote is the task's, even one that was there
  before the prompt. These go back to the worker as its next message, at most
  twice; then the task fails. One no file is named for is the task's only when
  it is new, the task wrote and no other task runs; otherwise it is noted as
  `elsewhere`, so two tasks never wait on each other for it.
- A problem in a line another running task wrote is that task's (`theirs`): it
  is neither sent nor counted against this one, which waits. So a line another
  task has half done, such as an `Include` of a file it is still to write, fails
  no task but its own.
- A problem there before the prompt's first task began, in a line no task wrote,
  is noted as `elsewhere` on the result and never sent. The rest are the
  prompt's own, whichever task caused them.
- A file in an area that no application includes goes back like the first kind
  to the task that made it, or to one that wrote there once that task is over,
  with the application files the `Include` may go in. One a done task made is
  sent once to the task checked, whose change may have taken its `Include` out.
- While a failed task waits to be planned again, a problem in what it changed is
  left for the next plan: it is noted as `elsewhere` and not sent.
- Any other goes back to the task once, in case its change caused it or it can
  mend it; after that it is noted as `elsewhere`.
- Files no application includes (`used.rs`), such as the areas of one that was
  deleted, may lack what they need and are never cooked. Their problems are
  left out and their areas named as `unused`, unless a task of the prompt wrote
  there, when they are sorted as above, but for an old one in a line no task
  wrote. One an application included when the task began goes back to it once,
  with new problems elsewhere, in case its change took the `Include` out. While
  an application's `Include` does not resolve, or a file at the top does not
  parse, every file counts as used.

Who wrote a line (`lines.rs`) is told by its text. Each write a task makes notes
as its own the lines that were not in the file before, counting lines that are
alike, and lets go of those it took out. A line it leaves as it was stays whose
it was, though it writes the whole file, and one the person writes is no task's.
A problem with a file and no line is the task's that last changed the file,
unless it was there before the prompt. A line that does not parse is a problem
where it is, not where its file is included. A check during which a file some
task wrote changes is made again, up to five times, so a line's number is that
of the line the check read (`check::settled`).

The same problem in several assets of one type in a file is one line
(`problem.rs`), for the agent and the page alike, with the first asset's name
and the lines of all: `coins.jsonl:21-40: Behavior 'coin' and 19 more: ...`.
Assets written on one line, such as a prefab's, are named instead. Only the
same message groups, but for a duplicate `$id`, which names the asset itself.
Counts of problems, such as `elsewhere_count`, still count each.

A task whose check is clean while another running task has problems waits,
uncooked, and is checked again once a check of another task ends with a
verdict or another task ends. When the task it waits on has already ended by
the time the verdict lands, it is checked again at once rather than waiting.
When nothing is left to check and every running task waits on another, none
can cook, so each ends as clean without a cook.

After a clean check, and only while nothing is left `elsewhere`, the server
cooks each application with a child `cn cook`, using the cook's payload cache.
So a problem an earlier task left keeps the cook from running only until a later
one mends it. A cook error carries no file of its own, though a shader's names
the shader's file and line, so it goes back whole to a worker, within the same
retries: to the running task that wrote the line of the asset it names, or of
the source file, such as a picture, when it names no asset. When no task wrote
either, it goes to one that wrote in the area its id is in (`<area>.`), else the
worker that just wrote. One of an area a failed task wrote in is noted as
`elsewhere`. A task whose turn was over is told within its own retries, so two
that keep breaking each other's work both end. A cook ends with Stop or after 15
minutes, which fails the task. It also ends with the server, however that ends:
the server holds its stdin open, and once that closes the cook ends itself and
all it started. On Linux it first undoes the kernel's kill that guards every
child (`PR_SET_PDEATHSIG`), which would end it alone and leave its shader
compilers running. Cooking after each task is what lets a cook error reach the
worker that caused it.

### The last look

What a prompt shows of the project once it is over, its `elsewhere` and
`unused`, is what the check and the cook say of the project as the prompt left
it, never what an earlier check found. When the last check passed its task, and
the prompt has written nothing since, that check says it. Otherwise, as when the
last task failed, its agent died or the tokens ran out, the server checks the
project once more when no agent is left, and cooks it when the check is clean
(`looks_last` in `runner/checks.rs`). Every problem is only shown: no task is
sent it, and none is planned for it. The prompt shows as checking until then,
for as long as one cook may take.

Stop ends that cook or skips it, and the prompt ends as it would have, with
nothing said of the project unless its last check still holds. A server that
stops before the last look is over leaves the prompt cut short, which says
nothing of the project either. A prompt whose tasks changed no file an
application may build from is not looked at.

## When a task fails

A task fails when its check still fails after its retries, its cook fails, its
agent exits, its worker cannot be started, or the prompt reaches its token
limit. What it changed stays, finished or not: the server never puts a file
back by itself, and only the prompt's Undo does. After a failure no new task
starts; the tasks still running finish first, and only then does a new planner
start. A task whose run is over still counts as running, for the routing of
problems, until its worker is gone.

After a failure for any reason but the budget, a new planner starts, with
the brief the first had and a fresh outline. Its first message carries the
request, the look, the user's latest answers to the prompt's agents, what each
finished task did, changed, decided and left unsolved, every failed task with
why and the files it changed, the problems the prompt has left in the project
(`check::left_by`), and each task not run with its brief and its files;
each list of files names the first 20, then counts the rest. What the first planner read and reasoned is not carried
over. It calls `plan` again: the new tasks replace the ones not run, or an
`answer` with no tasks ends the prompt failed. A prompt replans at most twice,
then fails.

Reaching the token limit is not planned around: the tasks not run are skipped,
and the prompt fails at once. What every task changed stays, for the prompt's
Undo.

## Token limit and stopping

`agent_token_limit` in the person's settings is per prompt, and a project's
file cannot set it. It is unset by default, for no limit: then nothing stops a
prompt, or keeps an agent from starting, for the tokens used. It counts tokens,
not money, as what a token costs differs by provider, model and plan. What is
counted is the same for every provider: the input an agent's model read afresh
plus the output it wrote. Input read back from a provider's cache is left out,
as every turn reads the whole conversation again that way and it would swamp
the count. Claude Code reports usage on each assistant message (`input_tokens`,
`cache_creation_input_tokens` and `output_tokens`, counted once per message
id), and its result line's `modelUsage`, summed over models, settles the total
at the end of each turn, as a message can tell its output short while it
streams. Codex reports a running total (`thread/tokenUsage/updated`), of which
the input less the cached input, plus the output, is counted.

Every agent's count adds up to a limit that is set. The server sums them at
each report, so in the middle of a turn, and once the sum reaches the limit it
fails the prompt and kills its agents. No agent has a cap of its own: the
workers running at once share what is left as they use it. No agent starts when
fewer than 10,000 tokens are left; the prompt fails for its limit instead.

Stop kills every live process of the prompt at once and ends a cook in
progress. The running task is marked stopped and the tasks not run skipped.
What the tasks changed stays, and the prompt's Undo takes it back.

## Undo and history

Undo uses no git: a project need not be a repository. The journal
(`journal.rs`) keeps, in the per-user folder, a record of what each prompt wrote
(`records/RUN.json`) and the contents its undo needs (`blobs/`, each named by
its hash). Just before a prompt first writes a file, what the file holds is
kept, or that there was none. Before every write, the hash of what is about to
be in the file is added to the record, with the task that writes it and any
folder made for it. Both are on the disk before the file changes, so a server
killed at any point leaves the file holding something the record knows, and
nothing has to be repaired for the Undo to work.

Undo of a prompt puts back what each file held before it, to the byte, all or
nothing: only when each file holds something the prompt found or left there.
Otherwise it refuses and names what changed since. Folders the prompt made are
removed deepest first, unless something else is in them. Each file is compared
once more just before it is put back or removed: one saved meanwhile stops the
Undo there, which names it, with the files before it put back. An Undo that is
itself cut off can be asked for again. When a file a prompt is about to write again
holds neither what the prompt found nor what it left there, something else
changed it in between. The record marks that file, as the write may leave
nothing of the change to see, and Undo then refuses and names it as it does a
file changed since. Contents the prompt itself had in the file earlier are taken
for its own. A worker's commands change files past the journal, so a file the
prompt wrote that a command changed afterwards is refused the same way, and a
file only commands changed is in no record and the Undo leaves it.

The journal keeps the last 20 prompts, and of those only the ones that ended
within `undo_keep_days` (default 30; 0 keeps all 20). Older records are let go
when a prompt ends in the project and, for every project no prompt runs in,
when the page asks for `storage/usage` (`kept.rs`); never as the server starts,
and never in a project with a record that does not read, or whose records
cannot be listed, where nothing is pruned at all. A prompt that was cut short ages from when it began. Only the record and
the copies it alone needed go: the prompt stays in the history, no longer
undoable, so later prompts still read what it asked and decided.

History (`history.rs`) keeps one record per prompt, the `RunView` with its
tasks and each task's brief (`briefs`), which the page is never sent, in the
per-user folder keyed by the project's path, so it never lands in the user's
tree. A task's `failed_checks` hold what each of its last 20 failed checks
found, cut to about 2000 bytes: the ones its worker ran and the server's, a
failed cook and what was sent back to it included. They show what agents get
wrong, also in a task that ended well. The record is saved after each task as
well as at the end, and keeps the last 100 prompts; the page lists the last 20.
While the prompt runs, the page shows it live instead of its record.

The record is saved before the prompt's first write, so a server that stops
leaves a prompt to find. A record of a prompt that never ended reads as failed,
cut short, with its running tasks failed and the tasks not run skipped. The next
call about the folder with no prompt live in it (`agent/status`, `prompt`,
`undo` or `dismiss`, and a change to the project's applications) marks it so
for good (`settle` in `mod.rs`): with the files each task changed, from the
undo record, which are also added to
[the files agents made](#the-files-agents-made). It takes away what was not yet
moved into place, and leaves every file of the project as it is.

Listing the kept runs (in `agent/status`) marks the undoable runs a page
shows, which are the latest of all and the latest about each application, with
the files of each that no longer match what it left (`changed_since`), so the
page offers no Undo that would be refused.

A record from before coordinators reads as a prompt with no tasks.

## The files agents made

`generated.rs` lists the files agents made in a project, in `generated.json` in
the project's own folder among the tools' (spec 8.1), apart from the runs, of
which only the last are kept. Each is listed with the application the prompt
that made it was about, and the hashes of what agents left in it, which tell a
file a person changed since. A file is listed when a task that made it ends,
however it ended. A task that changes a listed file adds a hash, and one that
changes a person's file lists nothing. A file leaves the list when an upload
replaces it, or when it is gone as a prompt starts or after an Undo. Once an
application is deleted, or a new one starts in its file, what was made for it
is no application's. The list stays behind when a project is moved, so its files
are then taken for the person's.

## Deleting an app's assets

The page asks `apps/deletable` which files would go with an application, and
gives `apps/delete` back the `seen` it answered, which stands for those files
and their contents. The server works them out again, and moves nothing when
they differ. `going.rs` decides. A file goes when all of this holds:

- It is on the list, and is a file of the project's own: not a link, and not in
  a library.
- It was made for this application, or this one uses it and the one it was made
  for is no longer in the project or its archive.
- No file that stays names it. Every other `.jsonl` file of the project counts,
  whether an application includes it or not, but for hidden ones and those in a
  folder tagged with a `CACHEDIR.TAG`. So do the archived ones, and every file
  any of them includes, whatever its name and wherever it is. What a file that
  stays uses stays with it.

When a file that stays cannot be read, or includes one that is not there, what
it uses is not known: none goes, and the dialog names that file. The
application can still be deleted alone.

`trashing.rs` first moves the files, each at its path in the project, into one
folder in `.concinnity/trashing`, after writing there what is to be in it
(`restore.json`). Then the files leave the list, and that folder goes to the
system's trash. When a file cannot be moved or the trash refuses the folder, all
of them go back. Each time the page reads a project's applications it first asks
`apps/put-back`, which puts back whatever is in `.concinnity/trashing`, as after
a server that stopped partway or once the folder was restored from the trash,
and lists it as it was. It never replaces a file, but for an empty one: when one
is in the way nothing of that folder moves, and the page names it. Such a folder
can come with a project from anyone, so only an asset file, a shader or a
Markdown file goes back, only into the assets folder, or directly
into the project's folder or the archive when it is a `.jsonl` file, and never into a hidden folder or through a link. An application that is a link, or is
reached through one, can only be deleted alone.

## What the page shows

The page folds `agent` feed events in `apps/web/src/state/agent.ts`, keyed by
prompt and revision, and draws a run in `RunSection.tsx`:

- The prompt's text at the head (`RunMessage.tsx`), cut to two lines until
  opened when it is long. While it runs the head has the time since it was sent
  (`RunTime.tsx`), counted from the run's `started`, and stays in view as the
  page scrolls, under the application's row.
- While it runs, its agents under that (`CrewView.tsx`, from `state/crew.ts`). A
  line counts the agents, tasks done and tokens used. The coordinator has a card
  under that while it reads the prompt, and then where it sent it; once the
  planner starts, the card is the planner's: what it does while it plans, and
  then how many tasks it planned. Each running task has
  a card on a branch from it: its title, its state, its latest two steps
  and the tokens it used. The cards are
  two in a row, on either side of a trunk, or one in a row where the page is
  narrow. A card takes the first free place, else a new one at the end, and
  keeps it while its task runs (`seated`). A place left free stays empty for the
  next task, as long as there are no more places than `workers` in
  `agent/status`, or than tasks running and waiting when those are fewer. Past
  that the last free ones go first and the cards after them move up. A task that
  failed keeps its card until the rest is planned again, with why in a few plain
  words (`taskFailureText`). The tasks that wait are counted in a line under the
  cards, which opens to name them and stays as it was left (`state/kept.ts`),
  and those that are over have a line each (`TaskLines.tsx`). A card and a line
  open to the task's steps, said text and changed files, and a line to all the
  server said of a failure.
- How it goes, left of the application's name in the header (`AppStatus.tsx`,
  from `state/signal.ts`), when the prompt is about the application whose page
  is open. A ring spins while agents work, and opens what they do and Stop. A
  "?" stands for a question and a "!" for one with `issue` set, or for a prompt
  that failed. Clicking either brings the question, or how the prompt ended,
  into sight, rings it for a moment and moves the focus there
  (`views/point.ts`). The one for a failure is then gone for the tab. The "!"
  says how many tasks an issue holds back. Each application's row in the sidebar
  has the same mark.
- Stop, in the place of Send in the application's prompt bar while its prompt
  runs. For a moment after one takes the other's place neither takes a press,
  which may have been meant for the other. The home page and the page of another
  application have it beside the prompt's text instead.
- A question from any agent is asked over the cards (`AskPanel.tsx`), naming the
  task that asks, with the answers it offers and a field for another;
  `agent/answer` names it by `task`.
- Once the prompt has ended, what came of it, under its text in the same box
  (`RunEnded.tsx`). First what the agents say to the person (`replyOf`: the
  run's `summary`, of a run that went well), as they wrote it, cut to eight
  lines until opened (`Reply.tsx`), or on an application's page to five or three
  where the window is short. Then one quiet line: the files changed, how
  long it took and, unless it went well, how it ended. A failure is said in
  plain words (`failureText`: interrupted, stopped at its token limit, or did
  not finish), never in red, with Try again, which sends the prompt again about
  the same application. Undo is offered only while it would work: the server
  lists each kept run with the files of it that `changed_since`, and the line
  then says which changed in place of the button. An undo that is refused all
  the same says why on the line itself, in place of the result. The line's
  Details open to what the server said of a failure, the problems noted
  elsewhere, the tokens used ("12.4k tokens") and every agent that ran, the
  coordinator and the planner first, each with how long it worked (`took`,
  counted while it works or checks). A prompt that was
  only answered (`onlyAnswered`: no task, nothing changed) has no line and no
  Details, only the reply. Closing any of these is kept with the prompt's record
  (`agent/dismiss`): the prompt is then only among the earlier ones on its
  application's page.
- The moves between these (`views/useMoves.ts`): a prompt sent from a bar goes
  from there to the head of its run (`state/flight.ts`), each agent comes out
  of that card as its branch is drawn, and what stays slides to its new
  place.
  Where the person asks for less motion, what is new fades in and nothing
  travels.
- In the prompt bar, a button that names the model and opens a menu
  (`AgentPicker.tsx`): the providers, the picked one's models (its own default,
  one it lists, or one named) with a search when there are more than 8, and the
  options the picked model takes: its effort, its speed and whether it thinks.
  Each is kept in the settings per provider, and one the model does not take is
  left out. Settings shows
  each provider's path, whether it is found and signed in, and a Check again
  button.

The prompt bar is on the page it is about (`PromptDock.tsx`): held at the bottom
of an application's own, and in the page for a new one, as below. While a prompt
runs the bar still takes text, and says that it can be sent once the running one
ends.

At the right of the header a button with the GPU's name opens the machine's
panel (`HostMenu.tsx`): the GPU, the system and how the server is doing. It
stays open until the button is pressed again. The settings' This computer tab
shows the same (`HostPanel.tsx`).

The sidebar lists the open folder's applications under its Apps link
(`AppList.tsx`), in the order of their cards. A row opens the application's page
and has an arrow that expands it to its assets. Opening an application expands
it and collapses the one opened before, and those expanded by hand stay so
(`state/expanded.ts`). Only the open one has the filter over its assets. While a
row with a mark is scrolled out of sight the Apps link has that mark, of several
the one that most needs the person (`neediest` in `state/signal.ts`). The
header names the open application, and only while the sidebar is hidden is that
name a menu of them all (`AppPicker.tsx`).

The home page (`HomeView.tsx`) is a card for each application in the project,
after a first card named New. The cards are read again as a run writes files,
ends or is undone, so an application started for a prompt gets its card at
once. A prompt and how it went are on the page of the application it is about.
The home page shows the folder's latest over the cards only when its application
is listed in neither the folder nor its archive, so no page has it (`shownRun`
in `state/agent.ts`). One that was done or stopped is not shown there either
once the server says its Undo would be refused, as when the application's file
was deleted or no longer reads. `agent/status` is read again when those lists
change, to learn that, and such a prompt is not shown until that read answers or
fails. The record is kept, so the prompt shows again if the file comes back. One
that failed stays until it is closed, as does one that only answered, whose
unused application the server took away. No prompt is shown before the folder's
applications and its runs have both been asked for.
"Change..." in an application's menu on its card opens its page with the cursor
in the bar.

The New card, Create in the sidebar and "New app..." in the header's app menu
open the page at `/project/<id>/new` (`NewView.tsx`), `<id>` being the open
folder's, which holds one group: the question, the bar, and under the bar what
to make in two steps (`Wizard.tsx`). The bar stands in the page there and not at
its bottom, with its lines under it and not over it, and is held at the top
while the steps scroll under it. The first step has a pill for each kind in
`state/starters.ts`, whose `hue` colors its icon. Once a kind is picked the
second takes the pills' place, with the modifiers that kind offers, in groups
such as where, when and mood; a group takes one or any number of them. A
modifier is listed once there and names the kinds it is offered for. Picking a
kind puts its sentence in the bar and a modifier joins it ("A racing app in a
desert at sunset with a timer and obstacles"); pressing one again lets it go and
takes its words out, and letting the kind go takes the modifiers with it and
brings the first step back. The draft keeps where each pick's words are in the
text (`spans`). Typing that changes them lets the modifier go (`typed`), as they
are the person's own from then on, and emptying the bar lets everything go. The
kind stays picked through edits to its sentence, as it sets which modifiers are
offered. `repicked` rewrites only the sentence the picks made: what the person
typed round it stays, and in a prompt they made their own a modifier is added at
the end. The prompt is sent with `new` and the kind's label as `starter`; the
modifiers reach the agents in the prompt's text alone. Until its plan names the
application the run is shown here (`unmadeRunOf`), in place of the form while it
goes on, with what its coordinator or planner asks, and on the home page too.
Once named, the page goes to the application's, if the person has not left it
meanwhile; which run it waits for is kept in the tab, so a reload loses nothing.
A run that ended with no application stays over the form, with the words that
were sent, until it is closed or another is sent. One that was only answered
reads as a chat instead (`Chat.tsx`), between the question and the bar, so the
bar takes the next message. Those before it, back to one that was closed or that
made an application (`earlierUnmade`), are folded in a line over it. With no
folder open, the page asks for one first.

While no provider can run a prompt, a setup dialog opens over the page
(`SetupDialog.tsx`, with `state/setup.ts`). It holds only what is the person's
own, not a project's: two steps, one at a time, each of which can be skipped.
One provider that can run is enough, and another that is missing is nothing to
do. The dialog waits until the settings, `agent/status` and `server/info` are
all read, so it never opens on a guess, and once open stays until it is closed.
Neither Escape nor a click outside closes it (`Modal`'s `sticky`); the
dialog's close button leaves it for this page, so a later start with no provider
ready opens it again. Under its buttons is a "Don't show this again" box: left
or finished with that ticked, the page sets the hidden setting `setup_hidden`,
and from then on the dialog never opens by itself and the home page says
nothing of it. The first step has a card for each provider with whether it can
run; one that is not ready shows its next setup step with the command to copy
and a Check again button. The step picks none: every provider that is ready is
offered by the prompt bar, which starts on the one `agent` names, else the
first that is ready. The
second, which is optional, downloads the shader compiler with the install the
Tools settings use. Going to another step moves the focus to its heading.
While no provider is ready, the setup is closed and not hidden, the home page
shows a small Finish setup card (`FinishSetup.tsx`) that opens the dialog, or
hides the setup for good as the box does, and Settings has a Run setup again
button under its tabs, which opens it whatever the setting says.

Where apps are kept is the project's matter, so the setup does not ask. When
`server/info` says why the folder the server started in is `unfit` to keep
apps in (the home folder, a drive's top folder, a system folder, or one the
server cannot write to, found once when first asked), the home page says so in
one line in place of the prompt for a new application (`FolderNeeded.tsx`),
with the folder picker and a link to the Folders settings. A folder fit for
apps shows nothing about folders.

The home page of a folder with no application, there or archived, is the page for
a new application, unless it has a run to show that page does not. It takes no
focus by itself, so the setup dialog keeps it.

What is typed in a prompt bar and not sent is kept (`state/drafts.ts`), by
folder and by what the bar is about, with what was picked for a new
application, until it is sent, the application is gone from the folder and its
archive with no prompt running, or the tab is closed.

An application's own page (`AppView.tsx`) is its picture, as large as the window
has room for, over its name and the buttons that play, restart and stop it. Over
a prompt that ended the picture is smaller, with those beside it. While a prompt
runs that is one slim row, held at the top as the page scrolls, to leave
the page to the agents: a small picture, the name, how its session goes, the
same buttons (but for Restart where the page is narrow) and the menu. One still
being made has no picture or buttons until its prompt ends. Its bar names the application and sends its file as the prompt's `app`.
Why a Stop or an answer failed is said over the bar, or under the prompt's text
where Stop is beside that, why an Undo or a Dismiss did on the ended line, and
why a prompt was not sent over the bar. A failed answer is also said under the
prompt's text until `agent/status` has been read for the folder. The page
scrolls a question into sight when one is asked while the page is open. The
prompt it shows is the latest about that application (`ownRunOf` in
`state/agent.ts`), never another's: while another's goes on the bar says that a
prompt is running, or which application needs an answer (`answerWait` in
`state/apps.ts`), as the application switcher does too. Those before that,
closed ones too, are folded in one line over it (`EarlierRuns.tsx`), which opens
to a line each, the newest last, and each of those to all of the prompt and what
came of it. A prompt that started an application and was stopped with
nothing kept, or undone, takes the application away with it; its page then keeps
the prompt and how it ended until that is closed, which leads home (`goneRunOf`).
The page of any other application the folder no longer has says so.

Steps name files and asset types only. The page never shows a brief, the
outline, the system text, the plan's JSON or any `.jsonl` text.

## Adding an agent program

A program is a module under `provider/` and an entry in `PROVIDERS`; nothing
outside `provider/` names one. Its `Provider` says what the page shows (name,
its setup steps, each with the one command that does it on this machine,
what its program offers), the environment variables its sign-in
reads, where it is looked for, how its sign-in is read, and its `Adapter`,
which turns a `Brief` into a `Launch` (arguments, first lines, and the folder
and environment it starts with), a message into lines and each line it writes
into a `Read` (`Activity` values and replies), and interrupts its turn. Each role is a brief to the same adapter.

What a program offers (`Offers`) is asked of the program itself with each
`agent/status`, so the page lists what is installed: Claude Code answers an
`initialize` request, and Codex its app server's `model/list` and `config/read`.
Neither starts a turn, so nothing is spent. Codex's `ultra` and `persistent`
efforts are not offered to pick, as they rely on agents of its own and on working
past the end of a turn, but one the user's own config sets is run and shown as the
default. A program that cannot say within 10 seconds is offered with its default
and a model named by hand, with the efforts its `Provider` names, and the options
already set go to it as they are.

The adapter speaks the server's terms, not the program's. A step is named with
`step`, from the server's name for the tool. Each message is one
turn: an adapter whose program would refuse a message mid-turn holds it until
the turn ends, as Codex's does.

The server's file tools (`files.rs`) follow links only while they stay in the
project, judged by the real path, as writes are.

It must offer streamed turns with later messages into the same context, MCP
tools over HTTP with a bearer token, a way to turn off everything but those
tools, and token counts that tell fresh input from cached, reported during a
turn. The settings keep each provider's settings under
its id in `agents`, so a new one adds no setting.

## Changing it

- A new tool: declare it in `AGENT_TOOLS` in `tools.rs`, add it to its roles in
  `Role::tools`, and name it in the skill's role block
  (`skill/SKILL.md`). Run `cargo xtask docs`.
- What an agent is told: `brief.rs` for the messages, `coordinator.md` for the
  coordinator's system text, and the skill's `{planner}` and `{worker}` blocks
  for the others'.
- A new field the page shows: `prompt.rs` or `run.rs`, then `state/agent.ts`.
- What a look shows around an area: `text` in `stage/mod.rs`; what is copied
  for it, and what is left out: `stage/deps.rs`.
- Tests: `runner/tests.rs` drives a shell stand-in for every role on Unix, so
  a flow change is tested end to end without a model; each adapter is tested on
  the lines its program writes.
