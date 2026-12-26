# Page agent

How a prompt typed on `cn serve`'s page turns into changes to a project: a
coordinator agent reads it first and replies, sends a small fix straight to a
worker, or passes it to a planner agent, which plans the work; workers carry out
the tasks, several at once where the plan lets them, and the server owns
everything in between. The code is
`concinnity-cli/src/api/agent/`; its `mod.rs` lists the modules. The spec's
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
| `run`      | One agent's state (`Run`, shown as a `TaskView`): steps, said text, question, claim, files.    |
| `plan`     | The planner's plan, the coordinator's small fix, their checks, and which later task owns a part. |
| `brief`    | What each agent is told: system text and first message.                                        |
| `outline`  | The project as the planner is first shown it, and its parts as the coordinator is.             |
| `tools`    | The MCP tools each role is offered at `/agent`, and their handlers.                            |
| `claim`    | What each live task holds, granted all or nothing.                                             |
| `area`     | Area names and folders, and making a new area.                                                 |
| `scope`    | What any agent may write at all.                                                               |
| `check`    | The server's check and cook after a task, and who each problem goes to.                        |
| `problem`  | A problem a check found, and how a list of them is shown.                                      |
| `used`     | Which asset files the applications use, and which none does.                                    |
| `stage`    | The small world a task is looked at on, and copies of what its areas reference elsewhere.      |
| `look`     | A worker's pictures of its own work, its plays, and the session both run in.                   |
| `sessions` | The host's sessions, called as the page calls them.                                            |
| `journal`  | Undo, by the files' contents.                                                                  |
| `left`     | Each file a running prompt wrote as it last left it, to see a change something else made.      |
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
application is not one of them: it is a new project.

`agent/prompt` takes an optional `app`: the file of the application the prompt
is about, as `apps/list` names it (`arena.jsonl`). It must be an
application directly in the project's folder, spelled as the folder spells it,
or the prompt is refused. The
prompt's `RunView` carries it as `app`, so the page can tell each
application's prompts apart. The server uses that application wherever a
prompt needs one: new areas join it, a failed task's areas leave it, and a
task of loose files is looked at in it. Every agent's system text names its
file. A prompt with no `app` uses the project's only application; in a project
with several it still runs, but a plan with a new area is refused, as nothing
says which application the area joins.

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

The file is named by the server alone (`command/app_name.rs`, which names the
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

No task's record holds that file: when the prompt ends with none of its changes
kept, the server takes the file away, and `agent/undo` takes it away once the
prompt's changes are put back. Either does so only while the file reads as it
was started (`NewApp::take_away`), so a file changed since, or another
application that took its place, stays. A prompt that kept some changes and then
failed or was stopped keeps its application, as any
prompt keeps what its finished tasks did, until it is undone. An optional
`starter`, one line of at most 60 characters and only with `new`, is what the
person picked to start from on the page; the agents are told it as the kind of
application asked for.

1. The server starts the **coordinator**, on the picked model at its lowest
   effort, so the person hears back soon. It [replies, sends a small fix or
   passes the prompt on](#the-coordinator-and-small-fixes). Only the last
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
| Worker      | `docs`, `claim`, `check`, `look`, `play`, `ask`, `done` | `read`, `find`, `search`, `write`, `edit` |
| Fixer       | a worker's, and `hand_back`                             | a worker's                                |

An agent program's own shell and file tools are off, so all an agent sees and
changes goes through the server's file tools (`files.rs`). They see the
applications' own files and what is in the assets folder, never a hidden entry,
and nothing else of the project's folder, which may be a whole repository.
What an agent checks, looks at, plays and has cooked reads the same files and
no others (`Layout::seen`, `Scope::root`): a line naming anything else in the
project, or anything outside it, is a problem the agent is told of by its path
alone.
`read` shows a picture as a picture, and ends a long answer in time for the
agent to be shown it, saying which line to read on from. `Role::tools` in
`tools.rs` names each role's tools; the adapter writes the command line from
them.

Each adapter confines its program to the server's tools. Claude runs with
`--restricted` (no shell, no web, the user's settings, plugins and hooks
ignored), an empty `--tools`, `--strict-mcp-config` with only this server, and
slash commands off. It also adds to its request, unasked, each file a message
names with `@` and what git says of the folder it runs in, so its attachments
are off and it is started in an empty folder among the run's files. Codex runs as `codex app-server`, with a
thread started with a read-only sandbox, no approvals, no web search, its
shell, apps, plugins, memories, skills, agents of its own and other features
off, the user's own MCP servers turned off and only this one on, with its
tools approved ahead, since Codex otherwise refuses each call for want of an
approval. Its token reaches it as this server's `Authorization` header in the
thread's settings, over its input, never on its command line, in a file or in
its environment.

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

## The coordinator and small fixes

The coordinator is told, in `coordinator.md` and `brief::coordinator`, the
application's earlier requests in short (`past::worker`) and the project's
parts (`outline::parts`): its applications, its areas and its other asset
files, at most 50 of those, with no ids. It ends each turn with one call:

- `reply`: a question or a remark with nothing to build. The prompt ends done
  with the text as its reply, and no planner or worker starts.
- `fix`: one small change to what is there, as one task: `title`, `brief`,
  the `areas` and `files` it holds, all of them there already, and `docs`. It
  takes no `new_areas` and no `after`, and a file it names must exist; a fix
  that breaks a rule of a plan is refused as a plan would be, so the
  coordinator fixes it or passes the prompt on. The server runs it as the
  prompt's only task, with a **fixer**: a worker told that it is a small fix,
  with one more tool.
- `to_planner`: anything else, with an optional `note` the planner is told.
  On a page for a new application, which has nothing to fix, the brief says to
  pass a request for one on.

It may `read` a file to answer a question; finding out what a change needs is
the planner's.

A fix the fixer finds bigger than that goes to the planner. The fixer calls
`hand_back` with why, or claims a new area, which is refused and counts as the
same. Either way the server stops the fixer and fails its task as handed
(`Run::hand_back`), and from there it is a failed task like any other: what it
changed is put back, all or none, and the planner starts with what failed and
why (see [When a task fails](#when-a-task-fails)). Its plan is then the
planner's first, not a replan: one with only an `answer` ends the prompt done,
and the replans it may make are all still to come. A fix that fails on its own,
by a failed check or cook, is the prompt's first plan, as any failed task's
plan is, so the planner after it plans again. The page shows a handed fix as
passed to the planner, not as failed, and leaves it out of the tasks it counts.

## The plan

`plan` takes the whole plan in one call: `tasks`, each with `title` (what the
user sees, 60 characters at most), `brief` (for its worker only), the parts it
writes (`new_areas`, `areas`, `files`) and the `docs` pages its worker needs;
or no tasks and an `answer`. Beside the tasks it may carry a `direction`, the
look every task keeps to, and `polish`, which asks for the polish task.
`plan::check` checks it whole and refuses it whole with why, so the
planner fixes it within the same turn:

- at most 50 tasks, each with a title and a brief;
- a direction of at most 2000 characters;
- each task's parts pass `claim`'s own checks: names, paths, a new area's
  folder free and an existing one there, and for a new area the application
  the prompt is about, or at most one in the project;
- no area or file belongs to two tasks of one prompt, so tasks running at once
  never write the same file;
- each task's `after` names only tasks before it, by number from 1, so the
  order the plan lists is one the tasks can run in;
- each docs page exists.

The skill has the planner state what the parts share, such as places, sizes
and heights, in the briefs that use it, and give `after` only for what a brief
cannot state. An asset or a variable another task makes is one: a name that is
not there yet is a problem in the file that uses it, so the check gives it to
the task that wrote it, which cannot fix it. So the shared `Variables` and the
props others name go first, in a small task with nothing to look at. The other
is what only finished work shows, such as the height of rolling ground. The
application's file goes to the task listed last, whose `after` names every task
another one waits for: no task with a new area starts while that file is held
(see [Areas and claims](#areas-and-claims)), and the first ready task in the
plan's order is the one that starts. When others wait for what is written in
that file, such as `Variables` it already holds, its task is listed first
instead, and they name it in `after`.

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
- its task and what it holds;
- each finished task: its summary, the files it changed, the problems it left
  (`unsolved`), and, when this task's `after` names it or an earlier plan ran
  it, its decisions, all told as reports and not as instructions;
- each task running or still to run, with what it writes;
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
once a task of it was done, and one undone never does. Another application's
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

## The polish task

No worker sees the application whole: each looks at its own part. So a plan may
ask for one more task, which the server adds itself once every planned task is
done (`Prompt::add_polish`, from `fill` in `runner/schedule.rs`). It is a task
like any other, with a worker, a claim, a check, a cook and a record of its
own, and the page lists it last as `Polish`. It holds the areas the finished
tasks held that are still there, and their loose files, so it may change what
they wrote. Its brief (`brief::POLISH`) tells it to look at the application as
it starts, fix the few things that would most improve what the user sees, add
no feature, and keep what the decisions the other tasks noted say depends on
what. As the tasks ran side by side, most before the final light and sky were
in, it looks from outside too and judges each part in that light. A menu the
application opens on stays, and it never calls `ask`, which
would hold a finished prompt open. Its `TaskView` carries `polish`.

It is extra, so it never costs the prompt what its tasks did:

- None is added when no task changed a file, or when too few tokens are left
  to start an agent.
- One that fails is put back as any failed task is, and the prompt is done
  without it: no planner plans again, and its summary leaves it out.
- When the token limit is reached while only it runs, it alone ends.

## Areas and claims

The agents work in the project's folder, and every file name they give or are
given starts there, as an `Include` writes it: `assets/areas/market/market.jsonl`.
The folder may be a whole repository, and the agents are to have none of the
rest of it, so all they can read or list is a **scope** (`api/agent/scope.rs`):
the files under the assets folder, and the applications' files. A `.jsonl` file
at the top with no `AppConfig` line is not one of those, nor is anything hidden
or what a link leads out to. The journal, the check and the outline look at the
same files.

An area is a folder of authored content, `assets/areas/<slug>/`,
joined to the application (the one the prompt is about, else the project's
only one) by one `Include` of its index file
`assets/areas/<slug>/<slug>.jsonl`. It
is named for what it holds (`market`, `lamps`) and outlives the task that made
it, so a later prompt changes it in place. Every `$id` declared in an area's
files starts with `<slug>.`, which the check enforces, so two tasks never
define the same id. Files outside `assets/areas/` (such as
`arena.jsonl`) are loose files.

A task's claim is the areas and loose files it may write, each held whole and
exclusively. It is granted when the task starts, all or nothing, and released
when the task ends, however it ends. Granting a new area writes its empty index
file, then appends its `Include` to the application's file, in that order, so
the hot reload never walks an `Include` to a file that is not there yet. Since
that writes the application's file, a new area is refused while another task
holds that file, and a task with new areas waits to start until it is free.

The first grant in a project with no application starts one (`area::start`): an
`AppConfig` named after the project's folder, in a file named after it as a new
application's is, as `cn add` does. The file counts as that task's, so the prompt's
Undo takes it away; when the task fails, its areas go but the application stays
for the next plan.

A worker calls `claim` only to hold more. That is granted at once, unless a
task of the same prompt that has not run yet writes that part: then it is
refused, naming that task, and the worker leaves it and says what it needs in
`unsolved`, which that task is told.

## Writes

`write` and `edit` ask the runner before they write. A write is allowed only when `scope` allows the file (a `.jsonl`
file, an `.hlsl` shader, or a story `.md` an application names, in the assets
folder and never a hidden entry, or an application's own file) and the task's claim covers it. A refusal says why
and names `claim`, and shows as a step. The coordinator and the planner have
neither tool.

A task's files are the writes the server let through, plus the files it made
for its new areas. A write the agent only tried is not the task's, so a user's
save of a refused file is neither blamed nor undone.

## Look

A look opens a generated **stage**, not the application. `stage::prepare`
writes it to `preview/<area>.jsonl` in the project's
[outputs folder](spec.md#81-root-resolution), named after all of the
task's areas (`lamps+market.jsonl`), so tasks share one only when they hold the
same areas. It holds a camera, a sun, a sky, a floor just under height 0, the
copies below and an `Include` of each area's index file, whose path starts at the
project's folder as any file's does. A part a world has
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

A task that holds only loose files has no stage: a look at it opens the whole
application, the one its prompt is about or the project's only one. So does a
look that names the view `opening`, and every look of the polish task. The
names framed in it are what the task's areas and loose files declare.

The worker's `look` tool draws the stage in a gated session at 768x432 and
answers with one line of text and a picture for each view as MCP image content.
The views `front`, `three-quarter` and `top` frame what the task holds with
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
Putting a task back or undoing the prompt forgets the pictures taken since it
began, so the card goes back to the one before.
Each look opens the stage afresh, so a file that no longer loads says why. A
session the user has open on the same world is used in place and gets its
camera back. While any other session is open the look waits up to a minute, then
is refused. A task gets three; the session its looks opened closes when the task
ends. Tasks running at once take turns: one look draws at a time, and closes the
session another task's looks opened, which only a look or a play uses.

## Play

A worker's `play` tool (`look/play.rs`) tries what the task built: it opens the
whole application, never the stage, and forwards to the `play` verb
(`api/verbs/play/`), which presses keys, clicks and turns the camera for up to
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

When a worker calls `done`, the server checks each application with its
includes on a thread of its own, one task at a time so cooks never overlap,
while the other workers carry on. It sorts the problems:

- A problem is the task's when it is new since the task began and in a file
  the task wrote (an unlocated new one when the task wrote anything). These go
  back to the worker as its next message, at most twice; then the task fails.
- New problems in files the task did not write go back to it once, in case its
  change caused them; after that they are noted as `elsewhere`.
- Problems in what another running task holds are that task's (`theirs`), and
  are neither sent nor counted against this one, unless they were there before
  this task began: an old problem never makes a task wait. A new problem with no file is
  the task's only when it wrote and no other task runs; otherwise it is noted
  as `elsewhere`, so two tasks never wait on each other for it.
- Older problems are noted as `elsewhere` on the result and never sent.
- Files no application includes (`used.rs`), such as the areas of one that was
  deleted, may lack what they need and are never cooked. Their problems are
  left out and their areas named as `unused`, unless a task of the prompt wrote
  there, when they are sorted as above. One an application included when the
  task began goes back to it once, with new problems elsewhere, in case its
  change took the `Include` out. While an application's `Include` does not
  resolve, or a file at the top does not parse, every file counts as used.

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
A cook error carries no file of its own, though a shader's names the shader's
file and line, so it goes back whole to the worker that just wrote, within the
same retries, unless it names an id of an area another running task holds
(`<area>.`), when it goes to that task. A cook ends with Stop or after 15
minutes, which fails the task. Cooking after each task is what lets a cook error
reach the worker that caused it.

## When a task fails

A task fails when its check still fails after its retries, its cook fails, its
agent exits, its worker cannot be started (the project cannot be noted, its
claim is refused), it leaves an area it was to make with an empty index file
(the check sends that back to the worker as a fix first), or the prompt reaches
its token limit. Its changes are put back at
once, that task's alone, so the next task starts from the last good state.
After a failure no new task starts; the tasks still running finish first, and
only then does a new planner start. The
put-back is all or none: if any file it changed has changed again since, such
as one the user saved meanwhile, nothing is put back, and every file the task
changed stays and is named. The areas a failed task made joined the application's file,
which other running tasks may have changed since, so that file is never put
back whole: only the `Include` lines of the task's own areas come out of it.
The prompt's record keeps that file as it is once they come out, with the
failed task's before, so the prompt's Undo still puts the file back as it was
before the prompt began, whichever task ended first. While another running
task holds the application's file, its agent may be writing it, so those lines
stay until no running task holds it; meanwhile each of the failed task's index
files is left empty, so the application still cooks without them, and once the
lines come out the index files and their folders go too. Meanwhile no task may
claim those areas, and an index that was written meanwhile anyway stays, with
its line.
What could not be taken away is added to the failed task's error, and to what
the next planner is told stayed. The prompt's record holds the lines and
index files from the failure on, so a server that stops during the wait may
leave them for the prompt's Undo to take away: it can when the task that held
the file did not write it after the failure. A task whose run is over still counts
as running, for the routing of problems, until its worker is gone and its
changes are put back.

After a failure for any reason but the budget, a new planner starts, with
the brief the first had and a fresh outline. Its first message carries the
request, the look, the user's latest answers to the prompt's agents, what each
finished task did, changed, decided and left unsolved, every failed task with
why and the files whose changes could not be put back, and each task not run
with its brief and what it writes; each list of files names the first 20, then
counts the rest. What the first planner read and reasoned is not carried
over. It calls `plan` again: the new tasks replace the ones not run, or an
`answer` with no tasks ends the prompt failed. A prompt replans at most twice,
then fails.

Reaching the token limit is not planned around: the running task's changes are
put back, the tasks not run are skipped, and the prompt fails at once. What
the tasks before it did stays, for the prompt's Undo.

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
Finished tasks' changes stay, and the prompt's Undo takes them back.

## Undo and history

Undo uses no git: a project need not be a repository. The journal
(`journal.rs`) keeps content-addressed copies in the per-user folder. Before a
task it hashes the authored files and stores the ones not already stored;
after, it hashes again, and the difference is the task's record. A task's
record is merged into its prompt's, keeping each file's earliest before (by
when its task began, as tasks that ran at once end in any order) and latest
after. A file back as it was leaves the record only once no task is running,
as a task still running may add its own later before to it. Keeping a record
prunes stored copies only past what the tasks still running began with. Undo of a prompt puts back the before contents, all or nothing,
only where each file still matches its after contents; otherwise it refuses and
names what changed since. Folders a prompt made are removed deepest first,
also those of a file made and taken away again, such as a failed task's area
whose folder another task's area kept. The
journal keeps the last 20 prompts, and of those only the ones that ended
within `undo_keep_days` (default 30; 0 keeps all 20). Older records are let go
when a prompt ends in the project and, for every project no prompt runs in,
when the page asks for `storage/usage` (`kept.rs`); never as the server starts,
and never in a project with a prompt still to be put back, or with a record
in `undo/` or `open/` that does not read, or either folder one that cannot be
listed, where nothing is pruned at all. A
prompt that was cut short ages from when it began. Only the record and
the copies it alone needed go: the prompt stays in the history, no longer
undoable, so later prompts still read what it asked and decided.

A file the prompt wrote may be changed by something else while the prompt
runs, such as the user saving it, and a later write of the prompt's may go over
that change, so the file as it is at the end shows nothing of it. A running
prompt therefore keeps the hash of each file as it last left it (`left.rs`):
after each agent write is done (Claude Code's tool result, or the server's own
`write` and `edit` tools returning), after the server writes for a claim, and
after each task. It compares a file with that hash just before an agent writes
it again and whenever a task begins or ends. A file that differs is noted
beside the journal's records, and Undo refuses and names it as it does a file
changed since. A file is not compared between an agent being let write it and
its write being done, so a change made in that moment is taken for the
agent's. Where the prompt has not written a file yet, the first write compares
it with what its task began with. A failed task is not put back over a file
that was changed while it ran: its changes stay, as for a file changed since.
The application's file is the exception for a task that only joined areas to
it: the areas' lines come out of it and what else changed in it stays.

History (`history.rs`) keeps one record per prompt, the `RunView` with its
tasks and each task's brief (`briefs`), which the page is never sent, in the
per-user folder keyed by the project's path, so it never lands in the user's
tree. A task's `failed_checks` hold what each of its last 20 failed checks
found, cut to about 2000 bytes: the ones its worker ran and the server's, a
failed cook and what was sent back to it included. They show what agents get
wrong, also in a task that ended well. The record is saved after each task as
well as at the end, and keeps the last 100 prompts; the page lists the last 20.
While the prompt runs, the page shows it live instead of its record. A record
saved mid-prompt that is read back once that prompt is gone, because the server
stopped, reads as failed, with its running task failed, the tasks not run
skipped, and what its finished tasks did undoable.

A task the server stopped under is put back like one that failed. Before a
task's grant writes anything, the journal keeps an open record of it
(`open/RUN.N.json`, by the task's id): the snapshot it began from, the areas it
is to make, and, once granted, its claim and what the grant wrote. A claim its
worker makes later keeps the record again the same way: before the grant with
the areas it is to make, and after it with what the task then holds, or as it
was when the grant refuses. Only a name nothing is under is kept as an area to
make. Each file its agent is let write is added to a list beside it
(`open/RUN.N.let`). Both are dropped when the task ends. While workers run, the
runner also stamps the time each second (`open/RUN.alive`), and the prompt's
record is saved before its first task's grant, so there is always a prompt to
find.

The next call about the folder with no prompt live in it and no upload landing
(`agent/status`, `prompt`, `undo` or `dismiss`) finds the records left
(`settle` in `mod.rs`) and recovers in two steps (`recover.rs`). The plan reads
the project once, with one snapshot, and decides for each open task, the last
begun first, whether it is put back or stays, writing nothing. Then the plan is
carried out.

What is a task's is only what the grant wrote, what its agent was let write,
the index files of its new areas and its `Include` lines in the application's
file: a file its claim covers that the user saved while it ran is not, and
stays. A task is put back only when all of this is known:

- The project could be read. If not, nothing is written and the whole prompt is
  put off for a minute (`open/RUN.later`); after three tries, or when the count
  of them cannot be kept, its tasks stay as they are, so a project that stays
  unreadable holds no later prompt up.
- The stamp can be read, and is not more than five seconds ahead of now as one
  noted before the clock was set back is, so what changed after the server
  stopped can be told.
- The application's file is found, and is the one the task began with or wrote.
  A file renamed, left half written or joined by a second application since is
  not.
- Nothing the task changed has changed since: no file of its record has a
  modified time, or a time the file itself last changed (a file moved or copied
  in keeps the modified time of its contents), more than three seconds past the
  last stamp.
- Every area to take away was made for it: the grant said it wrote the area's
  index, and the index was not there before the task. An area the record names
  that is there now, was not before, and that the grant never said it made,
  leaves that in doubt.
- A task of the prompt that stays shares no file with it, whichever began
  first.
- No task of the prompt that ended while it ran changed a file it would be put
  back onto. When a task ends, the files it changed are noted beside each task
  still running (`open/RUN.N.beside`), before any of them is put back. The
  application's file does not count for a task that only joined areas to it,
  whose lines alone come out.

In any doubt the whole task stays as it is, its error says why, and none of it
goes to the prompt's undo record, since an undo that took part of it away could
leave an `Include` of a file that is gone. Where an earlier, finished task
changed one of its files too, the record still holds that file, and the Undo is
refused, naming it. A task that is put back goes as a failed one does: its
files go, and its lines come out of the application's file, whose other lines
stay as they are. For either, nothing is written unless each file to put back
and each area's index to take away still reads as the task left it, and the
lines come out of the application's file first, so a write of it that fails
leaves everything in place. A line is the area's by what it says, an `Include`
of the area's index however it is spaced; when another line, not a comment,
still names the index, nothing is taken away. Someone else may have written the
application's file while a stopped task ran, which cannot be told from the
task, so the prompt's record takes that file as it is with the lines out only
where it held the file just as it was; otherwise its entry is left, or none is
added, and an Undo that would take the other writing away is refused or leaves
the file alone. An application started for the prompt stays while a task of it
does.

Before that file is made, the prompt's record is saved with its name and the
journal keeps what is to be in it (`open/RUN.app`), until the prompt is over. A
server that stops from there on, even with the file empty or half written, has
the file taken away by the same recovery, unless a task's work stays. A half
written one goes only when it did not change since the last stamp, and one that
reads any other way is someone else's and stays.

Each task is settled once. Putting one back rewrites files the tasks
before it share, so those are noted again as they then are, and only those,
before the next is put back. While a prompt waits, because it ran moments ago
or was put off, `prompt` and `undo` are refused with a line to try again in a
moment, or in about a minute.

The limits of this are known and lean toward leaving files alone:

- A stamp less than five seconds old is taken for a server that may still be
  running, and the prompt is left for a later call.
- The three seconds allow for a write that lands just after the last stamp. An
  edit the user saves within them, to a file that is the task's, is taken for
  the task's and put back.
- A step that holds the runner for longer than that, such as a slow snapshot of
  a large project, stamps late, so what an agent wrote meanwhile can read as
  changed since, and then stays.
- The stamp and the file times are wall-clock times. A clock set back between
  them by a few seconds makes a later edit look like the task's, and by more
  leaves the stamp unknown, so the task stays; one set forward makes the task's
  files look edited, and they stay.
- A file the user replaced during the task, at a path the agent was let write,
  cannot be told from the agent's own.
- A file of the task's that the user deleted after the stop has no time to
  read, so it is brought back as it was before the task.
- A server that stops while a grant is making an area, before the record says
  it did, leaves the area in place, empty, with its `Include`.
- A failed task's areas that waited to be taken away when the server stopped,
  as another task held the application's file, stay, empty, until the prompt's
  Undo.
- The first application of a project that has none, started for a prompt that
  did not ask for a new one, stays with only its `AppConfig` when the server
  stops while the grant starts it or while the first task runs. That task is
  put back, and the prompt's Undo is refused.
- Recovery that is itself cut off between two tasks leaves the rest in place:
  the files it had written read as changed since, so the tasks still open stay,
  and an area made for one of them can stay, empty.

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
file a person changed since. A file is listed when a task that made it ends and
its work is kept. A task that changes a listed file adds a hash, and one that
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
reached through one, can only be deleted alone. Both wait for what a prompt that
was cut short left to be put back.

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
  a card on a branch from it: its title, its state, its latest two steps, the
  areas it writes, the files it changed and the tokens it used. The cards are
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
  says how many tasks an issue holds back.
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
  lines until opened (`Reply.tsx`). Then one quiet line: the files changed, how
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

The New card, and "New app..." in the header's app menu, open the page at
`/project/<id>/new` (`NewView.tsx`), `<id>` being the open folder's, which holds
one group: the question, the bar, and under the bar what to make in two steps
(`Wizard.tsx`). The bar stands in the page there and not at its bottom, without
its label and its hint, with its lines under it, and is held at the top while
the steps scroll under it. The first step has a pill for each kind in
`state/starters.ts`, whose `hue` colors its icon. Once a kind is picked the
second takes the pills' place, with the modifiers that kind offers, in groups
such as where, when and mood; a group takes one or any number of them. A
modifier is listed once there and each kind names those it offers, so one picked
stays picked when the kind changes to another that offers it. Picking a kind
puts its sentence in the bar and a modifier joins it ("A racing app in a desert
at sunset with a timer and obstacles"); letting one go takes it out. `retold`
there rewrites only the sentence the picks made: what the person typed after it
stays, and in a prompt they made their own a modifier is added at the end,
unless the end says it already, and only one added so is taken out again. The
prompt is sent with `new` and the kind's label as `starter`; the modifiers reach
the agents in the prompt's text alone. Until its plan names the application the
run is shown here (`unmadeRunOf`), in place of the form while it goes on, with
what its coordinator or planner asks, and on the home page too. Once named, the page goes to
the application's, if the person has not left it meanwhile; which run it waits
for is kept in the tab, so a reload loses nothing. A run that ended with no
application stays over the form, with the words that were sent, until it is
closed or another is sent. One that was only answered reads as a chat instead
(`Chat.tsx`), between the question and the bar, so the bar takes the next
message. Those before it, back to one that was closed or that made an
application (`earlierUnmade`), are folded in a line over it. With no folder
open, the page asks for one first.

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

An application's own page (`AppView.tsx`) is its picture beside its name and
the buttons that play, restart and stop it, over the prompt it shows. While a
prompt runs that is one slim row, held at the top as the page scrolls, to leave
the page to the agents: a small picture, the name, how its session goes, the
same buttons (but for Restart where the page is narrow) and the menu. One still
being made has no picture or buttons until its prompt ends. Its bar names the application and sends its file as the prompt's `app`.
Why a Stop or an answer failed is said over the bar, or under the prompt's text
where Stop is beside that, why an Undo or a Dismiss did on the ended line, and
why a prompt was not sent over the bar. A failed answer is also said under the
prompt's text until `agent/status` has been read for the folder. The page
scrolls a question into sight when one is asked while the page is open. The
prompt it shows is the one going on now, whatever it is about, else the latest
about that application (`shownRunOf` in `state/agent.ts`). Those before that,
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
project and out of its hidden entries, judged by the real path, as writes are.
`find` and `search` also pass by what the cook and a run write at the project's
top, as the journal does.

It must offer streamed turns with later messages into the same context, MCP
tools over HTTP with a bearer token, a way to turn off everything but those
tools, and token counts that tell fresh input from cached, reported during a
turn. The settings keep each provider's settings under
its id in `agents`, so a new one adds no setting.

## Changing it

- A new tool: declare it in `AGENT_TOOLS` in `tools.rs`, add it to its roles in
  `Role::tools`, and name it in the skill's role block
  (`command/skill/SKILL.md`). Run `cargo xtask docs`.
- What an agent is told: `brief.rs` for the messages, `coordinator.md` for the
  coordinator's system text, and the skill's `{planner}` and `{worker}` blocks
  for the others'.
- A new field the page shows: `prompt.rs` or `run.rs`, then `state/agent.ts`.
- What a look shows around an area: `text` in `stage/mod.rs`; what is copied
  for it, and what is left out: `stage/deps.rs`.
- Tests: `runner/tests.rs` drives a shell stand-in for every role on Unix, so
  a flow change is tested end to end without a model; each adapter is tested on
  the lines its program writes.
- What a killed server leaves: the `server_crash` suite
  (`crates/concinnity/tests/server_crash/`) kills a real `cn serve` partway
  through a prompt, starts it again, and checks the project and the Undo. A
  new case is one function in its `scenarios.rs`. Run it with
  `cargo nextest run -p concinnity --test server_crash --profile suites`.
