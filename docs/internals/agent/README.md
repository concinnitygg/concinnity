# Page agent

How a prompt typed on `cn serve`'s page turns into changes to a project. A
**coordinator** agent reads it first and replies, sends a change to one worker,
or passes it to a **planner** agent. The planner splits the work into tasks,
**worker** agents carry them out, several at once where the plan allows, and the
server does everything that needs no judgment: scheduling, write checks, check
and cook, undo, budget and the summary.

The agents are programs the user installed and signed in to, each a
**provider**: Claude Code (`claude`) and Codex (`codex`) today. The server
starts, feeds and stops them; it runs no model loop of its own.

The code is `concinnity-api/src/agent/`. The spec's
[API](../spec/developer-tooling.md#262-api) section says how `/agent` is reached
and guarded, and the [API reference](../../user/api.md#page-agent) lists the
agents' tools.

This page follows a prompt from start to end. The rest is split by topic:

| Page                                     | Covers                                                                                                                          |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| [Roles and tools](roles.md)              | What each agent may do and the tools it is offered, how the programs are confined, sign-in and keys, and questions to the user. |
| [Commands](commands.md)                  | The shell commands agents run, the sandbox around them, and ending what they leave running.                                     |
| [Planning](planning.md)                  | The coordinator, the plan, what earlier requests pass on, and the polish task.                                                  |
| [Areas and writes](writes.md)            | What each task may change, and how its writes are made.                                                                         |
| [Looking and playing](looking.md)        | How a worker sees and plays its own work.                                                                                       |
| [Checks, failures and limits](checks.md) | Check and cook, failed tasks, the token limit and stopping.                                                                     |
| [Undo, history and files](undo.md)       | Undo, past prompts, the files agents made, and deleting an app's assets.                                                        |
| [What the page shows](page.md)           | How the page draws a prompt and its agents.                                                                                     |
| [Adding an agent program](providers.md)  | What a provider module has to supply.                                                                                           |

## Modules

| Module      | Does                                                                                          |
| ----------- | --------------------------------------------------------------------------------------------- |
| `provider`  | The agent programs (`PROVIDERS`), and each one's protocol (`Adapter`).                        |
| `process`   | The running program: spawn with the session child's guard, read its output, kill its tree.    |
| `locate`    | Finds a provider's program (its configured path, else `PATH` and its installer's folders).    |
| `files`     | The file tools of every agent, whose program's own are off.                                   |
| `runner`    | One prompt on its own thread: drives its coordinator, planner and workers over one channel.   |
| `prompt`    | The prompt's state as the page sees it (`RunView`), its tasks, replans, summary and spend.    |
| `run`       | One agent's state (`Run`, shown as a `TaskView`): steps, said text, question, files.          |
| `plan`      | The planner's plan, the coordinator's change for one worker, and their checks.                |
| `brief`     | What each agent is told: system text and first message.                                       |
| `outline`   | The project as the planner is first shown it, and its parts as the coordinator is.            |
| `tools`     | The MCP tools each role is offered at `/agent`, and their handlers.                           |
| `token`     | The secret an agent presents for its tools.                                                   |
| `area`      | Area names and folders, and the applications the server starts.                               |
| `scope`     | What any agent may reach and write: the project, but for `.git` and what cn keeps for itself. |
| `sandbox`   | Whether a worker's commands run here, and what they may write.                                |
| `watch`     | On Unix, the child process that starts an agent that runs commands and ends all it started.   |
| `check`     | The server's check and cook after a task, and who each problem goes to.                       |
| `problem`   | A problem a check found, and how a list of them is shown.                                     |
| `used`      | Which asset files the applications use, and which none does.                                  |
| `stage`     | The small world a task is looked at on, and copies of what its areas reference elsewhere.     |
| `look`      | A worker's pictures of its own work, its plays, and the session both run in.                  |
| `sessions`  | The host's sessions, called as the page calls them.                                           |
| `writes`    | Every write to the project a prompt makes: compared, noted for its undo, then made.           |
| `lines`     | Who wrote each line of a file.                                                                |
| `journal`   | Undo: the record of each prompt's writes, and what was there before.                          |
| `past`      | What an application's earlier requests tell a new prompt's agents.                            |
| `history`   | Each project's past prompts, and each application's decisions and look kept from them.        |
| `kept`      | What past prompts keep for their undo, as the page's storage lists it, and letting go of it.  |
| `generated` | The files agents made, and the application each was made for.                                 |

## A prompt, start to end

One prompt is live at a time across the server, in a project folder the server
knows, and never while files are uploaded or that project is exported.
`agent/status` says what would keep a prompt from running: a problem with the
settings (`problem`) or the folder (`refusal`), or a program that is missing or
not signed in. The page holds Send for these, and `agent/prompt` refuses them. A
folder with no application is fine: it may be a new project or a code
repository.

1. The server starts the **coordinator**, on the picked model at its lowest
   effort, so the person hears back soon. It [replies, sends the change to one
   worker or passes the prompt on](planning.md#the-coordinator-and-one-worker).
   Only the last starts the planner.
2. The server starts the **planner**, on the picked model and effort. It is told
   the request, the coordinator's note, the application's look, its [decisions
   and earlier requests](planning.md#what-carries-over), and an outline of the
   project (`outline.rs`): each application and area, and per file its entries
   by type and its `$id`s, up to 200 files and 400 ids.
3. The planner calls `plan` once, or `ask`s the user first. A plan with no tasks
   carries an `answer`, which ends the prompt done with that as its summary. A
   turn that ends with neither a plan nor a question fails the prompt.
4. The planner ends once its plan is in. The server runs each task with a fresh
   **worker** ([roles](roles.md)), once the tasks its `after` names are done and
   a worker is free: up to `agent_workers` at once (default 4, at most 50).
5. When the last task is done the [polish task](planning.md#the-polish-task)
   follows if the plan asked for it, and the prompt is done. The server puts its
   summary and decisions together from the workers'; no agent has a closing
   turn.

A task that fails starts a new planner, which may plan again ([When a task
fails](checks.md#when-a-task-fails)).

### The application a prompt is about

`agent/prompt` takes an optional `app`, the file of an application directly in
the project's folder, as `apps/list` names it (`arena.jsonl`). The prompt's
`RunView` carries it, so the page can tell each application's prompts apart, and
the agents are told it. A prompt with no `app` uses the project's only
application; where there are several, its agents tell from the request which one
it means.

`new: true`, with no `app`, asks for a new application. Nothing is made until
the first plan, which gives its `title`, so a request that ends before that
leaves the project as it was. A first plan with no title is sent back once, and
then the request's first words are the title. Before the first task the server
writes the application's file, holding only an `AppConfig` with that name
(`area::start_new`), and the prompt is about it from then on: its `RunView`
carries `app`, and `new_app`, the text the file was started with. An optional
`starter`, one line of at most 60 characters, tells the agents the kind of
application the person picked on the page.

The server names the file (`project/app_name.rs`, as for `cn add`): the title in
lower case with dashes, at most 48 characters, with a number added while the
name is taken. A name is also taken while an application of that name is
archived, or while a kept prompt started one there, whose undo still needs it.
The file is created only where there is none.

Undo takes the file away like any other the prompt wrote. A prompt that ends
having written nothing else takes it away itself, unless the file has changed
since (`NewApp::take_away`).

## Changing it

- A new tool: declare it in `AGENT_TOOLS` in `tools.rs`, add it to its roles in
  `Role::tools`, and name it in the skill's role block (`skill/SKILL.md`). Run
  `cargo xtask docs`.
- What an agent is told: `brief.rs` for the messages, `coordinator.md` for the
  coordinator's system text, and the skill's `{planner}` and `{worker}` blocks
  for the others'.
- A new field the page shows: `prompt.rs` or `run.rs`, then `state/agent.ts`.
- What a look shows around an area: `text` in `stage/mod.rs`; what is copied for
  it, and what is left out: `stage/deps.rs`.
- Tests: `runner/tests.rs` drives a shell stand-in for every role on Unix, so a
  flow change is tested end to end without a model; each adapter is tested on
  the lines its program writes.
