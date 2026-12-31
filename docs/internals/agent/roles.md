# Roles and tools

Each agent reaches its tools over MCP at `/agent`, with a bearer token the
server makes as the agent starts and drops once it ends (`Passes` in
`runner/agents.rs`). `admits` maps a live token to a `Pass`: the agent's role,
its number, and a worker's task. `tools/list` and every call are filtered by
that role, and a worker's calls act on its own task alone, so workers running at
once never reach each other's.

| Role        | Tools                                          | File tools                                                  |
| ----------- | ---------------------------------------------- | ----------------------------------------------------------- |
| Coordinator | `docs`, `reply`, `fix`, `to_planner`, `ask`    | `read`, `find`, `search`                                    |
| Planner     | `docs`, `plan`, `ask`                          | `read`, `find`, `search`                                    |
| Worker      | `docs`, `check`, `look`, `play`, `ask`, `done` | `read`, `find`, `search`, `write`, `edit`, `delete`, `move` |
| Fixer       | a worker's, and `hand_back`                    | a worker's                                                  |

`Role::tools` in `tools.rs` names each role's tools, and the adapter writes the
command line from them.

## The file tools

An agent program's own file tools are off, so all an agent reads and writes goes
through the server's (`files.rs`), except what a worker's
[commands](commands.md) change.

- They reach every file in the project's folder, hidden ones such as `.env` too,
  and nothing outside it, judged by the real path (`Scope::find`).
- Nothing is written, deleted or moved in a `.git` folder or in what cn keeps
  for itself (`Scope::writable`): the `archive`, `trashing` and `thumbnails`
  folders in the project's `.concinnity`, and cn's per-user folder where it lies
  in the project.
- `read` takes text files up to 4 MB, shows a picture as a picture, and ends a
  long answer by saying which line to read on from.
- `find` and `search` skip `.git`, `node_modules`, `target` and `.concinnity`,
  any folder holding a `CACHEDIR.TAG`, links, and the partial files writes
  leave. The list is fixed; the project's `.gitignore` is not read. They stop at
  200,000 entries and 32 folders deep.

## Confining the programs

Each adapter limits its program to the server's tools. This is what a program
gets with `agent_sandbox` on; a worker has more [with the sandbox
off](commands.md#with-the-sandbox-off):

- **Claude Code** runs with `--restricted` (no web, and the user's settings,
  plugins and hooks ignored), an empty `--tools` (`Bash` alone for a worker that
  runs commands), `--strict-mcp-config` with only this server, and slash
  commands off. It would add files named with `@` and the folder's git state to
  a request by itself, so its attachments are off and it starts in an empty
  folder.
- **Codex** runs as `codex app-server`, with a read-only thread (the `cn`
  profile for a worker that runs commands), and with approvals, web search, its
  shell (except for that worker), apps, plugins, memories, skills and agents of
  its own off. The user's MCP servers are off too. This server's tools are
  approved ahead, since Codex otherwise refuses every call. Its token goes in
  the thread's settings, over its input, never on its command line, in a file or
  in its environment.

No agent is given another provider's keys: each provider names the environment
variables its sign-in reads (`keys`), and every other provider's are removed
from its agents' environment. The server keeps no provider secret; the user
signs in with the program's own command, which Settings walks them through.

## Questions

`ask` ends the agent's turn and the user's answer arrives as its next message,
so no tool call waits on a person. When several questions wait, the page shows
the one asked first (`RunView`'s `asker`).

A question with `issue` set says that the request will not be built as asked:
the agent can't or won't, or would build something materially different. The
agent judges that, guided by the skill, and the server enforces the rest:

- While an issue is open no task starts.
- An issue the planner raises drops the plan it sent before.
- A plan, or the coordinator's reply, fix or hand-off, is refused while the
  issue is open or an answer is still to be read. An answer given in the middle
  of a turn is held until that turn ends and starts one of its own (each
  adapter's `held`), so `Run::has_unread` can tell from the turns still owed.
- A question that replaces an open issue is an issue too.
