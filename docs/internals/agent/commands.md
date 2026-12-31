# Commands

A worker or fixer runs commands with its program's own shell; the coordinator
and the planner never do. The user's `agent_sandbox` setting (on by default)
says whether they run in a sandbox. It is read only from the user's own settings
file, since a project must not be able to turn it off. `sandbox::commands` reads
it once per prompt into `Commands`, which every adapter and the agents'
instructions follow.

In either mode Claude Code's background tasks are off. Codex cannot turn off its
own `apply_patch`, so a `fileChange` item interrupts and fails the turn, as a
change the server cannot see.

## With the sandbox on

A command may read anything the user can, write only in the project's folder
(but not `.git` or what cn keeps for itself, `Scope::kept`) and the system's
temporary folders, and reaches no network.

The sandbox is the program's own. The server asks once per prompt whether it
starts here (the provider's `sandboxed`). Where it does not, the worker runs no
commands and is told so. That is always so on Windows, and on Linux where the
program's sandbox cannot start:

- **Claude Code** on Linux needs `socat` and a `bwrap` that can make a namespace
  with no network. Its settings file has a `sandbox` that fails at the start
  when it cannot run, and allows no command outside it. `dontAsk` refuses
  whatever it would ask about.
- **Codex** on Linux needs its sandbox to start as `codex sandbox` runs it. Its
  thread names the permission profile `cn`, and the server checks that the
  thread it started really is confined (`confined`), ending the turn before it
  begins if not.

## With the sandbox off

Commands run on every machine as the user, reach the network and may write
anywhere. Nothing is asked. The server's own file tools keep all their rules.

- **Claude Code** gets `Bash`, `WebSearch` and `WebFetch`, and `PowerShell` on
  Windows, all allowed.
- **Codex** gets a `danger-full-access` thread with live web search, and the
  server checks that the thread it started has no sandbox.

## Ending what commands leave running

An agent program starts each command in a process group of its own, and a
command may leave a process in the background, so killing the agent is not
enough.

On Windows the agent's job object holds all it started and ends it with the
agent, a Stop or the server.

On Unix `process.rs` starts an agent that runs commands through a watcher
(`watch.rs`, a child process of the server's), which stays its parent. Once the
agent exits, a Stop sends the watcher `SIGTERM`, or the server is gone, the
watcher stops every process of the agent's, kills them all and exits as the
agent did. It stops them first, and looks again until nothing new appears, so a
fork in progress is not missed.

- On Linux it is a child subreaper, so every orphan becomes its child.
- On macOS it keeps a list of what it has seen under it, by id and start time,
  looking whenever a known process forks (kqueue) and every 100 ms. A process in
  a session it has seen still counts after the session's leader exits.

What can still escape:

- On macOS, a process that starts its own session and exits before the watcher
  sees it, and rarely, on a very busy Mac, a command backgrounded just as a Stop
  runs.
- Anywhere, what another program starts at a command's request, such as
  `launchctl`, `systemd-run`, `at` or a terminal app.
- What the agent started when the watcher itself is force-killed. On Linux the
  agent dies with it. On macOS the agent runs on, and a Stop does nothing until
  the agent closes its output.

## Files commands change

The server does not see a command's writes as they happen, so they are nobody's:

- An agent's next write to a file it read is refused until it reads it again, as
  after anyone's change.
- When a worker calls `done`, the files an application may build from that
  changed since it started, other than by the server's writes
  (`Routing::changed`), have it checked and cooked. What is found in them is no
  task's: it shows on the prompt, and the task is told of it once
  (`checked_elsewhere`). A source file a running task wrote that does not cook
  is still that task's.
- They are not in the undo record. An [Undo](undo.md) refuses when a command
  changed a file the prompt wrote, and leaves files only commands changed.
