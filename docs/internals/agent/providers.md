# Adding an agent program

A program is a module under `provider/` and an entry in `PROVIDERS`; nothing
outside `provider/` names one. It must offer:

- streamed turns, with later messages into the same context;
- MCP tools over HTTP with a bearer token;
- a way to turn off everything but those tools;
- token counts that tell fresh input from cached, reported during a turn.

Its `Provider` gives what the page shows (its name, its setup steps, each with
the one command that does it on this machine, and what the program offers), the
environment variables its sign-in reads, where the program is looked for, how
its sign-in is read, and its `Adapter`. Settings are kept under the provider's
id in `agents`, so a new one adds no setting.

The `Adapter` turns a `Brief` into a `Launch` (arguments, first lines, and the
folder and environment it starts with), a message into lines, and each line the
program writes into a `Read` (`Activity` values and replies). It also interrupts
a turn. Each role is a brief to the same adapter.

- It speaks the server's terms, not the program's: a step is named with `step`,
  from the server's name for the tool.
- Each message is one turn. An adapter whose program would refuse a message in
  the middle of a turn holds it until the turn ends, as Codex's does.

What a program offers (`Offers`) is asked of the program itself with each
`agent/status`, without starting a turn, so nothing is spent: Claude Code
answers an `initialize` request, and Codex its app server's `model/list` and
`config/read`. A program that cannot say within 10 seconds is offered with its
default, a model named by hand, and the efforts its `Provider` names. Codex's
`ultra` and `persistent` efforts are not offered, as they rely on agents of its
own and on working past the end of a turn, but one the user's own config sets is
run.
