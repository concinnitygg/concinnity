# Make a first-person orb hunt with Claude Code

This tutorial has [Claude Code](https://code.claude.com/docs) build a small
first-person 3D game from one prompt and make a change to it with another
prompt: walk and jump around a lit arena and collect ten glowing orbs before
the clock runs out. Concinnity has no scripting language, so everything Claude
writes is `.jsonl` assets and `concinnity` commands, and the reference it reads
comes from the installed CLI itself.

## Before you start

You need:

- The `concinnity` CLI installed with the [install script](../install.md), so
  `concinnity` is on your `PATH`. Check with `concinnity version`.
- [Claude Code](https://code.claude.com/docs/en/setup), signed in.

## Create the OrbHunt app

Create it in a new folder:

```sh
concinnity new OrbHunt --claude
cd OrbHunt
```

The `--claude` argument installs a skill that teaches Claude how to use
Concinnity. In a folder that already holds an application, running
`concinnity install-skill claude` there installs the skill too.

## Start Claude Code

Start a session in the folder: run `claude` there, or open the folder in the
Claude Code desktop app.

Allow these permissions for this folder so Claude can work without asking at
each step. Add them with `/permissions` and save them to project settings:

```text
Skill(concinnity)
Bash(concinnity *)
Edit
mcp__concinnity
```

## Build the game

Send this prompt to Claude:

```text
/concinnity Make a small first-person game in this folder. The player walks
with WASD, looks with the mouse and jumps with Space around a lit arena.

Ten glowing orbs are spread around the arena, a few of them up on crates the
player has to jump onto. Walking into an orb collects it. The player has 60
seconds to collect all ten.

Show the number of orbs collected and the seconds left in the top left corner
of the screen. When all ten are collected show a win message, and when the
time runs out show a lose message.
```

Claude fills in the starter application: it writes the arena, lights, crates
and orbs as assets, gives the camera a walking, jumping body, places an
invisible trigger around each orb, and adds behaviors that count the orbs, tick
the clock down and show the end message. When it is done, it checks the
application.

## Play it

In a terminal in the folder:

```sh
concinnity run
```

This cooks the game and opens its window. Click the window so it captures the
mouse, then look around with the mouse, walk with WASD and jump with Space.
Press Escape to free the mouse, then close the window to stop it. Click back in
to keep playing.

## Change it

Back in the same session, so Claude remembers what it built:

```text
/concinnity Add five seconds to the clock each time an orb is collected, and
play a short chime when one is picked up.
```

Run `concinnity run` again to play the new version.

## Let Claude see the game

`concinnity serve` is an MCP server that opens the application, steps frames,
takes screenshots and moves the camera. Register it for this folder, then start
a new session (or run `/mcp` to reconnect) so Claude picks it up:

```sh
claude mcp add concinnity -- concinnity serve
```

```text
/concinnity Open the game with the concinnity tools, move the camera onto a few
orbs, take screenshots, and fix anything that looks wrong.
```
