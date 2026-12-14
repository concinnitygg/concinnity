# Make a simple 2D Pong game with Codex

This tutorial has [Codex](https://developers.openai.com/codex) build a 2D Pong
game from one prompt and make a change to it with another prompt. Concinnity
has no scripting language, so everything Codex writes is `.jsonl` assets and
`cn` commands, and the reference it reads comes from the installed CLI itself.

## Before you start

You need:

- The `cn` CLI installed with the [install script](../install.md), so `cn` is
  on your `PATH`. Check with `cn version`.
- The [Codex CLI](https://developers.openai.com/codex/cli), signed in.

## Create the Pong app

Create it in a new folder:

```sh
cn new Pong --codex
cd Pong
```

The `--codex` argument installs a skill that teaches Codex how to use
Concinnity, in `.agents/skills/concinnity`. In a folder that already holds an
application, running `cn install-skill codex` there installs the skill too.

## Start Codex

Start a session in the folder by running `codex` there. Run `/skills` to check
that it lists `concinnity`.

Codex asks before it runs commands or edits files, depending on its
permissions. Run `/permissions` and pick a mode that lets it edit files and run
commands in this folder without asking at each step.

## Build the game

Send this prompt to Codex:

```text
$concinnity Create a simple 2D Pong game in this folder.
Paddles should be simple white rectangles and the ball is a low poly circle.

Up and down arrows move the paddle. When the ball hits a paddle it makes a
small beeping noise.

Show both scores at the top center of the screen. The first side to 10 points
wins. Draw a dividing line down the middle between the two sides.
```

`$concinnity` names the skill. Codex also uses it on its own when a prompt
asks for Concinnity work. Codex fills in the starter application: it writes the
paddles, ball, dividing line, scoreboard and sound as assets, and moves them
with behaviors that read the arrow keys. When it is done, it checks the
application.

## Play it

In a terminal in the folder:

```sh
cn run
```

This cooks the game and opens its window. If the window opens behind another
one, click it so it gets the arrow keys. Close the window to stop it.

## Change it

Back in the same session, so Codex remembers what it built:

```text
$concinnity Let a second player move the other paddle with W and S, and speed
the ball up a little on every hit.
```

Run `cn run` again to play the new version.

## Let Codex see the game

`cn mcp` is an MCP server that opens the application, steps frames, takes
screenshots and moves the camera. Register it with Codex, then start a new
session so Codex picks it up:

```sh
codex mcp add concinnity -- cn mcp
```

Codex gives an MCP tool call 60 seconds by default. Opening an application the
first time can take longer while its shaders compile, so raise the limit for
this server. In `~/.codex/config.toml`, add this line to the
`[mcp_servers.concinnity]` table that `codex mcp add` wrote:

```toml
tool_timeout_sec = 300
```

```text
$concinnity Open the game with the concinnity tools, run a few seconds of it,
take screenshots, and fix anything that looks wrong.
```
