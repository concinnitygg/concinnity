# Make a simple 2D Pong game with Claude Code

This tutorial has [Claude Code](https://code.claude.com/docs) build a 2D Pong
game from one prompt and make a change to it with another prompt. Concinnity
has no scripting language, so everything Claude writes is `.jsonl` assets and
`concinnity` commands, and the reference it reads comes from the installed
CLI itself.

## Before you start

You need:

- The `concinnity` CLI installed with the [install script](../install.md), so
  `concinnity` is on your `PATH`. Check with `concinnity version`.
- [Claude Code](https://code.claude.com/docs/en/setup), signed in.

## Create the Pong app

Create it in a new folder:

```sh
concinnity new Pong --claude
cd Pong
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
/concinnity Create a simple 2D Pong game in this folder.
Paddles should be simple white rectangles and the ball is a low poly circle.

Up and down arrows move the paddle. When the ball hits a paddle it makes a
small beeping noise.

Show both scores at the top center of the screen. The first side to 10 points
wins. Draw a dividing line down the middle between the two sides.
```

Claude fills in the starter application: it writes the paddles, ball,
dividing line, scoreboard and sound as assets, and moves them with behaviors
that read the arrow keys. When it is done, it checks the application.

## Play it

In a terminal in the folder:

```sh
concinnity run
```

This cooks the game and opens its window. If the window opens behind another
one, click it so it gets the arrow keys. Close the window to stop it.

## Change it

Back in the same session, so Claude remembers what it built:

```text
/concinnity Let a second player move the other paddle with W and S, and speed
the ball up a little on every hit.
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
/concinnity Open the game with the concinnity tools, run a few seconds of it,
take screenshots, and fix anything that looks wrong.
```
