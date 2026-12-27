<!-- Auto-generated - do not edit. -->

# Settings

The settings of the `cn` tool and of the page [`cn serve`](cli.md#cn-serve)
opens. An application's own settings menu is separate: see
[SettingKey](assets/SettingKey.md).

## Where settings live

| Scope | File | Applies to |
| --- | --- | --- |
| User | `~/.concinnity/settings.json` | Every project you run on this machine |
| Project | `.concinnity/settings.json` in the project folder | That project, for everyone who has it |

On Windows the user file is in `%USERPROFILE%\.concinnity`. `cn serve` and
`cn mcp` read another user file with `--settings FILE`.

Change either file in the page's Settings, under "These settings apply to", or
by hand. The running server owns the user file, so change that one by hand only
while the server is stopped. A project's file is read again each time a session
opens.

Both files hold one JSON object, and every key is optional. A project's file
needs only the keys it changes, and `null` there unsets what the user's file
sets.

```json
{
  "$schema": "https://concinnity.gg/docs/settings.schema.json",
  "window_mode": "windowed",
  "limit_fps": 60
}
```

`$schema` lets an editor complete and check the file.

## What a project can set

A project's file can set only the keys whose scope below names the project:
how its apps run and where their files go. Every other key is yours alone. A
project you cloned can't raise what its agents use, pick the programs that
run, or install tools on your machine.

- A user-only key in a project's file is ignored. The tool prints a warning that
  names the file and the key, and the page shows it.
- A key whose scope is "Project" says what the project is, so only its file
  sets it, and it is ignored in yours.
- A project can lower a limit but never raise it. If it asks for more than your
  own limit, or for none, yours is used and the page says so.
- `assets_dir` is one folder name at the top of the project: not a path, not
  hidden, not a name the tools write under such as `data` or `cache`, and not
  the screenshots or export folder. Changing it moves no files: the tools read
  the folder it names from then on. A file that names no usable folder stops
  every command that works on the project until it is fixed; `cn serve`,
  `cn mcp`, `cn docs`, `cn install-skill`, `cn vendor`, `cn update` and
  `cn version` warn and run with no project opened.
- Folders must be inside the project. A file that names one outside it is an
  error, and so is using one that a link leads outside, the default folders
  included. To write elsewhere, name the folder on the command line: `--out` for
  an export, `--screenshots-dir` for screenshots.
- What a build or a run writes, such as `data/`, `cache/`, `saves/` and
  `cook-lock.json`, is kept out of the project, in a folder of the project's own
  in `~/.concinnity/projects`. `cn cook`, `cn run` and `cn export` refuse one
  that a link leads out of that folder.

## Which value wins

A project's value replaces the user's, except a limit it would raise. What that
does to an app depends on the setting's kind:

- **Default**: used when nothing else chooses. A command line flag wins, then
  the app's own `.jsonl`, then the project's settings, then yours, then the
  built-in default.
- **Limit**: the smaller of the limit and what the app asks for is used, and an
  app that asks for no limit gets this one. `--limit-fps` still wins for that
  run. The page marks a running session that a limit holds back.

`graphics_api`, `graphics_validation` and `screenshots_dir` have no key in an
app's `.jsonl`. `graphics_api` and `window_mode` also give way to a choice saved in
the app's own settings menu.

## General

| Key | Type | Default | Kind | Scope | In the page | Description |
| --- | --- | --- | --- | --- | --- | --- |
| `port` | port number | `8777` |  | User | Yes | The port the server listens on, or the next free one after it. |
| `mcp` | boolean | `true` |  | User | Yes | Admit MCP clients, such as an agent that runs `cn mcp`. |
| `open_browser` | boolean | `true` |  | User | Yes | Open the server's page when a bare `cn` starts the server. |
| `theme` | `"system"`, `"light"`, `"dark"` | `"system"` |  | User | Yes | How the server's page looks. |
| `write_gitignore` | boolean | `true` |  | User | Yes | Write a `.gitignore` for the screenshots and export folders when `cn add`, an upload or an agent starts an application in a folder that has none. |
| `assets_dir` | string, one folder name | Unset: `assets` |  | Project | Yes | The folder at the top of the project that holds what its apps are made of: the files they include and name. Changing it moves no files. |
| `projects` | array of strings | `[]` |  | User | No | The project folders sessions may open, beside the one the server started in. The page adds and removes them. |
| `setup_hidden` | boolean | `false` |  | User | No | Whether the setup on the server's page stays closed until it is asked for from the settings: it then neither opens by itself nor says a step is still to do. The page sets it. |

## Agent

| Key | Type | Default | Kind | Scope | In the page | Description |
| --- | --- | --- | --- | --- | --- | --- |
| `agents` | object of `{"path", "model", "effort", "speed", "thinking"}` by program id | `{}` |  | User | Yes | Where each agent program is. Leave one empty to look on `PATH` and where its installer puts it. |
| `agent` | string | Unset: The first one installed and signed in |  | User | No | The id of the agent program the prompt runs, picked in the prompt bar. |
| `agent_token_limit` | integer, 1 or more | Unset: No limit |  | User | Yes | The most tokens one prompt's agents may use together: what they read afresh and what they write. A prompt that reaches it is stopped. Leave it empty for no limit. |
| `agent_workers` | integer, 1 to 50 | `4` |  | User | Yes | How many of a prompt's tasks may run at the same time, each with an agent of its own. |
| `agent_sandbox` | boolean | `true` |  | User | Yes | Run the commands agents start, such as a project's tests and builds, in their agent program's own sandbox: they write in the project alone, never in its `.git` folder, and reach no network. Where the sandbox cannot run, as on Windows, agents run no commands. Off, commands run on every machine, reach the network and can write anywhere your account can, and agents can search and read the web. The Undo never takes back what a command changed. |

## Running apps

These apply to apps run from here with `cn run`, `cn bench`, `cn serve` or
`cn mcp`. An exported app never reads them.

| Key | Type | Default | Kind | Scope | In the page | Description |
| --- | --- | --- | --- | --- | --- | --- |
| `window_mode` | `"windowed"`, `"fullscreen"`, `"borderless"` | Unset: Default (windowed) | Default | User, project | Yes | How an app's window opens when its `Window` names no `mode`. A choice saved in the app's own settings menu still wins. |
| `hud` | boolean | `true` | Default | User, project | Yes | Start with the stats HUD shown, in an app that has one and does not say itself. |
| `graphics_api` | `"metal"`, `"directx"`, `"vulkan"` | Unset: This machine's own | Default | User, project | Yes | The graphics API apps render with, where this machine has it. A choice saved in the app's own settings menu still wins. |
| `graphics_validation` | boolean | Unset: On in debug builds | Default | User, project | Yes | Run the graphics API's validation layer, which finds mistakes and slows frames down. |
| `screenshots_dir` | string | Unset: `screenshots` | Default | User, project | Yes | The folder screenshots are written to, relative to the project. |
| `limit_fps` | integer, 1 or more | Unset: No limit | Limit | User, project | Yes | The most frames a second an app draws. A benchmark is not held to it. |
| `max_memory_mb` | integer, 1 or more | Unset: No limit | Limit | User, project | Yes | The most memory an app aims to use, in mebibytes. It is a target the engine streams assets to stay under. |
| `job_threads` | integer, 1 or more | Unset: No limit | Limit | User, project | Yes | The most worker threads an app's job pool runs. |

## Export

| Key | Type | Default | Kind | Scope | In the page | Description |
| --- | --- | --- | --- | --- | --- | --- |
| `export_format` | `"zip"`, `"dir"` | `"zip"` | Default | User, project | Yes | How an export writes the app, unless `cn export --format` says. |
| `export_dir` | string | Unset: `dist` | Default | User, project | Yes | The folder exports go in, relative to the project, unless `cn export --out` says. |

## Tools

| Key | Type | Default | Kind | Scope | In the page | Description |
| --- | --- | --- | --- | --- | --- | --- |
| `install_tools` | boolean | `true` |  | User | Yes | Download the pinned shader compiler when a session opened from the server's page needs it and this machine has none. |

## Storage

| Key | Type | Default | Kind | Scope | In the page | Description |
| --- | --- | --- | --- | --- | --- | --- |
| `undo_keep_days` | integer, 0 or more | `30` |  | User | Yes | How many days after a prompt ends its changes can still be undone. Older ones are cleared when a prompt ends and when the storage is shown; the prompts themselves are kept. 0 keeps them for as long as the last 20 prompts are. |
