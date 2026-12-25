// The reference page of the tool's own settings, from the table that defines
// them.

use serde_json::Value;

use super::page::render_page;
use crate::settings::{FIELDS, FILE, Field, FieldKind, Role, SCHEMA_URL, Scope, Tab, ToolSettings};

/// Where the page sits, relative to the root of the reference tree.
pub(super) const PAGE: &str = "docs/user/settings.md";

/// Where the schema of a settings file sits.
pub(super) const SCHEMA: &str = "docs/user/settings.schema.json";

/// The page: where the files live and which wins, then a table per tab.
pub(super) fn render() -> String {
    let defaults = serde_json::to_value(ToolSettings::default()).unwrap_or_default();
    let mut body = intro();
    for tab in Tab::ALL {
        for part in ["\n## ", tab.title(), "\n\n"] {
            body.push_str(part);
        }
        if tab == Tab::Apps {
            body.push_str(APPS);
        }
        body.push_str("| Key | Type | Default | Kind | Scope | In the page | Description |\n");
        body.push_str("| --- | --- | --- | --- | --- | --- | --- |\n");
        for field in FIELDS.iter().filter(|field| field.tab == tab) {
            body.push_str(&row(field, &defaults[field.name]));
        }
    }
    render_page("Settings", &body)
}

const APPS: &str = "\
These apply to apps run from here with `cn run`, `cn bench`, `cn serve` or
`cn mcp`. An exported app never reads them.

";

fn intro() -> String {
    format!(
        "\
The settings of the `cn` tool and of the page [`cn serve`](cli.md#cn-serve)
opens. An application's own settings menu is separate: see
[SettingKey](assets/SettingKey.md).

## Where settings live

| Scope | File | Applies to |
| --- | --- | --- |
| User | `~/.concinnity/{FILE}` | Every project you run on this machine |
| Project | `.concinnity/{FILE}` in the project folder | That project, for everyone who has it |

On Windows the user file is in `%USERPROFILE%\\.concinnity`. `cn serve` and
`cn mcp` read another user file with `--settings FILE`.

Change either file in the page's Settings, under \"These settings apply to\", or
by hand. The running server owns the user file, so change that one by hand only
while the server is stopped. A project's file is read again each time a session
opens.

Both files hold one JSON object, and every key is optional. A project's file
needs only the keys it changes, and `null` there unsets what the user's file
sets.

```json
{{
  \"$schema\": \"{SCHEMA_URL}\",
  \"window_mode\": \"windowed\",
  \"limit_fps\": 60
}}
```

`$schema` lets an editor complete and check the file.

## What a project can set

A project's file can set only the keys whose scope below names the project:
how its apps run and where their files go. Every other key is yours alone. A
project you cloned can't raise what its agents use, pick the programs that
run, or install tools on your machine.

- A user-only key in a project's file is ignored. The tool prints a warning that
  names the file and the key, and the page shows it.
- A key whose scope is \"Project\" says what the project is, so only its file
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
"
    )
}

fn row(field: &Field, default: &Value) -> String {
    let kind = match field.role {
        Role::Own => "",
        Role::Default => "Default",
        Role::Limit => "Limit",
    };
    let scope = match field.scope {
        Scope::User => "User",
        Scope::Project => "User, project",
        Scope::ProjectOnly => "Project",
    };
    let shown = if field.shown { "Yes" } else { "No" };
    format!(
        "| `{}` | {} | {} | {kind} | {scope} | {shown} | {} |\n",
        field.name,
        kind_of(field.kind),
        default_of(field, default),
        field.description
    )
}

fn kind_of(kind: FieldKind) -> String {
    match kind {
        FieldKind::Flag | FieldKind::Switch => "boolean".to_string(),
        FieldKind::Port => "port number".to_string(),
        FieldKind::Count { most } => format!("integer, 1 to {most}"),
        FieldKind::Days => "integer, 0 or more".to_string(),
        FieldKind::Limit { .. } => "integer, 1 or more".to_string(),
        FieldKind::Choice { options } => options
            .iter()
            .map(|option| format!("`\"{}\"`", option.value))
            .collect::<Vec<_>>()
            .join(", "),
        FieldKind::Folder | FieldKind::Program => "string".to_string(),
        FieldKind::FolderName => "string, one folder name".to_string(),
        FieldKind::Folders => "array of strings".to_string(),
        FieldKind::Programs => {
            "object of `{\"path\", \"model\", \"effort\", \"speed\", \"thinking\"}` by program id"
                .to_string()
        }
    }
}

fn default_of(field: &Field, default: &Value) -> String {
    if default.is_null() {
        match field.kind {
            FieldKind::Folder | FieldKind::FolderName => format!("Unset: `{}`", field.unset),
            _ => format!("Unset: {}", field.unset),
        }
    } else {
        format!("`{default}`")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setting_has_one_row_of_seven_cells() {
        let page = render();
        for field in FIELDS {
            let start = format!("| `{}` |", field.name);
            let rows: Vec<&str> = page.lines().filter(|l| l.starts_with(&start)).collect();
            assert_eq!(rows.len(), 1, "{}", field.name);
            assert_eq!(rows[0].matches('|').count(), 8, "{}", rows[0]);
        }
    }
}
